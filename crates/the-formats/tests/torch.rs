//! Golden bytes for the `PyTorch` archive, a file above the zip limit refused with the stated error, and malformed
//! input as an error.

mod common;

use std::collections::BTreeMap;
use std::io::{self, Write};

use proptest::prelude::*;
use the_formats::torch::{self, MAX_BYTES, Plain, STATE_DICT_KEY};
use the_formats::{Dtype, FormatKind, FormatsError, TensorView, inspect, inspect_bytes};

use common::{TestResult, fixture, fixture_case, golden_tensors, mutate, refused};

/// A sink that counts what it is given and keeps nothing.
#[derive(Default)]
struct Counter(u64);

impl Write for Counter {
  fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
    self.0 += bytes.len() as u64;
    Ok(bytes.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn the_golden_state_dict_is_written_byte_for_byte() -> TestResult {
  let (cases, datas) = golden_tensors();
  let views = common::views(&cases, &datas);

  let mut written = Vec::new();
  let len = torch::write_state_dict(&mut written, &views, None)?;

  assert_eq!(len, written.len() as u64);
  assert!(
    written == fixture("rust_state.pt")?,
    "the archive differs from the one torch.load read bit-exactly"
  );

  Ok(())
}

#[test]
fn an_archive_above_the_zip_limit_is_refused_before_a_byte_is_written() -> TestResult {
  // Zeroed pages are mapped lazily and never touched: the size check needs only the lengths.
  let gib = vec![0_u8; 1 << 30];
  let views = ["a", "b", "c", "d"].map(|name| TensorView {
    name,
    dtype: Dtype::U8,
    shape: &[1 << 30],
    bytes: &gib,
  });
  let mut sink = Counter::default();

  let error = refused(torch::write_state_dict(&mut sink, &views, None))?;

  assert!(
    matches!(error, FormatsError::TooLarge { limit, .. } if limit == MAX_BYTES),
    "{error}"
  );
  assert!(error.to_string().contains("zip64 is not written"), "{error}");
  assert_eq!(
    sink.0, 0,
    "nothing is written once the archive is known to be too large"
  );

  Ok(())
}

#[test]
fn a_checkpoint_keeps_its_state_dict_under_the_model_key_beside_plain_values() -> TestResult {
  let weight = [1_u8, 0, 0, 0];
  let views = [TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[1],
    bytes: &weight,
  }];
  let config = serde_json::json!({ "lr": 3e-4, "name": "run ü", "flags": [true, null] });
  let extra = Plain::Dict(BTreeMap::from([
    ("epoch".to_owned(), Plain::Int(5)),
    ("config".to_owned(), Plain::from_json(&config)),
  ]));

  let mut archive = Vec::new();
  torch::write_state_dict(&mut archive, &views, Some(&extra))?;
  let contents = inspect_bytes(&archive)?;

  assert_eq!(contents.format, FormatKind::Torch);
  assert!(contents.entries.iter().any(|entry| entry.name == "archive/data/0"));
  for needle in [b"model".as_slice(), b"epoch", b"config", "run ü".as_bytes()] {
    assert!(
      archive.windows(needle.len()).any(|window| window == needle),
      "{needle:?} is in the pickle"
    );
  }

  Ok(())
}

#[test]
fn extra_must_be_a_dict_without_the_state_dict_key() -> TestResult {
  let views: [TensorView<'_>; 0] = [];
  let clash = Plain::Dict(BTreeMap::from([(STATE_DICT_KEY.to_owned(), Plain::None)]));

  let clash = refused(torch::write_state_dict(Vec::new(), &views, Some(&clash)))?;
  let list = refused(torch::write_state_dict(Vec::new(), &views, Some(&Plain::List(vec![]))))?;

  assert!(clash.to_string().contains("`model`"), "{clash}");
  assert!(list.to_string().contains("not a dict"), "{list}");

  Ok(())
}

#[test]
fn a_tensor_whose_bytes_disagree_or_whose_name_repeats_is_refused() -> TestResult {
  let bytes = [0_u8; 6];
  let short = TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[2],
    bytes: &bytes,
  };
  let fine = TensorView {
    name: "w",
    dtype: Dtype::I16,
    shape: &[3],
    bytes: &bytes,
  };

  let short = refused(torch::write_state_dict(Vec::new(), &[short], None))?;
  let twice = refused(torch::write_state_dict(Vec::new(), &[fine, fine], None))?;

  assert!(matches!(short, FormatsError::Tensor { .. }), "{short}");
  assert!(twice.to_string().contains("used twice"), "{twice}");

  Ok(())
}

#[test]
fn an_archive_torch_wrote_is_listed_with_its_markers() -> TestResult {
  let contents = inspect(&common::fixture_path("torch_state.pt"))?;

  assert_eq!(contents.format, FormatKind::Torch);
  assert_eq!(contents.metadata.get("byteorder").map(String::as_str), Some("little"));
  assert_eq!(contents.metadata.get("version").map(String::as_str), Some("3"));
  assert!(contents.tensors.is_empty(), "the pickle is never read");
  assert_eq!(
    contents
      .entries
      .iter()
      .filter(|entry| entry.name.contains("/data/"))
      .count(),
    6
  );

  Ok(())
}

#[test]
fn a_big_endian_archive_is_refused_with_the_stated_error() -> TestResult {
  let mut archive = fixture("rust_state.pt")?;
  let at = archive
    .windows(6)
    .position(|window| window == b"little")
    .ok_or("no byteorder entry")?;
  archive[at..at + 6].copy_from_slice(b"big   ");

  let error = refused(inspect_bytes(&archive))?;

  assert!(matches!(error, FormatsError::BigEndian { .. }), "{error}");
  assert!(error.to_string().contains("only little-endian"), "{error}");

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

  #[test]
  fn a_truncated_or_bit_flipped_archive_is_an_error_never_a_panic(edit in common::edits()) {
    let bytes = mutate(&fixture_case("torch_state.pt")?, &edit);

    let _ = inspect_bytes(&bytes);
  }
}
