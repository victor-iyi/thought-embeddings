//! Golden bytes for safetensors files, the same bytes from two processes, and malformed input as an error, never a
//! panic.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Stdio};

use proptest::prelude::*;
use the_formats::safetensors::{self, MAX_HEADER_BYTES};
use the_formats::{Dtype, FormatKind, FormatsError, TensorView, digest, inspect, inspect_bytes, torch};

use common::{TestResult, fixture, fixture_case, golden_tensors, mutate, refused};

/// The variable that tells a child run of this binary where to write its files.
const CHILD_OUT: &str = "FORMATS_TEST_CHILD_OUT";

/// The metadata every file of these tests carries.
fn metadata() -> BTreeMap<String, String> {
  BTreeMap::from([
    ("producer".to_owned(), "test".to_owned()),
    ("format".to_owned(), "pt".to_owned()),
  ])
}

/// The golden tensors written as safetensors and as a state dict into `dir`.
fn write_both(dir: &Path) -> TestResult {
  let (cases, datas) = golden_tensors();
  let views = common::views(&cases, &datas);

  safetensors::write(
    std::fs::File::create(dir.join("golden.safetensors"))?,
    &views,
    &metadata(),
  )?;
  torch::write_state_dict(std::fs::File::create(dir.join("golden.pt"))?, &views, None)?;

  Ok(())
}

#[test]
fn write_in_a_child() -> TestResult {
  // Run by `two_processes_write_the_same_bytes` in a child process; alone it does nothing.
  match std::env::var_os(CHILD_OUT) {
    Some(dir) => write_both(Path::new(&dir)),
    None => Ok(()),
  }
}

#[test]
fn two_processes_write_the_same_bytes() -> TestResult {
  let root = tempfile::tempdir()?;
  let dirs = ["one", "two", "here"].map(|name| root.path().join(name));
  for dir in &dirs {
    std::fs::create_dir(dir)?;
  }

  for dir in &dirs[..2] {
    let status = Command::new(std::env::current_exe()?)
      .args(["--exact", "write_in_a_child", "--test-threads", "1"])
      .env(CHILD_OUT, dir)
      .stdout(Stdio::null())
      .status()?;
    assert!(status.success());
  }

  write_both(&dirs[2])?;

  for name in ["golden.safetensors", "golden.pt"] {
    let one = std::fs::read(dirs[0].join(name))?;
    for dir in &dirs[1..] {
      assert!(
        std::fs::read(dir.join(name))? == one,
        "{name} differs between processes"
      );
    }
  }

  Ok(())
}

#[test]
fn a_written_file_reads_back_with_the_same_tensors_metadata_and_digest() -> TestResult {
  let (cases, datas) = golden_tensors();
  let views = common::views(&cases, &datas);

  let mut file = Vec::new();
  let written = safetensors::write(&mut file, &views, &metadata())?;
  let header = safetensors::header(&file)?;
  let read = header.views(&file)?;

  assert_eq!(written, file.len() as u64);
  assert_eq!(header.file_len(), written);
  assert_eq!(header.data_start % 8, 0, "the data section starts 8-aligned");
  assert_eq!(header.metadata, metadata());
  assert_eq!(
    digest::tensors(read.iter().copied()),
    digest::tensors(views.iter().copied())
  );
  for tensor in &header.tensors {
    let size = Dtype::from_name(&tensor.dtype).ok_or("an unknown dtype")?.size();
    assert_eq!(
      tensor.offset % size,
      0,
      "`{}` starts at a multiple of its element size",
      tensor.name
    );
  }

  Ok(())
}

#[test]
fn the_order_of_the_tensors_given_does_not_reach_the_bytes() -> TestResult {
  let (cases, datas) = golden_tensors();
  let views = common::views(&cases, &datas);
  let mut reversed = views.clone();
  reversed.reverse();

  let (mut one, mut two) = (Vec::new(), Vec::new());
  safetensors::write(&mut one, &views, &metadata())?;
  safetensors::write(&mut two, &reversed, &metadata())?;

  assert_eq!(one, two);

  Ok(())
}

#[test]
fn a_file_burn_wrote_reads_with_its_names_metadata_and_layout() -> TestResult {
  let file = fixture("burn_model.safetensors")?;

  let header = safetensors::header(&file)?;
  let contents = inspect_bytes(&file)?;

  assert_eq!(header.file_len(), file.len() as u64);
  assert_eq!(header.metadata.get("producer").map(String::as_str), Some("burn"));
  assert_eq!(header.tensors.len(), 6);
  assert_eq!(contents.format, FormatKind::Safetensors);
  assert_eq!(contents.tensors, header.tensors);

  Ok(())
}

#[test]
fn a_prefix_short_of_the_header_says_how_many_bytes_to_read() -> TestResult {
  let file = fixture("burn_model.safetensors")?;

  let FormatsError::Truncated { needed, .. } = refused(safetensors::header(&file[..20]))? else {
    return Err("a short prefix is not reported as truncated".into());
  };
  let header = safetensors::header(&file[..usize::try_from(needed)?])?;

  assert_eq!(header.data_start, needed);
  assert!(matches!(
    safetensors::header(&file[..3]),
    Err(FormatsError::Truncated { needed: 8, .. })
  ));

  Ok(())
}

#[test]
fn a_header_read_from_a_reader_takes_only_the_header_and_refuses_a_length_past_the_file() -> TestResult {
  let file = fixture("burn_model.safetensors")?;
  let len = u64::try_from(file.len())?;
  let mut reader = std::io::Cursor::new(&file);

  let header = safetensors::read_header(&mut reader, len, Path::new("burn_model.safetensors"))?;

  assert_eq!(header, safetensors::header(&file)?);
  assert_eq!(reader.position(), header.data_start, "nothing past the header is read");

  let mut short = std::io::Cursor::new(&file);
  let error = refused(safetensors::read_header(
    &mut short,
    header.data_start - 1,
    Path::new("cut"),
  ))?;

  assert!(
    matches!(error, FormatsError::Truncated { needed, have: 8, .. } if needed == header.data_start),
    "{error}"
  );
  assert_eq!(
    short.position(),
    8,
    "a length past the file is refused from the prefix alone"
  );

  Ok(())
}

#[test]
fn a_header_length_above_the_limit_is_refused_before_anything_is_read() -> TestResult {
  let mut file = u64::MAX.to_le_bytes().to_vec();
  file.extend_from_slice(b"{}");

  let error = refused(safetensors::header(&file))?;

  assert!(
    matches!(
      error,
      FormatsError::TooLarge {
        size: u64::MAX,
        limit: MAX_HEADER_BYTES,
        ..
      }
    ),
    "{error}"
  );

  Ok(())
}

#[test]
fn overlapping_short_or_unknown_tensors_are_malformed() {
  let header = |json: &str| {
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(json.as_bytes());
    file.resize(file.len() + 64, 0);
    safetensors::header(&file).map(|_| ())
  };

  let overlap =
    r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
  let short = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
  let unknown = r#"{"a":{"dtype":"Q7","shape":[1],"data_offsets":[0,1]}}"#;
  let fp8 = r#"{"a":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[0,4]}}"#;

  for json in [overlap, short, unknown, "[1]", "{"] {
    assert!(matches!(header(json), Err(FormatsError::Malformed { .. })), "{json}");
  }

  assert!(header(fp8).is_ok(), "a type with no Dtype still reads");
}

#[test]
fn the_reserved_name_and_a_repeated_name_are_refused() -> TestResult {
  let bytes = [0_u8; 4];
  let reserved = TensorView {
    name: "__metadata__",
    dtype: Dtype::F32,
    shape: &[1],
    bytes: &bytes,
  };
  let fine = TensorView { name: "w", ..reserved };

  let reserved = refused(safetensors::write(Vec::new(), &[reserved], &BTreeMap::new()))?;
  let twice = refused(safetensors::write(Vec::new(), &[fine, fine], &BTreeMap::new()))?;

  assert!(reserved.to_string().contains("reserved"), "{reserved}");
  assert!(twice.to_string().contains("used twice"), "{twice}");

  Ok(())
}

#[test]
fn a_file_cut_short_is_refused_by_inspect() -> TestResult {
  let root = tempfile::tempdir()?;
  let path = root.path().join("cut.safetensors");
  let file = fixture("burn_model.safetensors")?;
  std::fs::write(&path, &file[..file.len() - 1])?;

  let error = refused(inspect(&path))?;

  assert!(error.to_string().contains("its header describes"), "{error}");

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

  #[test]
  fn a_truncated_or_bit_flipped_file_is_an_error_never_a_panic(edit in common::edits()) {
    let bytes = mutate(&fixture_case("burn_model.safetensors")?, &edit);

    if let Ok(header) = safetensors::header(&bytes) {
      let _ = header.views(&bytes);
    }

    let _ = inspect_bytes(&bytes);
  }
}
