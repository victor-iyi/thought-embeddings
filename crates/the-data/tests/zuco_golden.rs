//! Golden bytes: what the ZuCo adapters write must not change without a version bump.
//!
//! The store keys an artifact by its producer's name, version and dependency closure, never by its source code, so a
//! change to what a producer writes (or to a helper of `the-adapter` it calls) is invisible to the cache unless its
//! version moves. These tests pin the bytes of the shared helpers' outputs and of whole artifacts written from a
//! synthetic fixture: when one fails, bump the version the changed bytes are keyed by (`LAYOUT_VERSION` for L2, the
//! corpus's `ADAPTER_VERSION` for a recording, `DIGEST_SPEC` for a digest), then update the pinned value.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod synthetic;

use std::fs;
use std::path::Path;

use synthetic::{as_zuco2, corpus_value, write_corpus_file, write_corpus_file_v73};
use the_adapter::Unit;
use the_adapter::mat::decode_utf16_le;
use the_adapter::samples::{Precision, rounding_loss, to_f32_le};
use the_data::zuco::{Corpus, L2File, digest, lower_file};
use the_data::{zuco1, zuco2};
use the_store::Cancel;

/// The doubles every helper golden is computed from: exact, inexact, signed zero, the extremes and non-finite values.
const DOUBLES: [f64; 10] = [
  1.0,
  0.1,
  -0.0,
  1_000_000.1,
  1e-50,
  1e300,
  -3.402_823_5e38,
  f64::NAN,
  f64::NEG_INFINITY,
  12_345_678.123_456_79,
];

fn le_bytes(values: &[f64]) -> Vec<u8> {
  values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn doubles_lower_to_the_same_f32_bits_and_singles_keep_theirs() {
  let mut out = Vec::new();

  to_f32_le(&le_bytes(&DOUBLES), Precision::Double, &mut out);

  let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();

  assert_eq!(
    bits,
    [
      0x3f80_0000,
      0x3dcc_cccd,
      0x8000_0000,
      0x4974_2402,
      0x0000_0000,
      0x7f80_0000,
      0xff7f_ffff,
      0x7fc0_0000,
      0xff80_0000,
      0x4b3c_614e,
    ]
  );

  let singles: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
  to_f32_le(&singles, Precision::Single, &mut out);

  assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits, "bit for bit");
}

#[test]
fn the_rounding_loss_of_the_doubles_is_the_pinned_count_and_largest_change() {
  let loss = rounding_loss(&le_bytes(&DOUBLES));

  assert_eq!(
    loss.changed, 6,
    "0.1, 1000000.1, 1e-50, 1e300, -3.4028235e38 and 12345678.12..."
  );

  assert!(loss.max_abs.is_infinite(), "1e300 overflows f32: {}", loss.max_abs);

  let finite = rounding_loss(&le_bytes(&[0.1, 1_000_000.1, 12_345_678.123_456_79]));
  assert_eq!((finite.changed, finite.max_abs.to_bits()), (3, 0x3fbf_9add_3800_0000));
}

#[test]
fn utf16_decodes_to_the_pinned_text_with_lone_surrogates_replaced() {
  let units: Vec<u8> = [0x0048_u16, 0x00e9, 0xd83d, 0xde00, 0xdc00, 0x0021, 0xd800]
    .iter()
    .flat_map(|u| u.to_le_bytes())
    .collect();

  let mut text = String::from(">");

  decode_utf16_le(&units, &mut text);

  assert_eq!(text, ">H\u{e9}\u{1f600}\u{fffd}!\u{fffd}");
}

/// BLAKE3 over every file of `dir`, in path order: each relative path, a zero byte, its length and its bytes.
fn tree_digest(dir: &Path) -> String {
  fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, Vec<u8>)>) {
    for entry in fs::read_dir(dir).unwrap() {
      let path = entry.unwrap().path();

      if path.is_dir() {
        walk(root, &path, files);
      } else {
        let relative = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        files.push((relative, fs::read(&path).unwrap()));
      }
    }
  }

  let mut files = Vec::new();
  walk(dir, dir, &mut files);
  files.sort();

  let mut hasher = blake3::Hasher::new();

  for (path, bytes) in &files {
    hasher.update(path.as_bytes());
    hasher.update(&[0]);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
  }

  hasher.finalize().to_hex().to_string()
}

/// The unit of results file `name` of subject `subject`, task NR.
fn unit(name: &str, subject: &str) -> Unit {
  Unit {
    name: name.to_owned(),
    subject: subject.to_owned(),
    session: None,
    task: Some("NR".to_owned()),
    files: vec![name.to_owned()],
    bytes: 0,
  }
}

/// Lowers the L2 artifact in `work/l2` as `corpus` into `work/ir`; returns the L2, IR and digest-JSON golden values.
fn lowered(corpus: &Corpus, work: &Path, unit: &Unit) -> (String, String, String) {
  let l2 = L2File::open(work.join("l2")).unwrap();
  lower_file(corpus, &l2, unit, &[], &work.join("ir"), &Cancel::new()).unwrap();

  let digest = the_adapter::parity::to_json(&digest(&l2, &Cancel::new()).unwrap()).unwrap();

  (
    tree_digest(&work.join("l2")),
    tree_digest(&work.join("ir")),
    blake3::hash(&digest).to_hex().to_string(),
  )
}

#[test]
fn the_zuco1_fixture_parses_lowers_and_digests_to_the_pinned_bytes() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());

  zuco1::write_l2(
    fs::File::open(&source).unwrap(),
    &source,
    &work.path().join("l2"),
    &Cancel::new(),
    &mut |_| {},
  )
  .unwrap();

  let (l2, ir, digest) = lowered(&zuco1::ZUCO1, work.path(), &unit("resultsZAA_NR.mat", "ZAA"));

  assert_eq!(
    l2, "ebb09fed060807c729888c0d2121c0d34afaadbce900cafe2a7e5e104fd7fed4",
    "L2 (LAYOUT_VERSION)"
  );

  assert_eq!(
    ir, "0c3e19ad1b54b09995abe04ce74e1efeadca5c891ec11a823a3c10102e0a277c",
    "the recording (zuco1::ADAPTER_VERSION)"
  );

  assert_eq!(
    digest, "4232919da1ca0d68f32d40f500b91de82cc47362fe0dafcf9707c3fc82a0496e",
    "the digest (DIGEST_SPEC)"
  );
}

#[test]
fn the_zuco2_fixture_parses_lowers_and_digests_to_the_pinned_bytes_in_either_read_order() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file_v73(work.path(), "resultsYAA_NR.mat", &as_zuco2(&corpus_value()), true);
  let mut golden = Vec::new();

  for in_order in [true, false] {
    let dir = work.path().join(format!("in_order_{in_order}"));

    zuco2::write_l2(
      fs::File::open(&source).unwrap(),
      in_order,
      &source,
      &dir.join("l2"),
      &Cancel::new(),
      &mut |_| {},
    )
    .unwrap();

    golden.push(lowered(&zuco2::ZUCO2, &dir, &unit("resultsYAA_NR.mat", "YAA")));
  }

  assert_eq!(golden[0], golden[1], "the read order changes nothing written");

  let (l2, ir, digest) = &golden[0];

  assert_eq!(
    l2, "540295c0fbda1d23cde8b36f96d4eb131c8ab3855d6001fc51686e7482b63f02",
    "L2 (LAYOUT_VERSION)"
  );

  assert_eq!(
    ir, "c5705d1bf50ba7cf5af081bd0e2cb62249655c40c978e475e057e89e69a114c1",
    "the recording (zuco2::ADAPTER_VERSION)"
  );

  assert_eq!(
    digest, "34b04b0bc0df26790b3033644b541240e6d5196987bef8a6dce97b2bf8c55767",
    "the digest (DIGEST_SPEC)"
  );
}
