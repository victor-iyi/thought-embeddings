//! `zte-rs ingest`: parse pins an unverified corpus, and verify fails loudly unless every file passes.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use zte::store::Store;

type TestResult = Result<(), Box<dyn std::error::Error>>;

// One data element: its tag, then the payload padded to 8 bytes.
fn element(dtype: u32, payload: &[u8]) -> Vec<u8> {
  let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
  let mut out = [dtype.to_le_bytes(), len.to_le_bytes()].concat();
  out.extend_from_slice(payload);
  out.resize(out.len().next_multiple_of(8), 0);
  out
}

// A small data element (payload of at most 4 bytes packed into the tag), as MATLAB writes them.
fn small(dtype: u32, payload: &[u8]) -> Vec<u8> {
  let len = u32::try_from(payload.len()).unwrap_or(4);
  let mut out = ((len << 16) | dtype).to_le_bytes().to_vec();
  out.extend_from_slice(payload);
  out.resize(8, 0);
  out
}

/// A MAT v5 file holding `sentenceData`, a `1 x 1` struct whose one field `content` is the char `text` (ASCII).
fn results_file(text: &str) -> Vec<u8> {
  const MI_INT8: u32 = 1;
  const MI_INT32: u32 = 5;
  const MI_UINT32: u32 = 6;
  const MI_MATRIX: u32 = 14;
  const MI_UTF8: u32 = 16;
  let flags = |class: u8| element(MI_UINT32, &[class, 0, 0, 0, 0, 0, 0, 0]);
  let n = u8::try_from(text.len()).unwrap_or(0);
  let content = [
    flags(4),
    element(MI_INT32, &[1, 0, 0, 0, n, 0, 0, 0]),
    element(MI_INT8, b""),
    element(MI_UTF8, text.as_bytes()),
  ]
  .concat();
  let sentence = [
    flags(2),
    element(MI_INT32, &[1, 0, 0, 0, 1, 0, 0, 0]),
    element(MI_INT8, b"sentenceData"),
    small(MI_INT32, &8_u32.to_le_bytes()),
    element(MI_INT8, b"content\0"),
    element(MI_MATRIX, &content),
  ]
  .concat();

  let mut file = format!("{:<116}", "MATLAB 5.0 MAT-file, written by the zte-rs CLI tests").into_bytes();
  file.extend_from_slice(&[0; 8]);
  file.extend_from_slice(&0x0100_u16.to_le_bytes());
  file.extend_from_slice(b"IM");
  file.extend(element(MI_MATRIX, &sentence));
  file
}

fn zte_rs(store: &Path, args: &[&str]) -> Result<Output, std::io::Error> {
  Command::new(env!("CARGO_BIN_EXE_zte-rs"))
    .arg("--store")
    .arg(store)
    .args(["--color", "never", "-q"])
    .args(args)
    .env_remove("ZTE_STORE_REMOTE")
    .output()
}

fn text(bytes: &[u8]) -> String {
  String::from_utf8_lossy(bytes).into_owned()
}

/// Copies each parsed file's own digest into `references` as `<stem>.json`: a reference that must pass.
fn copy_own_digests(store_root: &Path, references: &Path, names: &[&str]) -> TestResult {
  let store = Store::open(store_root)?;
  let (_, index) = zte::ingest::pinned_index(&store)?.ok_or("an index is pinned")?;
  for file in index.files.iter().filter(|f| names.contains(&f.name.as_str())) {
    let digest = store.get(&file.digest)?.ok_or("the digest is in the store")?;
    let stem = file.name.trim_end_matches(".mat");
    fs::copy(digest.path("digest.json")?, references.join(format!("{stem}.json")))?;
  }

  Ok(())
}

#[test]
fn parse_says_the_corpus_is_unverified_and_verify_fails_on_a_missing_or_empty_directory() -> TestResult {
  let work = tempfile::tempdir()?;
  let (corpus, store) = (work.path().join("corpus"), work.path().join("store"));
  fs::create_dir(&corpus)?;
  fs::write(corpus.join("resultsZAA_NR.mat"), results_file("x"))?;

  let parsed = zte_rs(
    &store,
    &["ingest", "parse", "--corpus", corpus.to_str().ok_or("utf-8")?],
  )?;
  assert!(parsed.status.success(), "{}", text(&parsed.stderr));
  assert!(text(&parsed.stdout).contains("UNVERIFIED"), "{}", text(&parsed.stdout));

  let typo = work.path().join("no-such-dir");
  let missing = zte_rs(&store, &["ingest", "verify", "--parity", typo.to_str().ok_or("utf-8")?])?;
  assert!(
    !missing.status.success(),
    "a mistyped reference path must not read as success"
  );
  assert!(
    text(&missing.stderr).contains("not a directory"),
    "{}",
    text(&missing.stderr)
  );

  let empty = work.path().join("empty");
  fs::create_dir(&empty)?;
  let none = zte_rs(
    &store,
    &["ingest", "verify", "--parity", empty.to_str().ok_or("utf-8")?],
  )?;
  assert!(!none.status.success());
  assert!(
    text(&none.stderr).contains("no reference digest"),
    "{}",
    text(&none.stderr)
  );

  Ok(())
}

#[test]
fn verify_fails_on_a_partial_reference_set_unless_allowed_and_passes_on_a_full_one() -> TestResult {
  let work = tempfile::tempdir()?;
  let (corpus, store, references) = (
    work.path().join("corpus"),
    work.path().join("store"),
    work.path().join("references"),
  );
  fs::create_dir(&corpus)?;
  fs::create_dir(&references)?;
  fs::write(corpus.join("resultsZAA_NR.mat"), results_file("x"))?;
  fs::write(corpus.join("resultsZAB_SR.mat"), results_file("yz"))?;
  let parity = references.to_str().ok_or("utf-8")?;
  let parsed = zte_rs(
    &store,
    &["ingest", "parse", "--corpus", corpus.to_str().ok_or("utf-8")?],
  )?;
  assert!(parsed.status.success(), "{}", text(&parsed.stderr));

  copy_own_digests(&store, &references, &["resultsZAA_NR.mat"])?;
  let partial = zte_rs(&store, &["ingest", "verify", "--parity", parity])?;
  assert!(!partial.status.success(), "one file has no reference");
  assert!(
    text(&partial.stderr).contains("resultsZAB_SR.mat"),
    "{}",
    text(&partial.stderr)
  );
  let allowed = zte_rs(&store, &["ingest", "verify", "--parity", parity, "--allow-missing"])?;
  assert!(allowed.status.success(), "{}", text(&allowed.stderr));
  assert!(
    text(&allowed.stdout).contains("UNVERIFIED"),
    "{}",
    text(&allowed.stdout)
  );

  copy_own_digests(&store, &references, &["resultsZAB_SR.mat"])?;
  let full = zte_rs(&store, &["ingest", "verify", "--parity", parity])?;
  assert!(full.status.success(), "{}", text(&full.stderr));
  let status = zte_rs(&store, &["ingest", "status"])?;
  assert!(text(&status.stdout).contains(", verified"), "{}", text(&status.stdout));

  Ok(())
}
