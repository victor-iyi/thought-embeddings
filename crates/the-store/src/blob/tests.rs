//! Unit tests of blob edge cases: an empty frame, a flush mid-stream, refused paths and the debug output.

use std::fs;

use super::*;
use crate::testing::TestResult;

#[test]
fn an_empty_blob_is_a_valid_frame_that_reads_back_empty() -> TestResult {
  let dir = tempfile::tempdir()?;
  let entry = BlobWriter::create(dir.path(), "empty.zst")?.finish()?;

  assert!(entry.bytes > 0, "even an empty frame has a header");

  assert_eq!(
    entry.blake3,
    crate::Key::from(blake3::hash(&fs::read(dir.path().join("empty.zst"))?))
  );

  let mut back = Vec::new();
  Blob::open(dir.path().join("empty.zst"))?.read_to_end(&mut back)?;

  assert_eq!(back, b"");

  Ok(())
}

#[test]
fn a_flush_mid_stream_leaves_one_readable_frame_and_an_exact_entry() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = BlobWriter::create(dir.path(), "flushed.zst")?;
  writer.write_all(b"first half, ")?;
  writer.flush()?;
  writer.write_all(b"second half")?;

  let entry = writer.finish()?;
  let on_disk = fs::read(dir.path().join("flushed.zst"))?;

  assert_eq!(entry.bytes, on_disk.len() as u64);
  assert_eq!(entry.blake3, crate::Key::from(blake3::hash(&on_disk)));

  let mut back = String::new();
  Blob::open(dir.path().join("flushed.zst"))?.read_to_string(&mut back)?;

  assert_eq!(back, "first half, second half");

  Ok(())
}

#[test]
fn refused_paths_and_missing_files_are_typed_errors() -> TestResult {
  let dir = tempfile::tempdir()?;

  assert!(matches!(
    BlobWriter::create(dir.path(), "/abs.zst"),
    Err(StoreError::InvalidPath(_))
  ));

  assert!(matches!(
    BlobWriter::create(dir.path(), "x/.DS_Store"),
    Err(StoreError::ReservedPath(_))
  ));

  // A file where a parent directory should be.
  fs::write(dir.path().join("taken"), b"")?;

  assert!(matches!(
    BlobWriter::create(dir.path(), "taken/inner.zst"),
    Err(StoreError::Io { .. })
  ));

  assert!(matches!(
    Blob::open(dir.path().join("missing.zst")),
    Err(StoreError::Io { .. })
  ));

  Ok(())
}

#[test]
fn debug_output_names_the_file_and_nothing_else() -> TestResult {
  let dir = tempfile::tempdir()?;
  let writer = BlobWriter::create(dir.path(), "dbg.zst")?;
  let shown = format!("{writer:?}");

  assert!(shown.starts_with("BlobWriter") && shown.contains("dbg.zst"), "{shown}");

  writer.finish()?;
  assert_eq!(format!("{:?}", Blob::open(dir.path().join("dbg.zst"))?), "Blob { .. }");

  Ok(())
}
