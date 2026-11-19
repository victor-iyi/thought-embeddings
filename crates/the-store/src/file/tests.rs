//! Unit tests of the file writer: the entry it gives is that of the bytes on disk, a flush puts them there, and a
//! refused path is a typed error.

use std::fs;

use super::*;
use crate::key::Key;
use crate::testing::{TestResult, bytes};

#[test]
fn a_file_written_whole_or_in_pieces_gets_the_entry_of_its_bytes_on_disk() -> TestResult {
  let dir = tempfile::tempdir()?;

  // Empty, small, just past where hashing and writing overlap, and several steps with a ragged end.
  for len in [0, 1, 4096, (256 << 10) + 1, (3 << 20) + 17] {
    let data = bytes(len);
    let whole = write_file(dir.path(), "whole.bin", &data)?;
    let mut writer = FileWriter::create(dir.path(), "pieces.bin")?;

    for piece in data.chunks(70_001) {
      writer.write_all(piece)?;
    }

    let pieces = writer.finish()?;

    for entry in [&whole, &pieces] {
      let on_disk = fs::read(dir.path().join(&entry.path))?;

      assert_eq!(on_disk, data, "{} at {len} bytes", entry.path);
      assert_eq!(entry.bytes, len as u64, "{}", entry.path);

      assert_eq!(
        entry.blake3,
        Key::from(blake3::hash(&data)),
        "{} at {len} bytes",
        entry.path
      );
    }
  }

  Ok(())
}

#[test]
fn a_flush_puts_every_byte_written_so_far_on_disk() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = FileWriter::create(dir.path(), "log.txt")?;
  writer.write_all(b"first line\n")?;

  assert_eq!(
    fs::read(dir.path().join("log.txt"))?,
    b"",
    "held until a step fills or a flush"
  );

  writer.flush()?;

  assert_eq!(fs::read(dir.path().join("log.txt"))?, b"first line\n");

  writer.write_all(b"second line\n")?;

  let entry = writer.finish()?;

  assert_eq!(entry.blake3, Key::from(blake3::hash(b"first line\nsecond line\n")));
  assert_eq!(fs::read(dir.path().join("log.txt"))?, b"first line\nsecond line\n");

  Ok(())
}

#[test]
fn refused_paths_are_typed_errors_and_parents_are_created() -> TestResult {
  let dir = tempfile::tempdir()?;

  assert!(matches!(
    write_file(dir.path(), "../escape.bin", b"x"),
    Err(StoreError::InvalidPath(_))
  ));

  assert!(matches!(
    FileWriter::create(dir.path(), "manifest.json"),
    Err(StoreError::InvalidPath(_))
  ));

  assert!(matches!(
    write_file(dir.path(), "a/.DS_Store", b"x"),
    Err(StoreError::ReservedPath(_))
  ));

  // A file where a parent directory should be.
  fs::write(dir.path().join("taken"), b"")?;

  assert!(matches!(
    write_file(dir.path(), "taken/inner.bin", b"x"),
    Err(StoreError::Io { .. })
  ));

  let entry = write_file(dir.path(), "deep//er/./file.bin", b"x")?;
  assert_eq!(entry.path, "deep/er/file.bin");
  assert!(dir.path().join("deep/er/file.bin").is_file());

  Ok(())
}
