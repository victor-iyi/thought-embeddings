//! Blob files: what is written reads back, and the entry returned is the hash of the compressed bytes on disk.

mod common;

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

use common::{TestResult, assert_entry_matches_disk, on_threads};
use the_store::{Blob, BlobWriter, FileEntry, StoreError};

#[test]
fn a_blob_round_trips_and_hashes_its_compressed_bytes() -> TestResult {
  let dir = tempfile::tempdir()?;
  let payload: Vec<u8> = b"band power, misc tables, cold data; ".repeat(10_000);
  let mut writer = BlobWriter::create(dir.path(), "fields/fields.zst")?;

  for piece in payload.chunks(4097) {
    writer.write_all(piece)?;
  }

  let entry = writer.finish()?;
  assert_entry_matches_disk(dir.path(), &entry)?;

  assert!(entry.bytes < payload.len() as u64 / 10, "repetitive data compresses");

  let mut back = Vec::new();
  Blob::open(dir.path().join("fields/fields.zst"))?.read_to_end(&mut back)?;

  assert_eq!(back, payload);

  Ok(())
}

/// Bytes that compress a little, so the frame is several megabytes: runs of varying length of a wandering value.
fn payload(len: usize) -> Vec<u8> {
  let mut state = 0x9e37_79b9_u32;

  (0..len)
    .map(|i| {
      if i % 7 == 0 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
      }

      state.to_le_bytes()[i % 3]
    })
    .collect()
}

/// Writes `payload` as the blob `name` under `dir`, `piece` bytes per call.
fn written(dir: &Path, name: &str, payload: &[u8], piece: usize) -> Result<FileEntry, StoreError> {
  let mut writer = BlobWriter::create(dir, name)?;

  for piece in payload.chunks(piece) {
    writer.write_all(piece).map_err(|source| StoreError::Io {
      path: dir.join(name),
      source,
    })?;
  }

  writer.finish()
}

// A deterministic producer may write its bytes in any pieces (a parser hands over what it has), and the store may
// run it on any number of threads. Neither may show in the frame.
#[test]
fn the_frame_depends_on_the_bytes_alone_not_on_the_pieces_or_the_threads() -> TestResult {
  let dir = tempfile::tempdir()?;
  let payload = payload(6 << 20);
  let whole = written(dir.path(), "whole.zst", &payload, payload.len())?;

  assert_entry_matches_disk(dir.path(), &whole)?;

  assert!(
    whole.bytes > 2 << 20,
    "the frame spans more than two steps: {} bytes",
    whole.bytes
  );

  let frame = fs::read(dir.path().join("whole.zst"))?;

  for piece in [1, 4097, 1 << 20] {
    // One byte per call is slow, and a megabyte of it says as much as six.
    let payload = if piece == 1 { &payload[..1 << 20] } else { &payload[..] };
    let reference = written(dir.path(), "reference.zst", payload, payload.len())?;

    for threads in [1, 8] {
      let entry = on_threads(threads, || written(dir.path(), "pieces.zst", payload, piece))??;

      assert_eq!(
        (entry.bytes, entry.blake3),
        (reference.bytes, reference.blake3),
        "{piece} bytes per call on {threads} threads"
      );
    }
  }

  assert!(
    fs::read(dir.path().join("pieces.zst"))? == frame,
    "the same bytes on disk"
  );

  Ok(())
}

#[test]
fn an_exact_read_takes_a_blob_of_the_size_named_and_no_other() -> TestResult {
  let dir = tempfile::tempdir()?;
  let payload = payload(300_000);
  written(dir.path(), "frame.zst", &payload, 65_536)?;
  written(dir.path(), "empty.zst", &[], 1)?;

  let path = dir.path().join("frame.zst");

  assert!(
    Blob::read_exact_len(&path, payload.len())? == payload,
    "the bytes read back are the bytes written"
  );

  assert_eq!(Blob::read_exact_len(dir.path().join("empty.zst"), 0)?, b"");

  let kind = |result: Result<Vec<u8>, StoreError>| match result {
    Err(StoreError::Io { source, .. }) => Some(source.kind()),
    _ => None,
  };

  assert_eq!(
    kind(Blob::read_exact_len(&path, payload.len() + 1)),
    Some(ErrorKind::UnexpectedEof),
    "one byte short"
  );

  assert_eq!(
    kind(Blob::read_exact_len(&path, payload.len() - 1)),
    Some(ErrorKind::InvalidData),
    "one byte too many"
  );

  assert_eq!(
    kind(Blob::read_exact_len(dir.path().join("empty.zst"), 1)),
    Some(ErrorKind::UnexpectedEof)
  );

  fs::write(dir.path().join("plain.txt"), b"not zstd")?;

  assert!(matches!(
    Blob::read_exact_len(dir.path().join("plain.txt"), 8),
    Err(StoreError::Io { .. })
  ));

  assert!(matches!(
    Blob::read_exact_len(dir.path().join("absent.zst"), 0),
    Err(StoreError::Io { .. })
  ));

  Ok(())
}
