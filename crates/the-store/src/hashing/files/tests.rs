//! Unit tests of whole-file hashing: a source and a mapped store file hash alike across step boundaries, a step is
//! filled whole however short the reads, and a file is hashed to its real end.

use std::fs;
use std::io::{Seek, SeekFrom};

use super::*;
use crate::testing::{TestResult, bytes};

#[test]
fn hashing_a_source_and_mapping_a_store_file_agree_across_step_boundaries() -> TestResult {
  let dir = tempfile::tempdir()?;

  for len in [
    0,
    1,
    SOURCE_STEP_MIN - 1,
    SOURCE_STEP_MIN,
    SOURCE_STEP - 1,
    SOURCE_STEP,
    SOURCE_STEP + 1,
    2 * SOURCE_STEP + 7,
    // Many steps: both buffers take several turns each.
    9 * SOURCE_STEP + SOURCE_STEP_MIN + 3,
  ] {
    let bytes = bytes(len);
    let path = dir.path().join("f.bin");
    fs::write(&path, &bytes)?;

    let expected = (len as u64, Key::from(blake3::hash(&bytes)));
    assert_eq!(hash_source(&path, len as u64)?, expected, "source, {len} bytes");
    assert_eq!(hash_file(&path)?, expected, "mapped, {len} bytes");
  }

  assert!(matches!(
    hash_source(&dir.path().join("absent"), 0),
    Err(StoreError::Io { .. })
  ));

  assert!(matches!(
    hash_file(&dir.path().join("absent")),
    Err(StoreError::Io { .. })
  ));

  Ok(())
}

/// A reader that hands out at most seven bytes per call and is interrupted before every third one.
struct Trickle<'a> {
  left: &'a [u8],
  calls: usize,
}

impl Read for Trickle<'_> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.calls += 1;

    if self.calls.is_multiple_of(3) {
      return Err(io::ErrorKind::Interrupted.into());
    }

    let take = self.left.len().min(buf.len()).min(7);
    buf[..take].copy_from_slice(&self.left[..take]);
    self.left = &self.left[take..];

    Ok(take)
  }
}

#[test]
fn a_step_is_filled_whole_however_little_one_read_returns() -> TestResult {
  let bytes = bytes(1000);

  let mut reader = Trickle { left: &bytes, calls: 0 };

  let mut step = [0_u8; 300];

  assert_eq!(
    fill(&mut reader, &mut step)?,
    300,
    "a short read is not the end of the file"
  );

  assert_eq!(step, bytes[..300]);

  let mut rest = [0_u8; 900];

  assert_eq!(
    fill(&mut reader, &mut rest)?,
    700,
    "only the end of the file leaves a step short"
  );

  // The same reader behind the whole loop: the hash is the plain one.
  let long = self::bytes(2 * SOURCE_STEP_MIN + 5);

  let mut reader = Trickle { left: &long, calls: 0 };

  let mut hasher = blake3::Hasher::new();
  let read = hash_rest(&mut reader, Path::new("trickle"), 0, 0, &mut hasher)?;

  assert_eq!((read, hasher.finalize()), (long.len() as u64, blake3::hash(&long)));

  Ok(())
}

#[test]
fn a_file_is_hashed_to_its_real_end_whatever_size_was_expected() -> TestResult {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("grew.bin");
  let bytes = bytes(3 * SOURCE_STEP_MIN + 11);
  fs::write(&path, &bytes)?;

  // Expected empty, expected shorter, expected exactly, expected far longer: the bytes on disk decide.
  for expected in [0, 5, bytes.len() as u64, 1 << 40] {
    assert_eq!(
      hash_source(&path, expected)?,
      (bytes.len() as u64, Key::from(blake3::hash(&bytes))),
      "expected {expected}"
    );
  }

  Ok(())
}

#[test]
fn the_rest_of_a_file_extends_a_hasher_that_holds_its_start() -> TestResult {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("rest.bin");
  let bytes = bytes(SOURCE_STEP + 3 * SOURCE_STEP_MIN);
  fs::write(&path, &bytes)?;

  // Starts on a step boundary, one byte off either side of one, and at the very end.
  for from in [0, 1, SOURCE_STEP - 1, SOURCE_STEP, SOURCE_STEP + 1, bytes.len()] {
    let mut file = File::open(&path)?;
    file.seek(SeekFrom::Start(from as u64))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..from]);

    let read = hash_rest(&mut file, &path, from as u64, bytes.len() as u64, &mut hasher)?;

    assert_eq!(read, (bytes.len() - from) as u64, "from {from}");
    assert_eq!(hasher.finalize(), blake3::hash(&bytes), "from {from}");
  }

  Ok(())
}

#[test]
fn hash_files_keeps_the_order_it_was_given_and_names_a_missing_file() -> TestResult {
  let dir = tempfile::tempdir()?;
  fs::write(dir.path().join("b"), b"bb")?;
  fs::write(dir.path().join("a"), b"a")?;

  let entries = hash_files(dir.path(), &["b".to_owned(), "a".to_owned()])?;

  assert_eq!(
    entries.iter().map(|e| (e.path.as_str(), e.bytes)).collect::<Vec<_>>(),
    [("b", 2), ("a", 1)]
  );

  assert_eq!(entries[0].blake3, Key::from(blake3::hash(b"bb")));

  let missing = hash_files(dir.path(), &["a".to_owned(), "gone".to_owned()]);
  assert!(matches!(missing, Err(StoreError::Io { path, .. }) if path.ends_with("gone")));

  Ok(())
}

#[test]
fn a_source_hashed_and_remembered_reports_each_step_and_stops_at_a_cancellation() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path().join("store"))?;
  let path = dir.path().join("source.bin");

  for len in [
    0,
    1,
    SOURCE_STEP - 1,
    SOURCE_STEP,
    SOURCE_STEP + 1,
    3 * SOURCE_STEP + 17,
  ] {
    let bytes = bytes(len);
    fs::write(&path, &bytes)?;

    let mut steps = Vec::new();
    let (key, size) = store.hash_and_remember(&path, &Cancel::new(), |step| steps.push(step))?;

    assert_eq!(
      (key, size),
      (Key::from(blake3::hash(&bytes)), len as u64),
      "{len} bytes"
    );
    assert_eq!(
      steps.iter().sum::<u64>(),
      len as u64,
      "{len} bytes: every byte told once"
    );
    assert!(
      steps.iter().all(|&step| step <= SOURCE_STEP as u64),
      "{len} bytes: {steps:?}"
    );
    assert_eq!(store.cached_fingerprint(&path)?, Some(key), "{len} bytes: remembered");
  }

  let cancel = Cancel::new();
  cancel.cancel();

  let mut told = 0;
  let stopped = store.hash_and_remember(&path, &cancel, |step| told += step);

  assert!(matches!(stopped, Err(StoreError::Cancelled)), "{stopped:?}");
  assert_eq!(told, 0, "nothing was read");

  Ok(())
}
