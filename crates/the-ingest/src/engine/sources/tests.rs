//! Tests of the source readers: hashing in place of a parse, piece sizes and what a rehash reports.

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use the_adapter::{IngestError, Job, Unit};
use the_store::{Cancel, Determinism, Key, Recipe, Store, producer};

use super::{HASH_PIECE, Seen, hash, piece_len, rehash_unchanged, seen};
use crate::index::SourceRecord;
use crate::test_support::{TestResult, bytes};

/// A recipe keyed by the sources' fingerprints alone.
fn recipe(sources: &[SourceRecord]) -> Recipe {
  Recipe::new("test.rehash", producer!("the-ingest/test-rehash", 1)).inputs(sources.iter().map(|source| source.blake3))
}

/// A unit of the one file `S1.bin`.
fn unit() -> Unit {
  Unit {
    name: "S1".to_owned(),
    subject: "S1".to_owned(),
    session: None,
    task: None,
    files: vec!["S1.bin".to_owned()],
    bytes: 0,
  }
}

#[test]
fn a_hash_that_stands_in_for_a_parse_stops_at_a_cancellation_and_reports_its_progress() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let root = work.path().join("source");
  fs::create_dir_all(&root)?;

  // More than one piece, so the hash looks at the flag more than once.
  let bytes = bytes(HASH_PIECE + 10);

  fs::write(root.join("S1.bin"), &bytes)?;

  // As the last build left it: its record, and the artifact that record names. The fingerprint is not cached.
  let previous = [SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: Key::from(blake3::hash(&bytes)),
    bytes: bytes.len() as u64,
  }];

  store.get_or_create(&recipe(&previous), Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("out"), b"made")?)
  })?;

  let lost = [seen(&store, &root.join("S1.bin"), "S1.bin", 0, Some(&previous))?];

  assert!(
    matches!(&lost[0], Seen::Lost { expected: Some(key), bytes: size } if *key == previous[0].blake3 && *size == bytes.len() as u64),
    "a file of the recorded size is expected to hold the recorded bytes"
  );

  let keyed = |sources: &[SourceRecord]| Ok(recipe(sources));
  let reported = AtomicU64::new(0);
  let progress = |total: u64| reported.store(total, Ordering::Relaxed);

  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = rehash_unchanged(&store, &root, &unit(), &lost, &keyed, &Job::new(&cancel, &progress));

  assert!(matches!(stopped, Err(IngestError::Cancelled)), "{stopped:?}");
  assert_eq!(reported.load(Ordering::Relaxed), 0, "nothing was hashed");
  assert_eq!(store.cached_fingerprint(root.join("S1.bin"))?, None);

  let live = Cancel::new();
  let records = rehash_unchanged(&store, &root, &unit(), &lost, &keyed, &Job::new(&live, &progress))?;

  assert_eq!(records.as_deref(), Some(&previous[..]));

  assert_eq!(
    reported.load(Ordering::Relaxed),
    bytes.len() as u64,
    "every byte hashed was reported"
  );

  assert_eq!(store.cached_fingerprint(root.join("S1.bin"))?, Some(previous[0].blake3));

  Ok(())
}

#[test]
fn a_hash_holds_one_piece_at_most_and_less_for_a_short_file() -> TestResult {
  assert_eq!(
    piece_len(0),
    1,
    "an empty file still gets a buffer, so one that grew is read to its end"
  );
  assert_eq!(piece_len(13), 13);
  assert_eq!(piece_len(HASH_PIECE as u64), HASH_PIECE);
  assert_eq!(
    piece_len(64 * HASH_PIECE as u64),
    HASH_PIECE,
    "never more than one piece"
  );
  assert_eq!(piece_len(u64::MAX), HASH_PIECE);
  assert_eq!(HASH_PIECE, 1 << 20, "ten units hashing at once hold ten of these");

  // Whatever the buffer, the fingerprint is the file's: empty, shorter than a piece, a piece, and several pieces
  // with a short one last.
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let cancel = Cancel::new();
  let job = Job::new(&cancel, &|_| {});

  for len in [0, 13, HASH_PIECE, 3 * HASH_PIECE + 7] {
    let bytes = bytes(len);
    let path = work.path().join(format!("{len}.bin"));
    fs::write(&path, &bytes)?;

    let done = AtomicU64::new(0);
    let (key, size) = hash(&store, &path, &job, &done)?;

    assert_eq!(
      (key, size),
      (Key::from(blake3::hash(&bytes)), len as u64),
      "{len} bytes"
    );
    assert_eq!(done.load(Ordering::Relaxed), len as u64, "{len} bytes");
  }

  Ok(())
}

#[test]
fn a_file_is_hashed_in_place_of_a_parse_only_when_the_store_holds_what_its_expected_bytes_give() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let root = work.path().join("source");
  fs::create_dir_all(&root)?;

  let path = root.join("S1.bin");
  fs::write(&path, b"the recording")?;

  let key = Key::from(blake3::hash(b"the recording"));
  let keyed = |sources: &[SourceRecord]| Ok(recipe(sources));
  let cancel = Cancel::new();
  let job = Job::new(&cancel, &|_| {});

  // Never seen and in no index: nothing says what its bytes are, so nothing is hashed here.
  let unseen = [seen(&store, &path, "S1.bin", 0, None)?];

  assert!(matches!(
    unseen[0],
    Seen::Lost {
      expected: None,
      bytes: 13
    }
  ));
  assert_eq!(rehash_unchanged(&store, &root, &unit(), &unseen, &keyed, &job)?, None);
  assert_eq!(store.cached_fingerprint(&path)?, None, "the file was not read");

  // An index of another size says nothing about this file either.
  let other_size = [SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: key,
    bytes: 14,
  }];

  let mismatched = [seen(&store, &path, "S1.bin", 0, Some(&other_size))?];

  assert!(matches!(mismatched[0], Seen::Lost { expected: None, .. }));

  // Fingerprinted, then put back as a restore leaves it: the same bytes and modification time, another inode.
  assert_eq!(store.fingerprint(&path)?, key);

  let modified = fs::metadata(&path)?.modified()?;
  let copy = root.join("S1.copy");
  fs::write(&copy, b"the recording")?;
  fs::File::options().write(true).open(&copy)?.set_modified(modified)?;
  fs::rename(&copy, &path)?;

  let touched = [seen(&store, &path, "S1.bin", 0, None)?];

  assert!(
    matches!(touched[0], Seen::Lost { expected: Some(expected), bytes: 13 } if expected == key),
    "the cache's own record says what the bytes most likely are, with no index"
  );

  // The store does not hold the artifact those bytes give: a hash would be a second read before the parse.
  assert_eq!(rehash_unchanged(&store, &root, &unit(), &touched, &keyed, &job)?, None);
  assert_eq!(store.cached_fingerprint(&path)?, None, "the file was not read");

  // Once it does, the file is hashed and its record comes back.
  let record = SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: key,
    bytes: 13,
  };

  store.get_or_create(&recipe(std::slice::from_ref(&record)), Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("out"), b"made")?)
  })?;

  assert_eq!(
    rehash_unchanged(&store, &root, &unit(), &touched, &keyed, &job)?,
    Some(vec![record])
  );

  assert_eq!(store.cached_fingerprint(&path)?, Some(key));

  Ok(())
}
