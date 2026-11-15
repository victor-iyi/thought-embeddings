//! Unit tests of the fingerprint cache: what a reader hashes and when, what the cache says about a file, and which
//! records a collection may drop.

use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

use super::*;
use crate::cancel::Cancel;
use crate::testing::TestResult;

/// A temporary root, the store under it, a source file beside the store and the source's bytes.
type Fixture = (tempfile::TempDir, Store, PathBuf, Vec<u8>);

/// A store and a 100-byte source file beside it.
fn source() -> Result<Fixture, Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let path = root.path().join("source.bin");
  let bytes: Vec<u8> = (0..100_u8).collect();
  fs::write(&path, &bytes)?;

  Ok((root, store, path, bytes))
}

/// The names in the store's `sources/` directory, sorted.
fn records(store: &Store) -> Result<Vec<String>, std::io::Error> {
  let mut names = fs::read_dir(store.root().join(SOURCES))?
    .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
    .collect::<Result<Vec<_>, _>>()?;

  names.sort();

  Ok(names)
}

#[test]
fn a_front_to_back_read_hashes_every_byte_in_read_so_finish_reads_nothing_more() -> TestResult {
  let (_root, store, path, bytes) = source()?;
  let mut reader = store.open_source(&path)?;
  let mut seen = Vec::new();
  reader.read_to_end(&mut seen)?;

  assert_eq!(seen, bytes);
  // `finish` re-reads only `[hashed, len)`: nothing left here means the file came off the disk once.
  assert_eq!(reader.hashed, 100);
  assert_eq!(reader.finish()?, Key::from(blake3::hash(&bytes)));

  Ok(())
}

#[test]
fn a_seek_ahead_leaves_a_gap_and_a_seek_back_rehashes_nothing() -> TestResult {
  let (_root, store, path, bytes) = source()?;
  let mut reader = store.open_source(&path)?;
  let mut ten = [0_u8; 10];
  reader.read_exact(&mut ten)?;

  assert_eq!(reader.hashed, 10);

  // Bytes past a gap are read for the caller but not hashed: hashing stays in order.
  reader.seek(SeekFrom::Start(50))?;
  reader.read_exact(&mut ten)?;

  assert_eq!(&ten, &bytes[50..60]);
  assert_eq!(reader.hashed, 10);

  // Back into the gap: a read that starts at the hashed edge extends it; a read wholly behind it adds nothing.
  reader.seek(SeekFrom::Start(10))?;
  reader.read_exact(&mut [0_u8; 30])?;

  assert_eq!(reader.hashed, 40);

  reader.seek(SeekFrom::Start(0))?;
  reader.read_exact(&mut ten)?;

  assert_eq!(reader.hashed, 40);

  // A read that straddles the edge hashes only its fresh tail.
  reader.seek(SeekFrom::Start(35))?;
  reader.read_exact(&mut ten)?;

  assert_eq!(reader.hashed, 45);
  assert_eq!(reader.finish()?, Key::from(blake3::hash(&bytes)));

  Ok(())
}

#[test]
fn the_cache_tells_a_file_it_never_saw_from_one_that_changed_and_one_that_was_only_touched() -> TestResult {
  let (_root, store, path, bytes) = source()?;

  assert_eq!(store.source_state(&path)?, SourceState::Unseen { bytes: 100 });
  assert_eq!(store.cached_fingerprint(&path)?, None);

  let key = store.fingerprint(&path)?;
  let known = store.source_state(&path)?;

  assert_eq!(
    known,
    SourceState::Known {
      blake3: key,
      bytes: 100
    }
  );

  assert_eq!((known.bytes(), known.fingerprint()), (100, Some(key)));

  // The same bytes under a new inode, with the old modification time: what a restore or a re-download leaves.
  let modified = fs::metadata(&path)?.modified()?;
  let copy = path.with_extension("copy");
  fs::write(&copy, &bytes)?;
  fs::File::options().write(true).open(&copy)?.set_modified(modified)?;
  fs::rename(&copy, &path)?;

  let touched = store.source_state(&path)?;

  assert_eq!(
    touched,
    SourceState::Stale {
      recorded: key,
      bytes: 100,
      modified: false
    },
    "size and modification time still match the record"
  );

  assert_eq!(touched.fingerprint(), None, "a stale record never answers");
  assert_eq!(store.cached_fingerprint(&path)?, None);

  // Hashing it again gives the recorded key and makes the file known once more.
  assert_eq!(store.fingerprint(&path)?, key);
  assert!(matches!(store.source_state(&path)?, SourceState::Known { .. }));

  fs::write(&path, b"shorter")?;

  assert_eq!(
    store.source_state(&path)?,
    SourceState::Stale {
      recorded: key,
      bytes: 7,
      modified: true
    }
  );

  Ok(())
}

#[test]
fn a_record_is_written_even_after_the_cache_directory_was_removed() -> TestResult {
  let (_root, store, path, _) = source()?;
  fs::remove_dir(store.root().join(SOURCES))?;

  let key = store.fingerprint(&path)?;

  assert_eq!(store.cached_fingerprint(&path)?, Some(key));
  assert_eq!(records(&store)?.len(), 1, "one record and no half-written one");

  Ok(())
}

#[test]
fn a_collection_drops_the_records_of_sources_that_are_gone_and_keeps_the_rest() -> TestResult {
  let (root, store, kept, _) = source()?;
  let gone = root.path().join("gone.bin");
  fs::write(&gone, b"soon deleted")?;

  store.fingerprint(&kept)?;
  store.fingerprint(&gone)?;
  fs::remove_file(&gone)?;

  // A torn record, a half-written one from a writer that died, and a file the cache never wrote.
  let cache = store.root().join(SOURCES);
  fs::write(cache.join("torn.json"), b"{ torn")?;
  fs::write(cache.join("abandoned.partial"), b"{}")?;
  fs::write(cache.join("README"), b"not ours")?;

  let old = Duration::from_hours(24);
  let cancel = Cancel::new();

  assert_eq!(
    store.prune_sources(false, old, &cancel)?,
    2,
    "the gone source and the torn record"
  );

  assert_eq!(records(&store)?.len(), 5, "a dry run removes nothing");

  // A half-written record counts once it is old enough.
  assert_eq!(store.prune_sources(false, Duration::ZERO, &cancel)?, 3);

  assert_eq!(store.prune_sources(true, Duration::ZERO, &cancel)?, 3);

  assert_eq!(
    store.prune_sources(true, Duration::ZERO, &cancel)?,
    0,
    "nothing is left to drop"
  );

  let left = records(&store)?;

  assert_eq!(left.len(), 2);
  assert!(left.contains(&"README".to_owned()));

  assert!(
    store.cached_fingerprint(&kept)?.is_some(),
    "a source that exists keeps its record"
  );

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_source_on_a_volume_that_is_away_is_missing_not_gone() -> TestResult {
  let (root, store, path, _) = source()?;
  store.fingerprint(&path)?;

  // The record now names a device no folder here is on: what an unmounted drive looks like.
  let record_path = store.root().join(SOURCES).join(&records(&store)?[0]);
  let mut record: Fingerprint = serde_json::from_slice(&fs::read(&record_path)?)?;
  record.identity.dev = record.identity.dev.wrapping_add(1);
  fs::write(&record_path, serde_json::to_vec(&record)?)?;
  fs::remove_file(&path)?;

  let cancel = Cancel::new();

  assert_eq!(store.prune_sources(true, Duration::ZERO, &cancel)?, 0);
  assert!(record_path.is_file(), "the record waits for its drive to come back");

  // Back on its own device, the same missing file is gone for good.
  record.identity.dev = record.identity.dev.wrapping_sub(1);
  fs::write(&record_path, serde_json::to_vec(&record)?)?;

  assert_eq!(store.prune_sources(true, Duration::ZERO, &cancel)?, 1);
  assert!(!record_path.exists());

  drop(root);

  Ok(())
}

#[test]
fn a_cancelled_collection_of_records_drops_nothing() -> TestResult {
  let (_root, store, path, _) = source()?;
  store.fingerprint(&path)?;
  fs::remove_file(&path)?;

  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(
    store.prune_sources(true, Duration::ZERO, &cancel),
    Err(StoreError::Cancelled)
  ));

  assert_eq!(records(&store)?.len(), 1);

  Ok(())
}
