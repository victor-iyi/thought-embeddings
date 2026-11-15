//! Source fingerprints: hashed once per version of a file, under any name for it, and never trusted past a change.

mod common;

use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};

use common::{TestResult, entries};
use the_store::{DirTier, GcOptions, Key, Store, StoreError};

/// The one cache file in the store's `sources/` directory.
fn cache_file(store: &Store) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
  let mut records = fs::read_dir(store.root().join("sources"))?.collect::<Result<Vec<_>, _>>()?;

  assert_eq!(records.len(), 1, "exactly one cache entry");

  Ok(records.remove(0).path())
}

#[test]
fn a_remembered_fingerprint_is_served_without_reading_the_file() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("download.bin");

  let mut file = fs::File::create(&path)?;
  file.write_all(b"downloaded")?;
  file.flush()?;

  // A key that is not the file's hash: getting it back proves nothing read the file.
  let claimed = Key::from_bytes([3; 32]);
  store.remember_fingerprint(&path, &file.metadata()?, claimed)?;

  assert_eq!(store.cached_fingerprint(&path)?, Some(claimed));
  assert_eq!(store.fingerprint(&path)?, claimed);

  Ok(())
}

#[test]
fn remembering_a_file_that_changed_since_its_metadata_is_refused() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("download.bin");
  fs::write(&path, b"first")?;

  let before = fs::metadata(&path)?;
  fs::write(&path, b"first and more")?;

  let refused = store.remember_fingerprint(&path, &before, Key::from(blake3::hash(b"first")));

  assert!(matches!(refused, Err(StoreError::SourceChanged(_))));
  assert_eq!(store.cached_fingerprint(&path)?, None, "nothing was cached");

  Ok(())
}

#[test]
fn a_missing_source_is_an_io_error_everywhere() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let missing = root.path().join("absent.mat");

  assert!(matches!(store.fingerprint(&missing), Err(StoreError::Io { .. })));
  assert!(matches!(store.cached_fingerprint(&missing), Err(StoreError::Io { .. })));
  assert!(matches!(store.open_source(&missing), Err(StoreError::Io { .. })));

  Ok(())
}

#[test]
fn a_damaged_cache_entry_is_a_miss_that_the_next_fingerprint_repairs() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("source.bin");
  fs::write(&path, b"content")?;

  let key = store.fingerprint(&path)?;
  fs::write(cache_file(&store)?, b"{ torn")?;

  assert_eq!(store.cached_fingerprint(&path)?, None);
  assert_eq!(store.fingerprint(&path)?, key);
  assert_eq!(store.cached_fingerprint(&path)?, Some(key));

  Ok(())
}

#[cfg(unix)]
#[test]
fn every_name_for_a_file_shares_one_cache_entry() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let real = root.path().join("real.bin");
  fs::write(&real, b"shared")?;

  let link = root.path().join("link.bin");
  std::os::unix::fs::symlink(&real, &link)?;

  let key = store.fingerprint(&link)?;

  assert_eq!(store.cached_fingerprint(&real)?, Some(key));
  assert_eq!(store.open_source(&link)?.path(), fs::canonicalize(&real)?);

  // One record for both names: the helper fails on any other count.
  cache_file(&store)?;

  Ok(())
}

#[test]
fn a_file_replaced_by_one_of_the_same_size_and_time_is_hashed_again() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("source.bin");
  fs::write(&path, b"version one")?;

  let modified = fs::metadata(&path)?.modified()?;
  store.fingerprint(&path)?;

  // A new file renamed over the old one: same size and mtime, but a new inode (and change time).
  let replacement = root.path().join("replacement.bin");
  fs::write(&replacement, b"version two")?;

  fs::File::options()
    .write(true)
    .open(&replacement)?
    .set_modified(modified)?;

  fs::rename(&replacement, &path)?;

  assert_eq!(store.cached_fingerprint(&path)?, None);
  assert_eq!(store.fingerprint(&path)?, Key::from(blake3::hash(b"version two")));

  Ok(())
}

#[test]
fn a_reader_reports_its_size_and_fingerprints_an_empty_file() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let empty = root.path().join("empty.bin");
  fs::write(&empty, b"")?;

  let reader = store.open_source(&empty)?;

  assert!(reader.is_empty());
  assert_eq!(reader.len(), 0);
  assert_eq!(reader.finish()?, Key::from(blake3::hash(b"")));

  let full = root.path().join("full.bin");
  fs::write(&full, b"0123456789")?;

  let mut reader = store.open_source(&full)?;

  assert_eq!((reader.len(), reader.is_empty()), (10, false));

  let mut all = Vec::new();
  reader.read_to_end(&mut all)?;

  assert_eq!(all, b"0123456789");
  assert_eq!(reader.finish()?, Key::from(blake3::hash(b"0123456789")));

  Ok(())
}

#[test]
fn rereading_and_overlapping_reads_hash_every_byte_exactly_once() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("source.bin");

  // Long enough that the large read below is hashed on every core.
  let bytes: Vec<u8> = (0..2_500_000_u32).map(|i| (i.wrapping_mul(31) % 253) as u8).collect();
  fs::write(&path, &bytes)?;

  let mut reader = store.open_source(&path)?;
  let mut buffer = vec![0_u8; 1_200_000];
  reader.read_exact(&mut buffer[..1000])?;

  // Back to 500 and across the hashed frontier: only bytes 1000.. are new.
  reader.seek(SeekFrom::Start(500))?;
  reader.read_exact(&mut buffer)?;

  // A relative seek ahead, then a read past the frontier's gap: that read is not hashed, `finish` fills the gap.
  reader.seek(SeekFrom::Current(100_000))?;
  reader.read_exact(&mut buffer[..10])?;

  assert_eq!(&buffer[..10], &bytes[1_300_500..1_300_510]);
  assert_eq!(reader.finish()?, Key::from(blake3::hash(&bytes)));

  Ok(())
}

#[test]
fn a_file_that_grows_while_it_is_read_is_refused() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let path = root.path().join("growing.bin");
  fs::write(&path, b"start")?;

  let mut reader = store.open_source(&path)?;
  let mut start = [0_u8; 5];
  reader.read_exact(&mut start)?;

  fs::OpenOptions::new()
    .append(true)
    .open(&path)?
    .write_all(b" and more")?;

  assert!(matches!(reader.finish(), Err(StoreError::SourceChanged(_))));
  assert_eq!(store.cached_fingerprint(&path)?, None);

  Ok(())
}

#[test]
fn a_fingerprint_is_cached_until_the_file_changes() -> TestResult {
  let root = tempfile::tempdir()?;
  let sources = tempfile::tempdir()?;
  let remote = tempfile::tempdir()?;
  let store = Store::open(root.path())?.with_remote(DirTier::open(remote.path())?);
  let file = sources.path().join("subject.mat");
  fs::write(&file, b"first version")?;

  let first = store.fingerprint(&file)?;

  assert_eq!(first, Key::from(blake3::hash(b"first version")));

  // Plant a different hash in the cache: getting it back proves the second call did not read the file.
  let cache = cache_file(&store)?;
  let planted = fs::read_to_string(&cache)?.replace(&first.to_hex(), &Key::from_bytes([5; 32]).to_hex());
  fs::write(&cache, planted)?;

  assert_eq!(store.fingerprint(&file)?, Key::from_bytes([5; 32]));

  fs::write(&file, b"second version")?;

  assert_eq!(store.fingerprint(&file)?, Key::from(blake3::hash(b"second version")));

  // A same-size rewrite with the modification time put back still shows, through the change time.
  let modified = fs::metadata(&file)?.modified()?;
  fs::write(&file, b"second versioN")?;
  fs::File::options().write(true).open(&file)?.set_modified(modified)?;

  assert_eq!(fs::metadata(&file)?.modified()?, modified);
  assert_eq!(store.fingerprint(&file)?, Key::from(blake3::hash(b"second versioN")));

  // Local only: not an artifact, never pushed, and kept by a collection while the source exists.
  assert_eq!(store.status()?.artifacts, 0);
  assert_eq!(store.push()?, 0);

  store.gc(GcOptions {
    apply: true,
    ..GcOptions::default()
  })?;

  assert_eq!(entries(&store, "sources")?, 1);

  Ok(())
}

#[test]
fn garbage_collection_reports_then_drops_the_record_of_a_source_that_is_gone() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let (kept, gone) = (root.path().join("kept.bin"), root.path().join("gone.bin"));
  fs::write(&kept, b"still here")?;
  fs::write(&gone, b"soon deleted")?;

  store.fingerprint(&kept)?;
  store.fingerprint(&gone)?;
  fs::remove_file(&gone)?;

  let report = store.gc(GcOptions::default())?;

  assert_eq!(report.gone_sources, 1);
  assert_eq!(entries(&store, "sources")?, 2, "a report removes nothing");

  let apply = GcOptions {
    apply: true,
    ..GcOptions::default()
  };

  assert_eq!(store.gc(apply)?.gone_sources, 1);
  assert_eq!(entries(&store, "sources")?, 1);
  assert_eq!(store.gc(apply)?.gone_sources, 0, "nothing is left to drop");

  assert!(
    store.cached_fingerprint(&kept)?.is_some(),
    "a source that exists keeps its record"
  );

  Ok(())
}

#[test]
fn a_source_read_once_is_fingerprinted_in_the_same_pass_whatever_the_reader_skips() -> TestResult {
  let root = tempfile::tempdir()?;
  let sources = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let file = sources.path().join("source.bin");

  let bytes: Vec<u8> = (0..3_000_000_u32).map(|i| (i % 251) as u8).collect();
  fs::write(&file, &bytes)?;

  assert_eq!(store.cached_fingerprint(&file)?, None, "never hashed");

  // Read a header, skip ahead, come back and read on: every byte is hashed once, in order, and the gap is filled.
  let mut reader = store.open_source(&file)?;

  assert_eq!(reader.len(), 3_000_000);

  let mut header = [0_u8; 128];
  reader.read_exact(&mut header)?;
  reader.seek(SeekFrom::Start(2_000_000))?;

  let mut tail = [0_u8; 4096];
  reader.read_exact(&mut tail)?;
  reader.seek(SeekFrom::Start(0))?;

  let mut front = vec![0_u8; 1_500_000];
  reader.read_exact(&mut front)?;

  let key = reader.finish()?;
  let expected = Key::from(blake3::hash(&bytes));

  assert_eq!(key, expected);
  assert_eq!(store.cached_fingerprint(&file)?, Some(expected), "the pass cached it");
  assert_eq!(store.fingerprint(&file)?, expected);

  // A file that changes while open is refused, never cached under a stale hash.
  let reader = store.open_source(&file)?;
  fs::write(&file, b"rewritten")?;

  assert!(matches!(reader.finish(), Err(StoreError::SourceChanged(_))));

  Ok(())
}
