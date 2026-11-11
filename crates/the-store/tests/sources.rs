//! Source fingerprints: hashed once per version of a file, under any name for it, and never trusted past a change.

use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};

use the_store::{Key, Store, StoreError};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The one cache file in the store's `sources/` directory.
fn cache_file(store: &Store) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
  let mut entries = fs::read_dir(store.root().join("sources"))?.collect::<Result<Vec<_>, _>>()?;
  assert_eq!(entries.len(), 1, "exactly one cache entry");

  Ok(entries.remove(0).path())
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
  // Long enough that a read of at least 1 MiB takes the parallel hashing path.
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
