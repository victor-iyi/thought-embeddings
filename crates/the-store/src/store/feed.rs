//! A forced verification that hands every byte it hashes to the caller too, so a second checksum (a registry's
//! SHA-256, say) costs no second read of the files.

use super::{Artifact, Store};
use crate::cancel::Cancel;
use crate::error::StoreError;
use crate::hashing::hash_into;
use crate::key::Key;
use crate::manifest::{FileEntry, safe_path};
use crate::mmap::Mapped;

// Large enough that BLAKE3 hashes each piece on every core and the caller's hasher keeps a core busy beside it, small
// enough that a cancel is seen within a few milliseconds.
/// Bytes handed to BLAKE3 and to the caller at a time.
const PIECE: usize = 4 << 20;

impl Store {
  // The same checks as a forced `verify`, in the same order (manifest, listing, each file), with the same
  // consequences: corruption quarantines, a plain I/O error does not, and a pass writes the stamp. Files are read one
  // after another, since the caller's hasher sees them in manifest order; each piece is hashed by BLAKE3 and by the
  // caller side by side.
  /// [`Store::verify`] with `force`: every file of the local artifact `key` is hashed against its manifest, and each
  /// piece hashed is also handed to `feed`, with the file's manifest entry, in manifest order.
  ///
  /// Each file is read once (memory-mapped), so a caller that checks a second digest of the same files reads nothing
  /// itself. An empty file is handed over in no piece. The artifact, verified, is returned. `cancel` is checked
  /// before each piece; a cancelled check leaves the artifact as it was.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] if the manifest, the file list or a file does not match (the artifact is then
  /// quarantined, as [`Store::verify`] does), [`StoreError::Io`] if the artifact is not held here or a file cannot be
  /// read, [`StoreError::Json`] if the stamp cannot be written, and [`StoreError::Cancelled`] if `cancel` fires.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.file", Producer::built_in("doc-example", "1"));
  /// let (made, _) =
  ///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("w.bin"), "weights")?))?;
  ///
  /// // A second digest of the same bytes, here simply a copy of them.
  /// let mut seen = Vec::new();
  /// let artifact = store.verify_feeding(&made.key(), &Cancel::new(), |entry, piece| {
  ///   assert_eq!(entry.path, "w.bin");
  ///   seen.extend_from_slice(piece);
  /// })?;
  ///
  /// assert_eq!(seen, b"weights");
  /// assert_eq!(artifact.manifest.files[0].bytes, 7);
  /// # Ok(())
  /// # }
  /// ```
  pub fn verify_feeding<F>(&self, key: &Key, cancel: &Cancel, mut feed: F) -> Result<Artifact, StoreError>
  where
    F: FnMut(&FileEntry, &[u8]) + Send,
  {
    let dir = self.object_dir(key);
    let (manifest, manifest_hash) = self.read_or_quarantine(key, &dir, true)?;
    // Taken before hashing, so a file that changes while it is hashed no longer matches the stamp written below.
    let current = Self::file_stamps(&dir, &manifest).ok();

    let checked = Self::check_listing(&manifest, &dir).and_then(|_| {
      manifest
        .files
        .iter()
        .try_for_each(|entry| feed_file(&dir, entry, key, cancel, &mut feed))
    });

    self.finish_check(key, &dir, &manifest, manifest_hash, current, checked)?;

    Ok(Artifact { manifest, dir })
  }
}

/// Hashes the file `entry` names under `dir`, handing each piece to `feed` as well, and checks it against `entry`.
///
/// # Errors
///
/// [`StoreError::Corrupt`] naming the file if its size or BLAKE3 differs, [`StoreError::Io`] if it cannot be mapped,
/// and [`StoreError::Cancelled`] if `cancel` fires.
fn feed_file<F>(
  dir: &std::path::Path,
  entry: &FileEntry,
  key: &Key,
  cancel: &Cancel,
  feed: &mut F,
) -> Result<(), StoreError>
where
  F: FnMut(&FileEntry, &[u8]) + Send,
{
  let path = dir.join(safe_path(&entry.path)?);
  tracing::trace!(target: crate::READS, path = %path.display(), "hashing a stored file for a second digest");

  let mapped = Mapped::open(&path)?;
  let mut hasher = blake3::Hasher::new();

  for piece in mapped.bytes().chunks(PIECE) {
    cancel.check()?;
    rayon::join(|| hash_into(&mut hasher, piece), || feed(entry, piece));
  }

  if hasher.count() != entry.bytes || Key::from(hasher.finalize()) != entry.blake3 {
    return Err(StoreError::Corrupt {
      key: *key,
      path: entry.path.clone(),
    });
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use std::fs;

  use super::*;
  use crate::testing::{TestResult, bytes};
  use crate::{Determinism, Producer, Recipe, Verification};

  /// A store holding one artifact of two files, the second longer than a piece; the store, its root and the key.
  fn two_files() -> Result<(tempfile::TempDir, Store, Key), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("test.feed", Producer::built_in("test", "1"));

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      fs::write(dir.join("a.txt"), "small")?;
      Ok(fs::write(dir.join("b.bin"), bytes(PIECE + 4097))?)
    })?;

    Ok((root, store, artifact.key()))
  }

  #[test]
  fn every_byte_hashed_reaches_the_caller_in_order_and_the_stamp_is_written() -> TestResult {
    let (_root, store, key) = two_files()?;
    let mut seen: Vec<(String, Vec<u8>)> = Vec::new();

    let artifact = store.verify_feeding(&key, &Cancel::new(), |entry, piece| match seen.last_mut() {
      Some((path, held)) if *path == entry.path => held.extend_from_slice(piece),
      _ => seen.push((entry.path.clone(), piece.to_vec())),
    })?;

    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], ("a.txt".to_owned(), b"small".to_vec()));
    assert_eq!(seen[1], ("b.bin".to_owned(), bytes(PIECE + 4097)));
    assert_eq!(artifact.key(), key);
    assert_eq!(
      store.verify(&key, false)?,
      Verification::Stamped,
      "a pass stamps, as a forced verify does"
    );

    Ok(())
  }

  #[test]
  fn a_changed_file_is_caught_and_quarantined_as_a_forced_verify_does() -> TestResult {
    let (_root, store, key) = two_files()?;
    let dir = store.object_dir(&key);
    let mut changed = fs::read(dir.join("b.bin"))?;
    changed[PIECE] ^= 1;

    // Same size, written in place: only hashing shows the change.
    fs::write(dir.join("b.bin"), &changed)?;

    let fed = store.verify_feeding(&key, &Cancel::new(), |_, _| {});

    assert!(
      matches!(&fed, Err(StoreError::Corrupt { path, .. }) if path == "b.bin"),
      "{fed:?}"
    );
    assert!(!store.contains(&key), "quarantined");

    Ok(())
  }

  #[test]
  fn a_cancel_stops_before_a_piece_and_leaves_the_artifact_in_place() -> TestResult {
    let (_root, store, key) = two_files()?;
    let cancel = Cancel::new();
    cancel.cancel();

    let fed = store.verify_feeding(&key, &cancel, |_, _| {});

    assert!(matches!(fed, Err(StoreError::Cancelled)), "{fed:?}");
    assert!(store.contains(&key), "a cancelled check quarantines nothing");

    Ok(())
  }
}
