//! Verified reads: an artifact's files hashed against its manifest, the stamp that spares the next read the hashing,
//! and quarantine for a copy that fails.

use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{Store, unique_name, write_aside};
use crate::cancel::Cancel;
use crate::error::{StoreError, io, json};
use crate::hashing::hash_files;
use crate::key::Key;
use crate::manifest::{self, MANIFEST, Manifest, safe_path};
use crate::sources::Identity;

/// How a read was verified. Serialised in `snake_case`.
///
/// [`Store::verify`] has an example of both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verification {
  /// Every file was hashed and matched its manifest.
  Hashed,
  /// Every file's size, modification and change times and inode matched the stamp written the last time it was
  /// hashed, so it was not hashed again.
  Stamped,
}

impl Verification {
  /// The name this value serialises to: `hashed` or `stamped`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::Verification;
  ///
  /// assert_eq!(Verification::Hashed.name(), "hashed");
  /// assert_eq!(Verification::Stamped.name(), "stamped");
  /// ```
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Hashed => "hashed",
      Self::Stamped => "stamped",
    }
  }
}

/// What a stamp records about one file: size, modification time, and (on Unix) change time and inode.
///
/// The change time cannot be set by user code, so a same-size rewrite with the modification time restored still
/// shows.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct FileStamp {
  /// The file's path inside the artifact.
  path: String,
  /// Size in bytes.
  bytes: u64,
  /// Modification time, nanoseconds since the Unix epoch.
  mtime_ns: u128,
  /// Change time, nanoseconds since the Unix epoch (Unix; 0 elsewhere).
  ctime_ns: i128,
  /// Inode number (Unix; 0 elsewhere).
  inode: u64,
}

/// The record `stamps/<key>.json` holds: what an artifact looked like the last time every file was hashed.
#[derive(Debug, Serialize, Deserialize)]
struct Stamp {
  /// BLAKE3 of the manifest's bytes, so a rewritten manifest voids the stamp.
  manifest: Key,
  /// One stamp per file, in manifest order.
  files: Vec<FileStamp>,
}

// A manifest that fails for any of these reasons does not describe an artifact the store can serve: it is evidence of
// corruption, where a plain I/O error (too many open files, say) is not. Neither is a manifest in another format
// (`StoreError::ManifestFormat`): another build wrote it, and it is left where it is.
/// Whether `error`, from reading a manifest for its key, means the manifest itself is bad.
///
/// A bad manifest does not parse, names another key, lists a path no artifact may hold, lists its files out of order
/// or records the wrong output hash.
pub(super) fn unreadable(error: &StoreError) -> bool {
  matches!(
    error,
    StoreError::Json { .. } | StoreError::Corrupt { .. } | StoreError::InvalidPath(_) | StoreError::ReservedPath(_)
  )
}

impl Store {
  // The output hash is not looked at here: `Manifest::validate` already checked it against the file list, so once
  // every file matches its entry the output matches too.
  /// Hashes every file under `dir` and checks the listing and each file against `manifest`.
  ///
  /// `dir` is an artifact directory, or the staging of a fetched copy. `manifest` must already be validated for its
  /// key, which covers its output hash.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] naming an extra, missing or mismatched file, and [`StoreError::Io`] if a file cannot be
  /// listed or hashed.
  pub(super) fn check_files(manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let present = Self::check_listing(manifest, dir)?;
    let hashed = hash_files(dir, &present)?;

    for (got, want) in hashed.iter().zip(&manifest.files) {
      if got != want {
        return Err(StoreError::Corrupt {
          key: manifest.key,
          path: want.path.clone(),
        });
      }
    }

    Ok(())
  }

  /// Lists the files under `dir` and checks that they are the ones `manifest` names; returns the listing.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] naming an extra file (or `(missing file)`), and [`StoreError::Io`] if `dir` cannot be
  /// listed.
  pub(super) fn check_listing(manifest: &Manifest, dir: &Path) -> Result<Vec<String>, StoreError> {
    let present = manifest::list_files(dir)?;
    let expected: Vec<&str> = manifest.files.iter().map(|file| file.path.as_str()).collect();

    if present.iter().map(String::as_str).ne(expected.iter().copied()) {
      let path = present
        .into_iter()
        .find(|p| !expected.contains(&p.as_str()))
        .unwrap_or_else(|| "(missing file)".into());

      return Err(StoreError::Corrupt {
        key: manifest.key,
        path,
      });
    }

    Ok(present)
  }

  /// What a stamp records about each of the artifact's files right now.
  ///
  /// `manifest` names the files to look up under `dir`, the artifact's published directory.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if a file's metadata cannot be read.
  pub(super) fn file_stamps(dir: &Path, manifest: &Manifest) -> Result<Vec<FileStamp>, StoreError> {
    // One `stat` per file, in order: an artifact holds few files, so handing them to a pool would cost more.
    manifest
      .files
      .iter()
      .map(|file| file_stamp(&file.path, &dir.join(safe_path(&file.path)?)))
      .collect()
  }

  // Written aside and renamed into place, so a reader that looks while the stamp is replaced meets the old stamp or
  // the new one, never half of one (which it could not parse, and would answer by hashing every file again).
  /// Records that `key` verified with this manifest and these file stamps.
  ///
  /// `manifest` is the BLAKE3 of the manifest's bytes, and `files` the files' stamps in manifest order. The stamp
  /// is not synced: one lost to a crash only costs a re-hash.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the stamp cannot be serialised, and [`StoreError::Io`] if it cannot be written.
  pub(super) fn write_stamp(&self, key: &Key, manifest: Key, files: Vec<FileStamp>) -> Result<(), StoreError> {
    let path = self.stamp_path(key);
    let text = serde_json::to_vec(&Stamp { manifest, files }).map_err(json(&path))?;

    // Not named after the key: a sweep removes a key-named entry at once when no producer holds the key's lock, and a
    // reader holds none.
    let temp = self.root.join("tmp").join(format!("stamp-{}", unique_name(key)));

    write_aside(&temp, &path, &text, false)
  }

  // Only evidence of corruption quarantines: a file that does not match, an extra or missing file, or a manifest that
  // does not parse or does not describe `key`. An I/O error (too many open files, say) is returned as it is and the
  // artifact stays. Unless `force` is set, files whose stamp matches their last full verification are not re-hashed.
  /// Verifies a local artifact against its manifest; a failure quarantines it and returns [`StoreError::Corrupt`].
  ///
  /// The answer says how it was verified. A file whose size, times and inode match the stamp written the last time
  /// it was hashed is trusted ([`Verification::Stamped`]). Anything else is hashed ([`Verification::Hashed`]). Set
  /// `force` to hash every file whatever its stamp says; that also reads back the files a producer hashed as it
  /// wrote them.
  ///
  /// A manifest in a format this build does not read is left where it is, unless `force` is set: then it is
  /// quarantined like a corrupt one, so the key can be produced again and garbage collection can run.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] if a file, the file list or the manifest does not match (the artifact is then
  /// quarantined), [`StoreError::ManifestFormat`] if the manifest is in another format and `force` is not set, and
  /// [`StoreError::Io`] if the artifact is not held or a file cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store, StoreError, Verification};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.note", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("note.txt"), "kept")?))?;
  ///
  /// // Nothing changed since the files were hashed at publication: the stamp is enough.
  /// assert_eq!(store.verify(&artifact.key(), false)?, Verification::Stamped);
  /// assert_eq!(store.verify(&artifact.key(), true)?, Verification::Hashed);
  ///
  /// // A changed file is caught, and the artifact is moved out of the way.
  /// std::fs::write(artifact.path("note.txt")?, "lost")?;
  ///
  /// let caught = store.verify(&artifact.key(), false);
  /// assert!(matches!(caught, Err(StoreError::Corrupt { path, .. }) if path == "note.txt"));
  /// assert!(!store.contains(&artifact.key()), "quarantined: the next request produces it again");
  /// # Ok(())
  /// # }
  /// ```
  pub fn verify(&self, key: &Key, force: bool) -> Result<Verification, StoreError> {
    Ok(self.verify_inner(key, &self.object_dir(key), force)?.1)
  }

  // No lock is taken and a corrupt artifact is moved aside by one rename, so different keys never wait on each other.
  // Each artifact's files are hashed in parallel too; the pool shares its threads between the two levels.
  /// Verifies many artifacts, several at a time, and carries on past a failure: one corrupt artifact never hides the
  /// state of the rest.
  ///
  /// Each row is what [`Store::verify`] gives for that key. Rows come back in the order of `keys`, whatever the number
  /// of threads. Name each key once: two rows for one key are checked at the same time, so which of them reads
  /// `Hashed` or meets the artifact already quarantined is not fixed.
  ///
  /// `cancel` is checked before each artifact. Once it is set, the artifacts not yet started report
  /// [`StoreError::Cancelled`] and are left untouched.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, Producer, Recipe, Store, StoreError, Verification};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  ///
  /// for n in 0..3 {
  ///   let recipe = Recipe::new("demo.row", Producer::built_in("doc-example", "1")).params(&n)?;
  ///   let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
  ///     Ok(std::fs::write(dir.join("row.txt"), format!("row {n}"))?)
  ///   })?;
  ///
  ///   if n == 1 {
  ///     std::fs::write(artifact.path("row.txt")?, "tampered")?;
  ///   }
  /// }
  ///
  /// let keys = store.keys()?;
  /// let rows = store.verify_many(&keys, true, &Cancel::new());
  /// assert_eq!(rows.iter().map(|(key, _)| *key).collect::<Vec<_>>(), keys);
  /// assert_eq!(rows.iter().filter(|(_, row)| matches!(row, Ok(Verification::Hashed))).count(), 2);
  /// assert_eq!(rows.iter().filter(|(_, row)| matches!(row, Err(StoreError::Corrupt { .. }))).count(), 1);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn verify_many(
    &self,
    keys: &[Key],
    force: bool,
    cancel: &Cancel,
  ) -> Vec<(Key, Result<Verification, StoreError>)> {
    each_unless_cancelled(keys, cancel, |key| self.verify(key, force))
  }

  /// [`Store::verify`], also returning the manifest it read (once).
  ///
  /// `dir` is where `key` is published: [`Store::object_dir`] of `key`, which the caller already has.
  ///
  /// # Errors
  ///
  /// As [`Store::verify`].
  pub(super) fn verify_inner(
    &self,
    key: &Key,
    dir: &Path,
    force: bool,
  ) -> Result<(Manifest, Verification), StoreError> {
    let (manifest, manifest_hash) = self.read_or_quarantine(key, dir, force)?;

    // Taken before hashing, so a file that changes while it is hashed no longer matches the stamp written below.
    let current = Self::file_stamps(dir, &manifest).ok();

    if !force
      && let Some(current) = &current
      && let Ok(text) = fs::read(self.stamp_path(key))
      && let Ok(stamp) = serde_json::from_slice::<Stamp>(&text)
      && stamp.manifest == manifest_hash
      && stamp.files == *current
      // A stamped read still lists the directory, so an added file is noticed.
      && manifest::list_files(dir)?.iter().map(String::as_str).eq(manifest.files.iter().map(|f| f.path.as_str()))
    {
      return Ok((manifest, Verification::Stamped));
    }

    let checked = Self::check_files(&manifest, dir);
    self.finish_check(key, dir, &manifest, manifest_hash, current, checked)?;

    Ok((manifest, Verification::Hashed))
  }

  /// Ends a hashing check of `key` under `dir`: a corrupt result quarantines the artifact, any error is returned, and
  /// a pass writes the stamp from `current` (the files' stamps taken before hashing) or, without them, from now.
  ///
  /// # Errors
  ///
  /// The error of `checked`, a failed quarantine, and [`StoreError::Io`] or [`StoreError::Json`] if the stamp cannot
  /// be taken or written.
  pub(super) fn finish_check(
    &self,
    key: &Key,
    dir: &Path,
    manifest: &Manifest,
    manifest_hash: Key,
    current: Option<Vec<FileStamp>>,
    checked: Result<(), StoreError>,
  ) -> Result<(), StoreError> {
    match checked {
      Ok(()) => {}
      Err(error @ StoreError::Corrupt { .. }) => {
        self.quarantine(key, &manifest_hash)?;
        return Err(error);
      }
      Err(error) => return Err(error),
    }

    let files = match current {
      Some(files) => files,
      None => Self::file_stamps(dir, manifest)?,
    };

    self.write_stamp(key, manifest_hash, files)
  }

  /// The manifest of `key` under `dir` and the BLAKE3 of its bytes; a manifest that is evidence of corruption sends
  /// the artifact to quarantine.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] for an unreadable manifest (or, with `force`, one in another format), now quarantined;
  /// otherwise the error of [`Manifest::read_hashed_for`].
  pub(super) fn read_or_quarantine(&self, key: &Key, dir: &Path, force: bool) -> Result<(Manifest, Key), StoreError> {
    let (path, text) = Manifest::read_bytes(dir)?;

    match Manifest::parse_hashed_for(&path, &text, key) {
      Ok(read) => Ok(read),
      // A manifest in another format is left alone on a plain read, and moved aside only when asked to by `force`:
      // otherwise a single flipped digit would keep the key from ever being produced and every gc refused.
      Err(error) if unreadable(&error) || (force && matches!(error, StoreError::ManifestFormat { .. })) => {
        tracing::warn!(%key, %error, "unreadable manifest");
        self.quarantine(key, &blake3::hash(&text).into())?;

        Err(StoreError::Corrupt {
          key: *key,
          path: MANIFEST.to_owned(),
        })
      }
      Err(error) => Err(error),
    }
  }

  // Readers take no lock, so the copy there now may not be the one that failed: another reader may have quarantined
  // that one and a producer installed a good one while this reader was still hashing. Only the copy whose manifest
  // the failed check read is moved. The key's lock is not taken: a fetcher reaches this while it holds it.
  /// Moves `key`'s directory to `quarantine/` and drops its stamp, when its manifest is still the one whose bytes
  /// hash to `failed` (what the failed check read); already gone, or replaced since, counts as done.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the manifest cannot be read again, or the rename fails, for a reason other than the
  /// directory being gone.
  pub(super) fn quarantine(&self, key: &Key, failed: &Key) -> Result<(), StoreError> {
    // `None`: another reader quarantined it first, or a new copy took its place.
    if let Some(to) = self.move_to_quarantine(key, &unique_name(key), Some(failed))? {
      tracing::warn!(%key, quarantined = %to.display(), "artifact failed verification");
    }

    Ok(())
  }

  /// The one move into `quarantine/`: renames `key`'s directory to the entry `entry` there, drops the key's stamp and
  /// returns where the directory went; `None` when there was no directory to move, or `manifest` is given and the
  /// manifest there now does not hash to it.
  ///
  /// `entry` starts with the key, so a sweep of `quarantine/` takes the key's lock before it removes the entry.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the manifest cannot be read, or the rename fails, for a reason other than the directory
  /// being gone.
  pub(super) fn move_to_quarantine(
    &self,
    key: &Key,
    entry: &str,
    manifest: Option<&Key>,
  ) -> Result<Option<PathBuf>, StoreError> {
    let from = self.object_dir(key);
    let to = self.root.join("quarantine").join(entry);

    if let Some(failed) = manifest {
      let path = from.join(MANIFEST);

      let now = match fs::read(&path) {
        Ok(bytes) => Key::from(blake3::hash(&bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(StoreError::Io { path, source }),
      };

      if now != *failed {
        tracing::debug!(%key, "a new copy took the place of the one that failed; it stays");
        return Ok(None);
      }
    }

    match fs::rename(&from, &to) {
      Ok(()) => {}
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      Err(source) => return Err(StoreError::Io { path: from, source }),
    }

    let _ = fs::remove_file(self.stamp_path(key));

    Ok(Some(to))
  }
}

// The flag is read before every key, not once up front, so a cancel that arrives mid-run stops the keys after it.
/// Runs `work` on each key in parallel, rows in the order of `keys`; once `cancel` is set, the keys not yet started
/// get [`StoreError::Cancelled`] and `work` is not called for them.
fn each_unless_cancelled<T: Send>(
  keys: &[Key],
  cancel: &Cancel,
  work: impl Fn(&Key) -> Result<T, StoreError> + Sync,
) -> Vec<(Key, Result<T, StoreError>)> {
  keys
    .par_iter()
    .map(|key| (*key, cancel.check().and_then(|()| work(key))))
    .collect()
}

/// The stamp of the artifact file at `path` as it is now, recorded under its path inside the artifact, `relative`.
///
/// # Errors
///
/// [`StoreError::Io`] if its metadata cannot be read.
fn file_stamp(relative: &str, path: &Path) -> Result<FileStamp, StoreError> {
  let identity = Identity::of(&fs::metadata(path).map_err(io(path))?);

  Ok(FileStamp {
    path: relative.to_owned(),
    bytes: identity.bytes,
    mtime_ns: identity.mtime_ns,
    ctime_ns: identity.ctime_ns,
    inode: identity.inode,
  })
}

#[cfg(test)]
mod tests;
