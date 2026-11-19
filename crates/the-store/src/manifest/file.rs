//! Reading and writing `manifest.json`: the read that trusts the file, the read that checks it against a key, the
//! looser read a remote tier applies to its own copies, and the writes, synced or not.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::{FORMAT, MANIFEST, Manifest};
use crate::error::{StoreError, io, json};
use crate::key::Key;

impl Manifest {
  /// The path of `manifest.json` in `dir`, and its bytes.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be read.
  pub(crate) fn read_bytes(dir: &Path) -> Result<(PathBuf, Vec<u8>), StoreError> {
    let path = dir.join(MANIFEST);
    let text = fs::read(&path).map_err(io(&path))?;

    Ok((path, text))
  }

  /// Reads `manifest.json` from an artifact directory, without checking it against a key.
  ///
  /// Use [`Manifest::read_for`] for a manifest from anywhere the store does not control.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `manifest.json` cannot be read, and [`StoreError::Json`] if it does not parse.
  pub fn read(dir: &Path) -> Result<Self, StoreError> {
    let (path, text) = Self::read_bytes(dir)?;

    serde_json::from_slice(&text).map_err(json(&path))
  }

  // A manifest from a remote tier, or one moved on disk, is trusted only after this check.
  /// Reads `manifest.json` and checks that it describes `key` (see [`Manifest::validate`]).
  ///
  /// `key` is the directory's name, or the key that was asked for. The files themselves are not hashed;
  /// [`Store::verify`](crate::Store::verify) does that.
  ///
  /// # Errors
  ///
  /// As [`Manifest::read`] and [`Manifest::validate`]. A manifest that does not parse but records another format
  /// is [`StoreError::ManifestFormat`], not a JSON error.
  ///
  /// # Examples
  ///
  /// A manifest is only good for the key it was written for:
  ///
  /// ```
  /// use the_store::{Determinism, Key, Manifest, Producer, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.note", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("note.txt"), "kept")?))?;
  ///
  /// assert_eq!(Manifest::read_for(&artifact.dir, &recipe.key())?, artifact.manifest);
  ///
  /// let other = Key::from(blake3::hash(b"another artifact"));
  /// assert!(matches!(Manifest::read_for(&artifact.dir, &other), Err(StoreError::Corrupt { .. })));
  /// # Ok(())
  /// # }
  /// ```
  pub fn read_for(dir: &Path, key: &Key) -> Result<Self, StoreError> {
    Ok(Self::read_hashed_for(dir, key)?.0)
  }

  /// [`Manifest::read_for`], also returning the BLAKE3 of the bytes it parsed (what a stamp records).
  ///
  /// # Errors
  ///
  /// As [`Manifest::read_for`].
  pub(crate) fn read_hashed_for(dir: &Path, key: &Key) -> Result<(Self, Key), StoreError> {
    let (path, text) = Self::read_bytes(dir)?;

    Self::parse_hashed_for(&path, &text, key)
  }

  /// [`Manifest::read_hashed_for`] of `text`, the bytes read from the manifest at `path` (named in errors).
  ///
  /// # Errors
  ///
  /// As [`Manifest::read_for`], except that nothing is read.
  pub(crate) fn parse_hashed_for(path: &Path, text: &[u8], key: &Key) -> Result<(Self, Key), StoreError> {
    let manifest: Self = match serde_json::from_slice(text) {
      Ok(manifest) => manifest,
      // A later format may not have this build's fields at all: say which format it is, rather than "unparseable".
      Err(error) => {
        return Err(match serde_json::from_slice::<FormatOnly>(text) {
          Ok(FormatOnly { format }) if format != FORMAT => StoreError::ManifestFormat {
            key: *key,
            found: format,
          },
          _ => json(path)(error),
        });
      }
    };

    manifest.validate(key)?;

    Ok((manifest, blake3::hash(text).into()))
  }

  // A remote tier keeps the acceptance rule it was built with until the tier itself is reworked: a copy there is
  // judged by its key, its recipe and its paths alone. Every copy fetched from it is checked in full (with
  // `Manifest::validate`) before the local store takes it, so this looser rule never lets a bad copy in. It also keeps
  // `DirTier::publish` from taking a copy in a later format for a broken one and replacing it.
  /// Reads `manifest.json` and checks only that it records `key`, that its recipe hashes to `key` and that every
  /// path may name an artifact file: the check a remote tier applies to its own copies.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be read, [`StoreError::Json`] if it does not parse,
  /// [`StoreError::Corrupt`] if it names another key, and [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`]
  /// for a path that may not name an artifact file.
  pub(crate) fn read_tier_copy(dir: &Path, key: &Key) -> Result<Self, StoreError> {
    let (path, text) = Self::read_bytes(dir)?;
    let manifest: Self = serde_json::from_slice(&text).map_err(json(&path))?;

    manifest.check_identity(key)?;

    Ok(manifest)
  }

  // The store itself publishes through an unsynced write and one combined sync. This one is for tests that plant a
  // manifest of their own, which is why it is kept out of the documented API.
  /// Writes `manifest.json` into the existing directory `dir` and syncs it to disk, replacing any manifest already
  /// there.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if writing or syncing fails.
  #[doc(hidden)]
  pub fn write(&self, dir: &Path) -> Result<(), StoreError> {
    let (file, _) = self.write_file(dir)?;

    file.sync_all().map_err(|source| io(dir.join(MANIFEST))(source))
  }

  // Not synced here: the store syncs the manifest together with the files it names (see `sync_staging`), so a
  // publication pays for one device flush instead of two.
  /// Writes `manifest.json` into the existing directory `dir` without syncing it.
  ///
  /// Returns the BLAKE3 of the bytes written, which is what a stamp records.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if it cannot be written.
  pub(crate) fn write_hashed(&self, dir: &Path) -> Result<Key, StoreError> {
    Ok(self.write_file(dir)?.1)
  }

  /// Writes `manifest.json` into `dir`; returns the open file (not synced) and the BLAKE3 of the bytes written.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if it cannot be written.
  fn write_file(&self, dir: &Path) -> Result<(File, Key), StoreError> {
    let path = dir.join(MANIFEST);
    let text = serde_json::to_vec_pretty(self).map_err(json(&path))?;
    let mut file = File::create(&path).map_err(io(&path))?;
    file.write_all(&text).map_err(io(&path))?;

    Ok((file, blake3::hash(&text).into()))
  }
}

/// The one field read from a manifest that does not parse as this build's: which format it says it is in.
#[derive(Deserialize)]
struct FormatOnly {
  /// The format the manifest records.
  format: u32,
}
