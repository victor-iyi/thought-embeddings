//! What the store hands back: an [`Artifact`], and the [`Outcome`] that says how it was obtained.

use std::path::PathBuf;

use serde::Serialize;

use crate::error::StoreError;
use crate::key::Key;
use crate::manifest::{Manifest, safe_path};
use crate::mmap::Mapped;
use crate::npy::Npy;

/// How an artifact was obtained. Serialised in `snake_case` (`"hit"`, `"fetched"`, ...).
///
/// A build that logs the outcome of each artifact shows what a rerun really did: `Created` for work done now,
/// `Hit` for work done before.
///
/// # Examples
///
/// ```
/// use the_store::{BoxError, Determinism, Outcome, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.once", Producer::built_in("doc-example", "1"));
/// let produce = |dir: &std::path::Path| -> Result<(), BoxError> { Ok(std::fs::write(dir.join("x.txt"), "x")?) };
///
/// let (_, first) = store.get_or_create(&recipe, Determinism::Exact, produce)?;
/// let (_, second) = store.get_or_create(&recipe, Determinism::Exact, produce)?;
///
/// assert_eq!((first, second), (Outcome::Created, Outcome::Hit));
/// assert_eq!(serde_json::to_string(&second)?, r#""hit""#);
/// assert_eq!(second.name(), "hit");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, crate::Closed)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
  /// It was already in the local store.
  Hit,
  /// It was copied from the remote tier and verified.
  Fetched,
  /// It was produced now.
  Created,
  /// It was produced now, but another producer published first; the other copy is kept.
  Raced,
}

/// A published, verified artifact: its manifest and where its files are.
///
/// The files never change while the store holds them, so paths and maps taken from an artifact stay valid; a later
/// quarantine or garbage collection renames or unlinks, which leaves open files and maps intact.
///
/// # Examples
///
/// ```
/// use the_store::{Determinism, NpyWriter, Producer, Recipe, Store, write_file};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.recording", Producer::built_in("doc-example", "1"));
///
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   Ok(vec![
///     NpyWriter::write_rows(dir, "samples/eeg.npy", &[[0.5_f32, 1.5], [2.5, 3.5]])?,
///     write_file(dir, "card.json", br#"{"channels": 2}"#)?,
///   ])
/// })?;
///
/// assert_eq!(artifact.key(), recipe.key());
///
/// // The manifest lists what the artifact holds; `path` and `npy` reach the files.
/// let listed: Vec<&str> = artifact.manifest.files.iter().map(|file| file.path.as_str()).collect();
/// assert_eq!(listed, ["card.json", "samples/eeg.npy"]);
///
/// assert_eq!(std::fs::read(artifact.path("card.json")?)?, br#"{"channels": 2}"#);
/// assert_eq!(artifact.npy("samples/eeg.npy")?.rows::<f32, 2>()?, [[0.5, 1.5], [2.5, 3.5]]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Artifact {
  /// Its manifest.
  pub manifest: Manifest,
  /// Its directory in the local store.
  pub dir: PathBuf,
}

impl Artifact {
  /// The artifact's key: its recipe's [`Recipe::key`](crate::Recipe::key).
  #[must_use]
  pub fn key(&self) -> Key {
    self.manifest.key
  }

  /// Absolute path of one of the artifact's files. Fails for a path that is absolute or leaves the artifact.
  ///
  /// `relative` is the file's path inside the artifact, as [`FileEntry::path`](crate::FileEntry::path) lists it. It
  /// is not checked against the manifest: a name the artifact does not hold gives a path that does not exist.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file.
  pub fn path(&self, relative: &str) -> Result<PathBuf, StoreError> {
    Ok(self.dir.join(safe_path(relative)?))
  }

  /// Maps one of the artifact's NPY files; the store never rewrites a published file, so the map stays valid.
  ///
  /// # Errors
  ///
  /// As [`Artifact::path`] and [`Npy::open`].
  pub fn npy(&self, relative: &str) -> Result<Npy, StoreError> {
    Npy::open(self.path(relative)?)
  }

  // A store file is written once in staging, renamed into place and never opened for writing again, which is what
  // makes a map of it sound; that is why only an artifact's own files can be mapped through this.
  /// A read-only map of one of the artifact's files, for zero-copy reads of large files (weights, say).
  ///
  /// `relative` is checked as [`Artifact::path`] checks it. The map stays valid after the artifact is quarantined or
  /// collected, since both rename or unlink and never rewrite.
  ///
  /// # Errors
  ///
  /// As [`Artifact::path`], and [`StoreError::Io`] if the file cannot be opened or mapped.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.blob", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("b.bin"), b"bytes")?))?;
  ///
  /// assert_eq!(&*artifact.map("b.bin")?, b"bytes");
  /// assert!(matches!(artifact.map("../b.bin"), Err(StoreError::InvalidPath(_))));
  /// # Ok(())
  /// # }
  /// ```
  pub fn map(&self, relative: &str) -> Result<Mapped, StoreError> {
    Mapped::open(&self.path(relative)?)
  }
}
