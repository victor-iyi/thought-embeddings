//! The manifest written beside every artifact, last, as the mark that the artifact is complete.
//!
//! A [`Manifest`] records the recipe, every file's size and BLAKE3 ([`FileEntry`]), and an output hash over the file
//! list. The store writes it into staging after the producer finishes and verifies files against it on every read.
//! The path rules every artifact file obeys and the walks that list an artifact's files live here too.

mod paths;
mod walk;

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) use paths::{is_os_metadata, normalize, safe_path};
use serde::{Deserialize, Serialize};
pub(crate) use walk::{list_files, list_staging_files};

use crate::error::{StoreError, io, json};
use crate::key::{Key, Recipe};

/// Name of the manifest file inside an artifact directory; no artifact file may use it.
pub(crate) const MANIFEST: &str = "manifest.json";

/// The manifest format this build writes, recorded in [`Manifest::format`], and the only one it reads.
pub(crate) const FORMAT: u32 = 1;

/// Domain-separation context for an artifact's output hash; changing it changes every [`Manifest::output`].
const OUTPUT_CONTEXT: &str = "thought-embeddings 2026-11 artifact output v1";

/// Domain-separation context for a file group's content hash; changing it re-keys every recipe that takes one.
const GROUP_CONTEXT: &str = "thought-embeddings 2026-11 artifact group v1";

/// Whether a producer gives the same bytes every time it runs on the same inputs.
///
/// Either way a key is produced once on a machine and then served from the store. The two differ when a second
/// output for the same key turns up (from the remote tier, or from another store sharing the directory): with
/// [`Exact`](Self::Exact) a different output is an error, with [`Recipe`](Self::Recipe) the first one published is
/// kept. Serialised in the manifest as `"exact"` or `"recipe"`.
///
/// # Examples
///
/// ```
/// use the_store::{Determinism, Outcome, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let run = Recipe::new("demo.training_run", Producer::built_in("doc-example", "1"));
///
/// // A training run on a GPU: the same recipe may not give the same bytes twice, so it is declared `Recipe`.
/// let (first, _) = store.get_or_create(&run, Determinism::Recipe, |dir| {
///   Ok(std::fs::write(dir.join("weights.bin"), [0.25_f32.to_le_bytes(), 0.5_f32.to_le_bytes()].concat())?)
/// })?;
///
/// // Asked again, the published output is the artifact; the producer does not run.
/// let (again, outcome) = store.get_or_create(&run, Determinism::Recipe, |_| Err("not run again".into()))?;
///
/// assert_eq!(outcome, Outcome::Hit);
/// assert_eq!(again.manifest.output, first.manifest.output);
/// assert_eq!(again.manifest.determinism, Determinism::Recipe);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Determinism {
  /// Same recipe, same bytes (ingestion, views, statistics). A second, different output is an error.
  Exact,
  /// Same recipe, possibly different bytes (GPU training). The first published output wins and is recorded as the
  /// artifact's identity; later runs reuse it instead of overwriting it.
  Recipe,
}

/// One file inside an artifact: its path, size and BLAKE3.
///
/// A manifest lists one per file. The writers that hash while they write ([`NpyWriter`](crate::NpyWriter),
/// [`BlobWriter`](crate::BlobWriter), [`FileWriter`](crate::FileWriter), [`write_file`](crate::write_file)) return
/// one for the file they wrote. A producer hands those to
/// [`Store::get_or_create_prehashed`](crate::Store::get_or_create_prehashed), and the store does not read the files
/// back.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let entry = the_store::write_file(dir.path(), "notes/readme.txt", b"hello")?;
///
/// assert_eq!(entry.path, "notes/readme.txt");
/// assert_eq!(entry.bytes, 5);
/// assert_eq!(entry.blake3, the_store::Key::from(blake3::hash(b"hello")));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
  /// Path relative to the artifact directory, with `/` separators.
  pub path: String,
  /// Size in bytes.
  pub bytes: u64,
  /// BLAKE3 of the file's contents.
  pub blake3: Key,
}

/// Everything recorded about a published artifact.
///
/// Stored as pretty-printed JSON in `manifest.json` inside the artifact's directory. Its presence marks the artifact
/// complete; [`Manifest::validate`] checks one read from an untrusted place.
///
/// # Examples
///
/// ```
/// use the_store::{Determinism, Manifest, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.pair", Producer::built_in("doc-example", "1"));
///
/// let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
///   std::fs::create_dir(dir.join("index"))?;
///   std::fs::write(dir.join("index/rows.bin"), [1_u8, 2, 3])?;
///   std::fs::write(dir.join("big.bin"), [0_u8; 64])?;
///   Ok(())
/// })?;
///
/// // An artifact carries its manifest; the same one can be read from its directory.
/// let manifest = Manifest::read_for(&artifact.dir, &recipe.key())?;
/// assert_eq!(manifest, artifact.manifest);
///
/// assert_eq!(manifest.recipe, recipe, "how it was made");
/// assert_eq!(manifest.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["big.bin", "index/rows.bin"]);
/// assert_eq!(manifest.total_bytes(), 67);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
  /// Manifest format version: 1 for every manifest this build writes or reads.
  pub format: u32,
  /// The artifact's key (the recipe hash).
  pub key: Key,
  /// The recipe that produced it.
  pub recipe: Recipe,
  /// Whether the producer is deterministic.
  pub determinism: Determinism,
  /// Every file in the artifact, sorted by path.
  pub files: Vec<FileEntry>,
  /// Hash over the file list: the identity of the bytes, as opposed to the recipe.
  pub output: Key,
  /// Wall-clock time the producer took, in milliseconds.
  pub wall_ms: u64,
  /// Publication time, milliseconds since the Unix epoch.
  pub created_unix_ms: u64,
}

impl Manifest {
  /// Total size of the artifact's files in bytes, the manifest itself excluded.
  #[must_use]
  pub fn total_bytes(&self) -> u64 {
    self.files.iter().map(|file| file.bytes).sum()
  }

  /// A content key over the files whose path starts with `prefix`, valid as a [`Recipe::input`].
  ///
  /// The key covers the prefix and each matching file's path, size and BLAKE3, and nothing else. A recipe that reads
  /// only those files takes this key as its input instead of the artifact's key. Then producing the artifact again
  /// with those bytes unchanged re-keys nothing downstream (early cutoff).
  ///
  /// The match is a plain string prefix over paths as [`FileEntry::path`] writes them: `"index"` also matches
  /// `index2.bin`, so name a directory with its trailing `/`. A prefix that matches nothing still gives a key (of
  /// the prefix alone). Garbage collection does not follow a group hash back to the artifact, so pin that artifact.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  ///
  /// // Two artifacts with the same index file and different samples.
  /// let make = |seed: u8| move |dir: &std::path::Path| -> Result<(), the_store::BoxError> {
  ///   std::fs::create_dir(dir.join("index"))?;
  ///   std::fs::write(dir.join("index/rows.bin"), [1_u8])?;
  ///   std::fs::write(dir.join("samples.bin"), [seed])?;
  ///   Ok(())
  /// };
  ///
  /// let producer = Producer::built_in("doc-example", "1");
  /// let (a, _) = store.get_or_create(&Recipe::new("demo.a", producer.clone()), Determinism::Exact, make(1))?;
  /// let (b, _) = store.get_or_create(&Recipe::new("demo.b", producer.clone()), Determinism::Exact, make(2))?;
  ///
  /// assert_eq!(a.manifest.group_hash("index/"), b.manifest.group_hash("index/"));
  /// assert_ne!(a.manifest.group_hash(""), b.manifest.group_hash(""), "the empty prefix covers every file");
  ///
  /// // So a recipe that reads only the index is one computation, whichever of the two it reads from.
  /// let over = |artifact: &the_store::Artifact| {
  ///   Recipe::new("demo.count", producer.clone()).input(artifact.manifest.group_hash("index/")).key()
  /// };
  ///
  /// assert_eq!(over(&a), over(&b));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn group_hash(&self, prefix: &str) -> Key {
    let mut hasher = blake3::Hasher::new_derive_key(GROUP_CONTEXT);
    hasher.update(&(prefix.len() as u64).to_le_bytes());
    hasher.update(prefix.as_bytes());

    // `files` is sorted by path (`Manifest::validate` refuses any other order), so the matching files are hashed in
    // one canonical order.
    for file in self.files.iter().filter(|file| file.path.starts_with(prefix)) {
      absorb(&mut hasher, file);
    }

    hasher.finalize().into()
  }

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

  /// Checks that `relative` may name a file inside an artifact (relative, no `..`, not the manifest).
  ///
  /// The same rule every producer's files, every [`Artifact::path`](crate::Artifact::path) and every manifest read
  /// from a remote tier must pass. Paths are `/`-separated; backslashes are refused on every platform, so a path
  /// means the same everywhere.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] if `relative` is empty, absolute, climbs out with `..` or names the manifest, and
  /// [`StoreError::ReservedPath`] if it uses a name the OS file browser writes.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Manifest, StoreError};
  ///
  /// assert!(Manifest::check_path("samples/eeg.npy").is_ok());
  /// for bad in ["", "/abs", "../up", "a/../../b", "manifest.json", r"a\b"] {
  ///   assert!(matches!(Manifest::check_path(bad), Err(StoreError::InvalidPath(_))), "{bad:?}");
  /// }
  /// assert!(matches!(Manifest::check_path("x/.DS_Store"), Err(StoreError::ReservedPath(_))));
  /// ```
  pub fn check_path(relative: &str) -> Result<&Path, StoreError> {
    safe_path(relative)
  }

  // The format comes first: a later format may derive keys or list files another way, so nothing else can be
  // judged before it is known to be this build's.
  /// Checks that this manifest is whole and describes `key`.
  ///
  /// In order: it is in the format this build reads; it records `key` and its recipe hashes to `key`; every path
  /// may name an artifact file; the files are listed in path order, each once; and the output hash is the hash of
  /// that list. Everything that reads a manifest relies on these, [`Manifest::group_hash`] on the order above all.
  ///
  /// # Errors
  ///
  /// [`StoreError::ManifestFormat`] for another format; [`StoreError::Corrupt`] (naming the manifest) if the manifest
  /// or its recipe names another key, the file list is out of order or repeats a path, or the output hash does not
  /// match the list; and [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if a listed path may not name
  /// an artifact file.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.pair", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
  ///   std::fs::write(dir.join("a.txt"), "a")?;
  ///   Ok(std::fs::write(dir.join("b.txt"), "b")?)
  /// })?;
  ///
  /// let mut manifest = artifact.manifest.clone();
  /// manifest.validate(&recipe.key())?;
  ///
  /// // The same two files in another order are not the same manifest.
  /// manifest.files.reverse();
  /// assert!(matches!(manifest.validate(&recipe.key()), Err(StoreError::Corrupt { .. })));
  /// # Ok(())
  /// # }
  /// ```
  pub fn validate(&self, key: &Key) -> Result<(), StoreError> {
    if self.format != FORMAT {
      return Err(StoreError::ManifestFormat {
        key: *key,
        found: self.format,
      });
    }

    self.check_identity(key)?;

    // Strictly rising, so a path listed twice fails too.
    let sorted = self.files.is_sorted_by(|a, b| a.path < b.path);

    if !sorted || output_hash(&self.files) != self.output {
      return Err(corrupt(key));
    }

    Ok(())
  }

  /// Checks that this manifest records `key`, that its recipe hashes to `key`, and that every path may name an
  /// artifact file; the format, the order and the output hash are not looked at.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] if the manifest or its recipe names another key, and [`StoreError::InvalidPath`] or
  /// [`StoreError::ReservedPath`] if a listed path may not name an artifact file.
  fn check_identity(&self, key: &Key) -> Result<(), StoreError> {
    if self.key != *key || self.recipe.key() != *key {
      return Err(corrupt(key));
    }

    for file in &self.files {
      safe_path(&file.path)?;
    }

    Ok(())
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

/// The error for a manifest that does not describe `key`: [`StoreError::Corrupt`], naming the manifest.
fn corrupt(key: &Key) -> StoreError {
  StoreError::Corrupt {
    key: *key,
    path: MANIFEST.to_owned(),
  }
}

/// The one field read from a manifest that does not parse as this build's: which format it says it is in.
#[derive(Deserialize)]
struct FormatOnly {
  /// The format the manifest records.
  format: u32,
}

/// Adds one file's path (with its length), size and BLAKE3 to a hash over a file list.
fn absorb(hasher: &mut blake3::Hasher, file: &FileEntry) {
  hasher.update(&(file.path.len() as u64).to_le_bytes());
  hasher.update(file.path.as_bytes());
  hasher.update(&file.bytes.to_le_bytes());
  hasher.update(file.blake3.as_bytes());
}

/// The file count from which [`output_hash`] gathers the entries into blocks before hashing them.
const GATHER_FROM: usize = 16;

/// The bytes [`output_hash`] gathers before it hands them to the hasher: sixteen of BLAKE3's 1 KiB chunks.
const GATHER_BYTES: usize = 16 << 10;

// BLAKE3 hashes several of its 1 KiB chunks side by side, but only when one call hands it that many. A few dozen
// bytes per call, as a file entry is, are hashed one block after another. So a long file list is copied into
// blocks first. A short one is not: the block would cost an allocation that hashing a few entries never earns back.
// The bytes hashed are the same either way, in the same order.
/// The output hash of an artifact: BLAKE3 over each entry's path, size and file hash, in the order given.
///
/// Pass the entries sorted by path, as [`Manifest::files`] keeps them.
pub(crate) fn output_hash(files: &[FileEntry]) -> Key {
  let mut hasher = blake3::Hasher::new_derive_key(OUTPUT_CONTEXT);

  if files.len() < GATHER_FROM {
    for file in files {
      absorb(&mut hasher, file);
    }

    return hasher.finalize().into();
  }

  let mut block = Vec::with_capacity(GATHER_BYTES);

  for file in files {
    block.extend_from_slice(&(file.path.len() as u64).to_le_bytes());
    block.extend_from_slice(file.path.as_bytes());
    block.extend_from_slice(&file.bytes.to_le_bytes());
    block.extend_from_slice(file.blake3.as_bytes());

    if block.len() >= GATHER_BYTES {
      hasher.update(&block);
      block.clear();
    }
  }

  hasher.update(&block);

  hasher.finalize().into()
}

#[cfg(test)]
mod tests;
