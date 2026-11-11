//! The manifest written beside every artifact, last, as the mark that the artifact is complete.
//!
//! A [`Manifest`] records the recipe, every file's size and BLAKE3 ([`FileEntry`]), and an output hash over the file
//! list. The store writes it into staging after the producer finishes and verifies files against it on every read.
//! This module also holds the path rules every artifact file obeys and the hashing and syncing helpers the store
//! publishes with.
//!
//! ```
//! use the_store::{Determinism, Manifest, Producer, Recipe, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let recipe = Recipe::new("demo.pair", Producer::built_in("doc-example", "1"));
//! let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
//!   std::fs::create_dir(dir.join("index"))?;
//!   std::fs::write(dir.join("index/rows.bin"), [1_u8, 2, 3])?;
//!   std::fs::write(dir.join("big.bin"), [0_u8; 64])?;
//!   Ok(())
//! })?;
//! let manifest = Manifest::read_for(&artifact.dir, &recipe.key())?;
//! assert_eq!(manifest.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["big.bin", "index/rows.bin"]);
//! assert_eq!(manifest.total_bytes(), 67);
//! # Ok(())
//! # }
//! ```

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io, json};
use crate::key::{Key, Recipe};

/// Name of the manifest file inside an artifact directory; no artifact file may use it.
pub const MANIFEST: &str = "manifest.json";

/// The manifest format this build writes, recorded in [`Manifest::format`].
pub const FORMAT: u32 = 1;

/// Domain-separation context for an artifact's output hash; changing it changes every [`Manifest::output`].
const OUTPUT_CONTEXT: &str = "thought-embeddings 2026-11 artifact output v1";

/// Domain-separation context for a file group's content hash; changing it re-keys every recipe that takes one.
const GROUP_CONTEXT: &str = "thought-embeddings 2026-11 artifact group v1";

/// Whether a producer gives the same bytes every time it runs on the same inputs.
///
/// Serialised in the manifest as `"exact"` or `"recipe"`.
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
/// [`NpyWriter::finish`](crate::NpyWriter::finish) and [`BlobWriter::finish`](crate::BlobWriter::finish) return one
/// for the file they wrote, for [`Store::get_or_create_prehashed`](crate::Store::get_or_create_prehashed).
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
  /// Manifest format version.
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

  // Early cutoff: a recipe that reads only one group of an artifact's files takes this key as its input instead of the
  // artifact's key, so re-producing the artifact with that group's bytes unchanged re-keys nothing downstream. Garbage
  // collection does not follow a group hash back to the artifact holding the files: pin that artifact too.
  /// A content key over the files whose path starts with `prefix` (end it with `/` to name a directory), valid as a
  /// [`Recipe::input`]. It covers the prefix, each file's path, size and BLAKE3, and nothing else.
  ///
  /// The match is a plain string prefix: `"index"` also matches `index2.bin`, which is why a directory is named with
  /// its trailing `/`. A prefix that matches nothing still gives a key (of the prefix alone).
  ///
  /// # Arguments
  ///
  /// * `prefix` - the start of the paths in the group, `/`-separated as [`FileEntry::path`] writes them.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let make = |seed: u8| move |dir: &std::path::Path| -> Result<(), the_store::BoxError> {
  ///   std::fs::create_dir(dir.join("index"))?;
  ///   std::fs::write(dir.join("index/rows.bin"), [1_u8])?;
  ///   std::fs::write(dir.join("samples.bin"), [seed])?;
  ///   Ok(())
  /// };
  /// let producer = Producer::built_in("doc-example", "1");
  /// let (a, _) = store.get_or_create(&Recipe::new("demo.a", producer.clone()), Determinism::Exact, make(1))?;
  /// let (b, _) = store.get_or_create(&Recipe::new("demo.b", producer), Determinism::Exact, make(2))?;
  /// assert_eq!(a.manifest.group_hash("index/"), b.manifest.group_hash("index/"));
  /// assert_ne!(a.manifest.group_hash(""), b.manifest.group_hash(""));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn group_hash(&self, prefix: &str) -> Key {
    let mut hasher = blake3::Hasher::new_derive_key(GROUP_CONTEXT);
    hasher.update(&(prefix.len() as u64).to_le_bytes());
    hasher.update(prefix.as_bytes());

    // `files` is sorted by path, so the matching files are hashed in one canonical order.
    for file in self.files.iter().filter(|file| file.path.starts_with(prefix)) {
      hasher.update(&(file.path.len() as u64).to_le_bytes());
      hasher.update(file.path.as_bytes());
      hasher.update(&file.bytes.to_le_bytes());
      hasher.update(file.blake3.as_bytes());
    }

    hasher.finalize().into()
  }

  /// Reads `manifest.json` from an artifact directory, without checking it against a key.
  ///
  /// Use [`Manifest::read_for`] for a manifest from anywhere the store does not control.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory holding `manifest.json`.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `manifest.json` cannot be read, and [`StoreError::Json`] if it does not parse.
  pub fn read(dir: &Path) -> Result<Self, StoreError> {
    let path = dir.join(MANIFEST);
    let text = fs::read(&path).map_err(io(&path))?;

    serde_json::from_slice(&text).map_err(json(&path))
  }

  // A manifest from a remote tier, or one moved on disk, is trusted only after this check.
  /// Reads `manifest.json` and checks that it describes `key` (see [`Manifest::validate`]).
  ///
  /// The files themselves are not hashed; [`Store::verify`](crate::Store::verify) does that.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory holding `manifest.json`.
  /// * `key` - the key the manifest must describe: the directory's name, or the key that was asked for.
  ///
  /// # Errors
  ///
  /// As [`Manifest::read`], plus [`StoreError::Corrupt`] if the manifest does not describe `key` and
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if it lists a path outside the artifact.
  pub fn read_for(dir: &Path, key: &Key) -> Result<Self, StoreError> {
    Ok(Self::read_hashed_for(dir, key)?.0)
  }

  /// [`Manifest::read_for`], also returning the BLAKE3 of the bytes it parsed (what a stamp records).
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory holding `manifest.json`.
  /// * `key` - the key the manifest must describe.
  ///
  /// # Errors
  ///
  /// As [`Manifest::read_for`].
  pub(crate) fn read_hashed_for(dir: &Path, key: &Key) -> Result<(Self, Key), StoreError> {
    let path = dir.join(MANIFEST);
    let text = fs::read(&path).map_err(io(&path))?;
    let manifest: Self = serde_json::from_slice(&text).map_err(json(&path))?;
    manifest.validate(key)?;

    Ok((manifest, blake3::hash(&text).into()))
  }

  /// Checks that `relative` may name a file inside an artifact (relative, no `..`, not the manifest).
  ///
  /// The same rule every producer's files, every [`Artifact::path`](crate::Artifact::path) and every manifest read
  /// from a remote tier must pass. Backslashes are refused on every platform, so a path means the same everywhere.
  ///
  /// # Arguments
  ///
  /// * `relative` - the candidate path, `/`-separated.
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

  /// Checks that this manifest records `key`, that its recipe hashes to `key`, and that every path stays inside.
  ///
  /// # Arguments
  ///
  /// * `key` - the key the manifest must describe.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] if the manifest or its recipe names another key, and [`StoreError::InvalidPath`] or
  /// [`StoreError::ReservedPath`] if a listed path may not name an artifact file.
  pub fn validate(&self, key: &Key) -> Result<(), StoreError> {
    if self.key != *key || self.recipe.key() != *key {
      return Err(StoreError::Corrupt {
        key: *key,
        path: MANIFEST.to_owned(),
      });
    }

    for file in &self.files {
      safe_path(&file.path)?;
    }

    Ok(())
  }

  /// Writes `manifest.json` into an artifact directory and syncs it to disk.
  ///
  /// Overwrites any manifest already there. The store itself publishes through an unsynced write and one combined
  /// sync; this is for callers that write a manifest outside a publication.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory to write `manifest.json` into; it must exist.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if writing or syncing fails.
  pub fn write(&self, dir: &Path) -> Result<(), StoreError> {
    self.write_hashed(dir)?;

    let path = dir.join(MANIFEST);

    fs::File::open(&path)
      .and_then(|file| file.sync_all())
      .map_err(io(&path))
  }

  // Not synced here: the store syncs the manifest together with the files it names (see `sync_staging`), so a
  // publication pays for one device flush instead of two.
  /// Writes `manifest.json` into `dir` without syncing it, returning the BLAKE3 of the bytes written (what a stamp
  /// records).
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory to write `manifest.json` into; it must exist.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if it cannot be written.
  pub(crate) fn write_hashed(&self, dir: &Path) -> Result<Key, StoreError> {
    let path = dir.join(MANIFEST);
    let text = serde_json::to_vec_pretty(self).map_err(json(&path))?;
    let mut file = fs::File::create(&path).map_err(io(&path))?;
    file.write_all(&text).map_err(io(&path))?;

    Ok(blake3::hash(&text).into())
  }
}

/// Checks that `relative` names a file inside an artifact: non-empty, relative, and made only of normal components (no
/// `..`, no root, no drive prefix, and not the manifest itself).
///
/// # Arguments
///
/// * `relative` - the candidate path.
///
/// # Returns
///
/// `relative` as a [`Path`], borrowed, ready to join onto an artifact directory.
///
/// # Errors
///
/// [`StoreError::InvalidPath`] for an empty, absolute, climbing or backslashed path or the manifest's own name, and
/// [`StoreError::ReservedPath`] if any component is a name the OS file browser writes.
pub fn safe_path(relative: &str) -> Result<&Path, StoreError> {
  let path = Path::new(relative);

  let normal = path
    .components()
    .all(|part| matches!(part, std::path::Component::Normal(_)));

  if relative.is_empty() || !normal || relative == MANIFEST || relative.contains('\\') {
    return Err(StoreError::InvalidPath(relative.to_owned()));
  }

  // A published artifact's listing skips these names, so a file under one would never be hashed, verified or copied.
  if path
    .components()
    .any(|part| is_os_metadata(&part.as_os_str().to_string_lossy()))
  {
    return Err(StoreError::ReservedPath(relative.to_owned()));
  }

  Ok(path)
}

/// Checks `relative` with [`safe_path`] and writes it the way the manifest lists it: components joined by `/`.
///
/// Empty and `.` components disappear: `a//b` and `a/./b` both become `a/b`.
///
/// # Arguments
///
/// * `relative` - the path a producer named.
///
/// # Errors
///
/// As [`safe_path`].
pub fn normalize(relative: &str) -> Result<String, StoreError> {
  let path = safe_path(relative)?;

  let parts: Vec<_> = path
    .components()
    .map(|part| part.as_os_str().to_string_lossy())
    .collect();

  Ok(parts.join("/"))
}

/// The output hash of an artifact: BLAKE3 over each entry's path, size and file hash, in the order given.
///
/// # Arguments
///
/// * `files` - the artifact's entries, sorted by path as [`Manifest::files`] keeps them.
#[must_use]
pub fn output_hash(files: &[FileEntry]) -> Key {
  let mut hasher = blake3::Hasher::new_derive_key(OUTPUT_CONTEXT);

  for file in files {
    hasher.update(&(file.path.len() as u64).to_le_bytes());
    hasher.update(file.path.as_bytes());
    hasher.update(&file.bytes.to_le_bytes());
    hasher.update(file.blake3.as_bytes());
  }

  hasher.finalize().into()
}

// Finder and Explorer drop these into any folder a person opens; one inside an artifact is not corruption.
/// Whether `name` is a file the operating system's file browser writes on its own.
///
/// # Arguments
///
/// * `name` - one path component (a file or directory name), not a whole path.
pub(crate) fn is_os_metadata(name: &str) -> bool {
  name == ".DS_Store" || name == "Thumbs.db" || name == "desktop.ini" || name.starts_with("._")
}

/// Lists every regular file under `dir` except the manifest and OS metadata, as sorted `/`-separated relative paths.
///
/// Symbolic links and other special entries are neither listed nor followed.
///
/// # Arguments
///
/// * `dir` - a published (or fetched) artifact directory.
///
/// # Errors
///
/// [`StoreError::Io`] if a directory cannot be listed or an entry's type cannot be read.
pub fn list_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, Walk::Published)
}

// Staging is listed whole: a producer's file under an OS metadata name is refused by `safe_path`, and anything that is
// not a regular file or directory is refused here, never dropped.
/// Lists every regular file under `dir` except the manifest, OS metadata included, as sorted relative paths.
///
/// # Arguments
///
/// * `dir` - a staging directory a producer has finished writing.
///
/// # Errors
///
/// [`StoreError::SpecialFile`] for an entry that is neither a regular file nor a directory (a symbolic link, say),
/// and [`StoreError::Io`] as for [`list_files`].
pub(crate) fn list_staging_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, Walk::Staging)
}

/// What a walk lists, and what it does with entries it does not list.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walk {
  /// A published or fetched artifact: OS metadata names and special entries are skipped (and not followed).
  Published,
  /// A producer's staging: everything is listed, and a special entry is refused with [`StoreError::SpecialFile`].
  Staging,
}

/// Walks `dir` for regular files other than the manifest, treating OS metadata and special entries as `walk` says.
///
/// Symbolic links are never followed.
///
/// # Arguments
///
/// * `dir` - the root of the walk; returned paths are relative to it.
/// * `walk` - whether `dir` is published (skip OS metadata and special entries) or staging (list it all, refuse
///   special entries).
///
/// # Errors
///
/// [`StoreError::Io`] if a directory cannot be listed or an entry's type cannot be read, and
/// [`StoreError::SpecialFile`] for a special entry in staging.
fn walk_files(dir: &Path, walk: Walk) -> Result<Vec<String>, StoreError> {
  let relative = |path: &Path| {
    path
      .strip_prefix(dir)
      .unwrap_or(path)
      .components()
      .map(|part| part.as_os_str().to_string_lossy())
      .collect::<Vec<_>>()
      .join("/")
  };

  let mut out = Vec::new();
  let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];

  while let Some(current) = stack.pop() {
    for entry in fs::read_dir(&current).map_err(io(&current))? {
      let entry = entry.map_err(io(&current))?;
      let path = entry.path();
      let kind = entry.file_type().map_err(io(&path))?;

      if walk == Walk::Published && is_os_metadata(&entry.file_name().to_string_lossy()) {
        tracing::debug!(path = %path.display(), "ignoring a file the OS file browser wrote");
        continue;
      }

      if kind.is_dir() {
        stack.push(path);
      } else if kind.is_file() {
        let text = relative(&path);

        if text != MANIFEST {
          out.push(text);
        }
      } else if walk == Walk::Staging {
        return Err(StoreError::SpecialFile(relative(&path)));
      }
    }
  }

  out.sort();

  Ok(out)
}

// The size is the number of bytes hashed, not a separate `stat`, so size and hash always describe the same bytes.
/// Hashes one store file (immutable once written), memory-mapped and hashed on every core.
///
/// # Arguments
///
/// * `path` - a file inside the store or a producer's own staging; never a file another program may rewrite.
///
/// # Returns
///
/// The number of bytes hashed and their BLAKE3.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be opened, mapped or read.
pub fn hash_file(path: &Path) -> Result<(u64, Key), StoreError> {
  let mut hasher = blake3::Hasher::new();
  hasher.update_mmap_rayon(path).map_err(io(path))?;

  Ok((hasher.count(), hasher.finalize().into()))
}

/// Bytes read per step when hashing a file the store does not own (16 MiB): a power of two, so every step hashes in
/// parallel.
pub(crate) const SOURCE_CHUNK: usize = 16 << 20;

// A source file belongs to someone else (a sync client may rewrite or truncate it at any moment), so it is read, not
// mapped: a truncation then ends the read early instead of raising SIGBUS, and the caller's change check reports it.
/// Hashes a file the store does not own with buffered reads, each chunk hashed on every core.
///
/// # Arguments
///
/// * `path` - the source file.
///
/// # Returns
///
/// The number of bytes read and their BLAKE3; the caller compares the file's metadata before and after to detect a
/// change mid-read.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be opened or a read fails (other than by interruption, which is retried).
pub(crate) fn hash_source(path: &Path) -> Result<(u64, Key), StoreError> {
  let mut file = fs::File::open(path).map_err(io(path))?;
  let mut hasher = blake3::Hasher::new();
  let mut buffer = vec![0_u8; SOURCE_CHUNK];

  loop {
    let mut filled = 0;

    while filled < buffer.len() {
      match file.read(&mut buffer[filled..]) {
        Ok(0) => break,
        Ok(read) => filled += read,
        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
        Err(source) => {
          return Err(StoreError::Io {
            path: path.to_owned(),
            source,
          });
        }
      }
    }

    hasher.update_rayon(&buffer[..filled]);

    if filled < buffer.len() {
      break;
    }
  }

  Ok((hasher.count(), hasher.finalize().into()))
}

// Order matters only between this call and the rename that follows it: nothing in a staging directory is visible
// until the rename, so its files, its manifest and its directories are flushed together in one parallel step. On
// macOS `sync_all` is `F_FULLFSYNC`, a full device flush costing about 3.8 ms on an Apple SSD; flushes issued at the
// same time share one device flush, while each sequential step pays it again. The directories are flushed too, so
// the names the files are reached by survive with them.
/// Flushes the listed files under a staging directory, every directory between them and `dir`, and `dir` itself to
/// stable storage, all in parallel.
///
/// # Arguments
///
/// * `dir` - the staging directory.
/// * `paths` - the files to flush, relative to `dir` and `/`-separated (the artifact's files and its manifest).
///
/// # Errors
///
/// [`StoreError::Io`] naming a file or directory that cannot be opened or synced.
pub(crate) fn sync_staging(dir: &Path, paths: &[String]) -> Result<(), StoreError> {
  let mut dirs: Vec<PathBuf> = paths
    .iter()
    .flat_map(|relative| Path::new(relative).ancestors().skip(1))
    .filter(|ancestor| !ancestor.as_os_str().is_empty())
    .map(|ancestor| dir.join(ancestor))
    .collect();

  dirs.push(dir.to_owned());
  dirs.sort_unstable();
  dirs.dedup();

  paths
    .par_iter()
    .map(|relative| dir.join(relative))
    .map(|path| {
      fs::File::open(&path)
        .and_then(|file| file.sync_all())
        .map_err(io(&path))
    })
    .chain(dirs.par_iter().map(|path| sync_dir(path)))
    .collect::<Result<(), StoreError>>()
}

/// Flushes a directory's entries (a rename into it, say) to stable storage; a no-op where directories cannot be opened.
///
/// # Arguments
///
/// * `dir` - the directory whose entries must survive a power loss.
///
/// # Errors
///
/// [`StoreError::Io`] if the directory cannot be opened or synced (Unix only).
pub(crate) fn sync_dir(dir: &Path) -> Result<(), StoreError> {
  #[cfg(unix)]
  fs::File::open(dir).and_then(|file| file.sync_all()).map_err(io(dir))?;

  #[cfg(not(unix))]
  let _ = dir;

  Ok(())
}

/// Hashes every listed file under `dir`, files in parallel.
///
/// # Arguments
///
/// * `dir` - the artifact or staging directory.
/// * `paths` - the files to hash, relative to `dir`; the entries come back in the same order.
///
/// # Errors
///
/// [`StoreError::Io`] for the first file that cannot be hashed.
pub fn hash_files(dir: &Path, paths: &[String]) -> Result<Vec<FileEntry>, StoreError> {
  paths
    .par_iter()
    .map(|relative| {
      let (bytes, blake3) = hash_file(&dir.join(relative))?;

      Ok(FileEntry {
        path: relative.clone(),
        bytes,
        blake3,
      })
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn sync_staging_flushes_nested_files_and_names_the_missing_one() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::create_dir_all(dir.path().join("a/b"))?;
    fs::write(dir.path().join("a/b/deep.bin"), b"deep")?;
    fs::write(dir.path().join("top.bin"), b"top")?;
    sync_staging(dir.path(), &["a/b/deep.bin".to_owned(), "top.bin".to_owned()])?;

    let missing = sync_staging(dir.path(), &["top.bin".to_owned(), "gone/missing.bin".to_owned()]);

    let Err(StoreError::Io { path, source }) = missing else {
      panic!("expected an I/O error, got {missing:?}");
    };

    assert_eq!(source.kind(), std::io::ErrorKind::NotFound);

    assert!(
      path.ends_with("gone/missing.bin") || path.ends_with("gone"),
      "{}",
      path.display()
    );

    Ok(())
  }

  #[test]
  fn write_hashed_returns_the_hash_of_the_bytes_on_disk() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let recipe = Recipe::new("test.kind", crate::Producer::built_in("test", "1"));

    let manifest = Manifest {
      format: FORMAT,
      key: recipe.key(),
      recipe,
      determinism: Determinism::Exact,
      output: output_hash(&[]),
      files: Vec::new(),
      wall_ms: 0,
      created_unix_ms: 0,
    };

    let hash = manifest.write_hashed(dir.path())?;
    assert_eq!(hash, Key::from(blake3::hash(&fs::read(dir.path().join(MANIFEST))?)));

    manifest.write(dir.path())?;
    assert_eq!(Manifest::read_hashed_for(dir.path(), &manifest.key)?.1, hash);

    Ok(())
  }

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  fn manifest_for(recipe: Recipe, files: Vec<FileEntry>) -> Manifest {
    Manifest {
      format: FORMAT,
      key: recipe.key(),
      recipe,
      determinism: Determinism::Recipe,
      output: output_hash(&files),
      files,
      wall_ms: 1,
      created_unix_ms: 2,
    }
  }

  fn entry(path: &str, bytes: u64) -> FileEntry {
    FileEntry {
      path: path.to_owned(),
      bytes,
      blake3: Key::from(blake3::hash(path.as_bytes())),
    }
  }

  #[test]
  fn normalize_joins_components_with_slashes_and_drops_empty_ones() -> TestResult {
    assert_eq!(normalize("a//b/./c.npy")?, "a/b/c.npy");
    assert_eq!(normalize("plain.bin")?, "plain.bin");

    assert!(
      matches!(normalize("./a"), Err(StoreError::InvalidPath(_))),
      "a leading . is not a normal component"
    );

    assert!(matches!(normalize("a/Thumbs.db"), Err(StoreError::ReservedPath(_))));

    assert!(
      matches!(normalize("._resource/x"), Err(StoreError::ReservedPath(_))),
      "any component counts"
    );

    assert!(
      normalize("sub/manifest.json").is_ok(),
      "only the top-level manifest name is taken"
    );

    Ok(())
  }

  #[test]
  fn os_metadata_names_are_exactly_the_four_browsers_write() {
    for name in [".DS_Store", "Thumbs.db", "desktop.ini", "._x", "._"] {
      assert!(is_os_metadata(name), "{name}");
    }

    for name in ["DS_Store", ".DS_Store2", "thumbs.db", "Desktop.ini", "_.x", "a._b"] {
      assert!(!is_os_metadata(name), "{name}");
    }
  }

  #[test]
  fn validate_refuses_another_key_a_tampered_recipe_and_an_escaping_path() -> TestResult {
    let recipe = Recipe::new("test.validate", crate::Producer::built_in("test", "1"));
    let good = manifest_for(recipe.clone(), vec![entry("a.bin", 1)]);
    good.validate(&recipe.key())?;

    let other = Key::from_bytes([9; 32]);

    assert!(
      matches!(good.validate(&other), Err(StoreError::Corrupt { key, path }) if key == other && path == MANIFEST)
    );

    let mut tampered = good.clone();
    tampered.recipe.kind = "test.other".into();

    assert!(
      matches!(tampered.validate(&recipe.key()), Err(StoreError::Corrupt { .. })),
      "the recipe must hash to the key"
    );

    let mut escaping = good.clone();
    escaping.files.push(entry("../outside", 1));

    assert!(matches!(
      escaping.validate(&recipe.key()),
      Err(StoreError::InvalidPath(_))
    ));

    Ok(())
  }

  #[test]
  fn a_manifest_round_trips_through_disk_and_bad_ones_are_typed_errors() -> TestResult {
    let dir = tempfile::tempdir()?;
    assert!(matches!(Manifest::read(dir.path()), Err(StoreError::Io { .. })));

    let recipe = Recipe::new("test.disk", crate::Producer::built_in("test", "1"));
    let manifest = manifest_for(recipe.clone(), vec![entry("a.bin", 3), entry("b/c.bin", 4)]);
    manifest.write(dir.path())?;

    assert_eq!(Manifest::read(dir.path())?, manifest);
    assert_eq!(Manifest::read_for(dir.path(), &recipe.key())?, manifest);
    assert_eq!(manifest.total_bytes(), 7);

    // The on-disk spelling of the determinism is part of the format.
    let text = fs::read_to_string(dir.path().join(MANIFEST))?;
    assert!(text.contains("\"determinism\": \"recipe\""), "{text}");
    assert_eq!(serde_json::to_string(&Determinism::Exact)?, "\"exact\"");

    fs::write(dir.path().join(MANIFEST), &text[..text.len() / 2])?;
    assert!(matches!(Manifest::read(dir.path()), Err(StoreError::Json { .. })));

    assert!(matches!(
      Manifest::read_for(dir.path(), &recipe.key()),
      Err(StoreError::Json { .. })
    ));

    Ok(())
  }

  #[test]
  fn the_output_hash_covers_every_field_of_every_entry_in_order() {
    let base = vec![entry("a", 1), entry("b", 2)];
    let reference = output_hash(&base);
    let mut changed_bytes = base.clone();
    changed_bytes[0].bytes = 9;

    let mut changed_hash = base.clone();
    changed_hash[1].blake3 = Key::from_bytes([0; 32]);

    let mut changed_path = base.clone();
    changed_path[1].path = "c".into();

    let reversed: Vec<FileEntry> = base.iter().rev().cloned().collect();

    for (name, files) in [
      ("bytes", changed_bytes),
      ("hash", changed_hash),
      ("path", changed_path),
      ("order", reversed),
    ] {
      assert_ne!(output_hash(&files), reference, "{name}");
    }

    assert_ne!(output_hash(&[]), reference);
  }

  #[test]
  fn listings_skip_the_manifest_and_os_metadata_only_where_asked() -> TestResult {
    let dir = tempfile::tempdir()?;
    fs::create_dir_all(dir.path().join("deep/er"))?;
    fs::create_dir_all(dir.path().join("._hidden"))?;

    for file in [
      "z.bin",
      "deep/er/a.bin",
      "deep/.DS_Store",
      MANIFEST,
      "._hidden/inner.bin",
      "deep/manifest.json",
    ] {
      fs::write(dir.path().join(file), b"x")?;
    }

    assert_eq!(
      list_files(dir.path())?,
      ["deep/er/a.bin", "deep/manifest.json", "z.bin"]
    );

    assert_eq!(
      list_staging_files(dir.path())?,
      [
        "._hidden/inner.bin",
        "deep/.DS_Store",
        "deep/er/a.bin",
        "deep/manifest.json",
        "z.bin"
      ]
    );

    assert!(matches!(
      list_files(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

    Ok(())
  }

  #[cfg(unix)]
  #[test]
  fn listings_do_not_follow_or_list_symbolic_links() -> TestResult {
    let dir = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    fs::write(outside.path().join("secret.bin"), b"s")?;
    fs::write(dir.path().join("real.bin"), b"r")?;
    std::os::unix::fs::symlink(outside.path(), dir.path().join("linked-dir"))?;
    std::os::unix::fs::symlink(outside.path().join("secret.bin"), dir.path().join("linked.bin"))?;

    assert_eq!(list_files(dir.path())?, ["real.bin"]);

    // In staging the same links are refused by name, not skipped.
    assert!(matches!(
      list_staging_files(dir.path()),
      Err(StoreError::SpecialFile(path)) if path == "linked-dir" || path == "linked.bin"
    ));

    Ok(())
  }

  #[test]
  fn hashing_a_source_and_mapping_a_store_file_agree_across_chunk_boundaries() -> TestResult {
    let dir = tempfile::tempdir()?;

    for len in [
      0,
      1,
      SOURCE_CHUNK - 1,
      SOURCE_CHUNK,
      SOURCE_CHUNK + 1,
      2 * SOURCE_CHUNK + 7,
    ] {
      let bytes: Vec<u8> = (0..len).map(|i| u8::try_from(i % 251).unwrap_or(0)).collect();
      let path = dir.path().join("f.bin");
      fs::write(&path, &bytes)?;

      let expected = (len as u64, Key::from(blake3::hash(&bytes)));
      assert_eq!(hash_source(&path)?, expected, "source, {len} bytes");
      assert_eq!(hash_file(&path)?, expected, "mapped, {len} bytes");
    }

    assert!(matches!(
      hash_source(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

    assert!(matches!(
      hash_file(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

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

  #[cfg(unix)]
  #[test]
  fn syncing_a_missing_directory_is_an_error() {
    let dir = tempfile::tempdir().map(|dir| dir.path().join("absent"));
    assert!(dir.is_ok_and(|dir| matches!(sync_dir(&dir), Err(StoreError::Io { .. }))));
  }
}
