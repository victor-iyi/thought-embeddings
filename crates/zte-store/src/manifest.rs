//! The manifest written beside every artifact, last, as the mark that the artifact is complete.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io, json};
use crate::key::{Key, Recipe};

/// Name of the manifest file inside an artifact directory.
pub const MANIFEST: &str = "manifest.json";

/// Current manifest format.
pub const FORMAT: u32 = 1;

/// Domain-separation context for an artifact's output hash.
const OUTPUT_CONTEXT: &str = "zte-rs 2026-11 artifact output v1";

/// Domain-separation context for a file group's content hash.
const GROUP_CONTEXT: &str = "zte-rs 2026-11 artifact group v1";

/// Whether a producer gives the same bytes every time it runs on the same inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Determinism {
  /// Same recipe, same bytes (ingestion, views, statistics). A second, different output is an error.
  Exact,
  /// Same recipe, possibly different bytes (GPU training). The first published output wins and is recorded as the
  /// artifact's identity; later runs reuse it instead of overwriting it.
  Recipe,
}

/// One file inside an artifact.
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
  /// Total size of the artifact's files.
  #[must_use]
  pub fn total_bytes(&self) -> u64 {
    self.files.iter().map(|file| file.bytes).sum()
  }

  // Early cutoff: a recipe that reads only one group of an artifact's files takes this key as its input instead of the
  // artifact's key, so re-producing the artifact with that group's bytes unchanged re-keys nothing downstream. Garbage
  // collection does not follow a group hash back to the artifact holding the files: pin that artifact too.
  /// A content key over the files whose path starts with `prefix` (end it with `/` to name a directory), valid as a
  /// [`Recipe::input`]. It covers the prefix, each file's path, size and BLAKE3, and nothing else.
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
  /// # Errors
  ///
  /// As [`Manifest::read`], plus [`StoreError::Corrupt`] if the manifest does not describe `key` and
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if it lists a path outside the artifact.
  pub fn read_for(dir: &Path, key: &Key) -> Result<Self, StoreError> {
    Ok(Self::read_hashed_for(dir, key)?.0)
  }

  /// [`Manifest::read_for`], also returning the BLAKE3 of the bytes it parsed (what a stamp records).
  pub(crate) fn read_hashed_for(dir: &Path, key: &Key) -> Result<(Self, Key), StoreError> {
    let path = dir.join(MANIFEST);
    let text = fs::read(&path).map_err(io(&path))?;
    let manifest: Self = serde_json::from_slice(&text).map_err(json(&path))?;
    manifest.validate(key)?;
    Ok((manifest, blake3::hash(&text).into()))
  }

  /// Checks that `relative` may name a file inside an artifact (relative, no `..`, not the manifest).
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] if `relative` is empty, absolute, climbs out with `..` or names the manifest, and
  /// [`StoreError::ReservedPath`] if it uses a name the OS file browser writes.
  pub fn check_path(relative: &str) -> Result<&Path, StoreError> {
    safe_path(relative)
  }

  /// Checks that this manifest records `key`, that its recipe hashes to `key`, and that every path stays inside.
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
  /// # Errors
  ///
  /// [`StoreError::Json`] if the manifest cannot be serialised, and [`StoreError::Io`] if writing or syncing fails.
  pub fn write(&self, dir: &Path) -> Result<(), StoreError> {
    self.write_hashed(dir).map(|_| ())
  }

  /// [`Manifest::write`], returning the BLAKE3 of the bytes written (what a stamp records).
  pub(crate) fn write_hashed(&self, dir: &Path) -> Result<Key, StoreError> {
    let path = dir.join(MANIFEST);
    let text = serde_json::to_vec_pretty(self).map_err(json(&path))?;
    let mut file = fs::File::create(&path).map_err(io(&path))?;
    file.write_all(&text).map_err(io(&path))?;
    file.sync_all().map_err(io(&path))?;

    Ok(blake3::hash(&text).into())
  }
}

/// Checks that `relative` names a file inside an artifact: non-empty, relative, and made only of normal components (no
/// `..`, no root, no drive prefix, and not the manifest itself).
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
pub fn normalize(relative: &str) -> Result<String, StoreError> {
  let path = safe_path(relative)?;
  let parts: Vec<_> = path
    .components()
    .map(|part| part.as_os_str().to_string_lossy())
    .collect();
  Ok(parts.join("/"))
}

/// Hash over a sorted file list.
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
pub(crate) fn is_os_metadata(name: &str) -> bool {
  name == ".DS_Store" || name == "Thumbs.db" || name == "desktop.ini" || name.starts_with("._")
}

/// Lists every regular file under `dir` except the manifest and OS metadata, as sorted `/`-separated relative paths.
pub fn list_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, true)
}

// Staging is listed whole: a producer's file under an OS metadata name is refused by `safe_path`, never dropped.
/// Lists every regular file under `dir` except the manifest, OS metadata included, as sorted relative paths.
pub(crate) fn list_staging_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, false)
}

/// Walks `dir` for regular files other than the manifest, skipping OS metadata names when `skip_os_metadata` is set.
fn walk_files(dir: &Path, skip_os_metadata: bool) -> Result<Vec<String>, StoreError> {
  let mut out = Vec::new();
  let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
  while let Some(current) = stack.pop() {
    for entry in fs::read_dir(&current).map_err(io(&current))? {
      let entry = entry.map_err(io(&current))?;
      let path = entry.path();
      let kind = entry.file_type().map_err(io(&path))?;
      if skip_os_metadata && is_os_metadata(&entry.file_name().to_string_lossy()) {
        tracing::debug!(path = %path.display(), "ignoring a file the OS file browser wrote");
        continue;
      }
      if kind.is_dir() {
        stack.push(path);
      } else if kind.is_file() {
        let relative = path.strip_prefix(dir).unwrap_or(&path);
        let text = relative
          .components()
          .map(|part| part.as_os_str().to_string_lossy())
          .collect::<Vec<_>>()
          .join("/");
        if text != MANIFEST {
          out.push(text);
        }
      }
    }
  }
  out.sort();
  Ok(out)
}

// The size is the number of bytes hashed, not a separate `stat`, so size and hash always describe the same bytes.
/// Hashes one store file (immutable once written), memory-mapped and hashed on every core.
pub fn hash_file(path: &Path) -> Result<(u64, Key), StoreError> {
  let mut hasher = blake3::Hasher::new();
  hasher.update_mmap_rayon(path).map_err(io(path))?;
  Ok((hasher.count(), hasher.finalize().into()))
}

/// Bytes read per step when hashing a file the store does not own: a power of two, so every step hashes in parallel.
const SOURCE_CHUNK: usize = 16 << 20;

// A source file belongs to someone else (a sync client may rewrite or truncate it at any moment), so it is read, not
// mapped: a truncation then ends the read early instead of raising SIGBUS, and the caller's change check reports it.
/// Hashes a file the store does not own with buffered reads, each chunk hashed on every core.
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

/// Flushes the listed files under `dir` to stable storage, files in parallel.
pub(crate) fn sync_files(dir: &Path, paths: &[String]) -> Result<(), StoreError> {
  paths.par_iter().try_for_each(|relative| {
    let path = dir.join(relative);
    fs::File::open(&path)
      .and_then(|file| file.sync_all())
      .map_err(io(&path))
  })
}

/// Flushes a directory's entries (a rename into it, say) to stable storage; a no-op where directories cannot be opened.
pub(crate) fn sync_dir(dir: &Path) -> Result<(), StoreError> {
  #[cfg(unix)]
  fs::File::open(dir).and_then(|file| file.sync_all()).map_err(io(dir))?;
  #[cfg(not(unix))]
  let _ = dir;

  Ok(())
}

/// Hashes every listed file under `dir`, files in parallel.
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
