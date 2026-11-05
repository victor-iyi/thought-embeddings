//! The manifest written beside every artifact, last, as the mark that the artifact is complete.

use std::fs;
use std::io::Write;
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

  /// Reads `manifest.json` from an artifact directory, without checking it against a key.
  pub fn read(dir: &Path) -> Result<Self, StoreError> {
    let path = dir.join(MANIFEST);
    let text = fs::read(&path).map_err(io(&path))?;
    serde_json::from_slice(&text).map_err(json(&path))
  }

  /// Reads `manifest.json` and checks that it describes `key`: its recorded key is `key`, its recipe hashes to `key`
  /// and every file path stays inside the artifact. A manifest from a remote tier, or one moved on disk, is trusted
  /// only after this check.
  pub fn read_for(dir: &Path, key: &Key) -> Result<Self, StoreError> {
    let manifest = Self::read(dir)?;
    manifest.validate(key)?;
    Ok(manifest)
  }

  /// Checks that `relative` may name a file inside an artifact (relative, no `..`, not the manifest).
  pub fn check_path(relative: &str) -> Result<&Path, StoreError> {
    safe_path(relative)
  }

  /// Checks that this manifest describes `key` and that its paths are safe. See [`Manifest::read_for`].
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
  pub fn write(&self, dir: &Path) -> Result<(), StoreError> {
    let path = dir.join(MANIFEST);
    let text = serde_json::to_vec_pretty(self).map_err(json(&path))?;
    let mut file = fs::File::create(&path).map_err(io(&path))?;
    file.write_all(&text).map_err(io(&path))?;
    file.sync_all().map_err(io(&path))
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
  Ok(path)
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

/// Lists every regular file under `dir` except the manifest, as sorted `/`-separated relative paths.
pub fn list_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  let mut out = Vec::new();
  let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
  while let Some(current) = stack.pop() {
    for entry in fs::read_dir(&current).map_err(io(&current))? {
      let entry = entry.map_err(io(&current))?;
      let path = entry.path();
      let kind = entry.file_type().map_err(io(&path))?;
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

/// Hashes one file. Large files are memory-mapped and hashed on every core.
///
/// The size is the number of bytes hashed, not a separate `stat`, so size and hash always describe the same bytes.
pub fn hash_file(path: &Path) -> Result<(u64, Key), StoreError> {
  let mut hasher = blake3::Hasher::new();
  hasher.update_mmap_rayon(path).map_err(io(path))?;
  Ok((hasher.count(), hasher.finalize().into()))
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
