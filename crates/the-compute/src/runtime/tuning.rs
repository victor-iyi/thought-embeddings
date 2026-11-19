//! [`TuningReport`]: what the tuning folder holds, as a host shows it: its files, their bytes, when one was last
//! written, and the digest a run records.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::Serialize;
use the_store::{Cancel, Key};

use crate::error::{ComputeError, io};

/// The tuning state under one folder, as it stands when read.
///
/// CubeCL keeps every device's kernels and autotune results of one build in one folder, so two devices of a build
/// report the same state. A folder that does not exist yet, or holds no file, has no state: [`files`](Self::files)
/// is 0, [`written_unix_ms`](Self::written_unix_ms) is `None`, and the digest is that of no files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TuningReport {
  /// The folder read: absolute, since tuning settings refuse a relative one.
  pub folder: PathBuf,
  /// The regular files under it, at any depth.
  pub files: usize,
  /// Their bytes in all.
  pub bytes: u64,
  /// When the newest file was last modified, in milliseconds since the Unix epoch; `None` with no file, or where
  /// the file system keeps no modification time.
  pub written_unix_ms: Option<u64>,
  /// The digest a run records for this state: each file's name, size and bytes, in path order.
  pub digest: Key,
}

impl TuningReport {
  /// Whether the folder holds any tuning state yet.
  #[must_use]
  pub const fn has_state(&self) -> bool {
    self.files > 0
  }
}

/// Reads the tuning state under `dir`: the files, their bytes, the newest modification time and the digest.
///
/// The folder is listed once; the counts and the digest describe the same list of files.
///
/// # Errors
///
/// [`ComputeError::Io`] when a file cannot be listed, read or measured, and [`ComputeError::Store`] holding
/// [`the_store::StoreError::Cancelled`] when `cancel` fires between files.
pub(crate) fn report(dir: &Path, cancel: &Cancel) -> Result<TuningReport, ComputeError> {
  let names = listing(dir)?;

  let mut bytes = 0_u64;
  let mut newest: Option<u64> = None;

  // A stat per file: cheap beside the digest below, which reads every byte.
  for name in &names {
    cancel.check()?;

    let path = dir.join(name);
    let metadata = fs::metadata(&path).map_err(io(&path))?;
    let written = metadata
      .modified()
      .ok()
      .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
      .and_then(|since| u64::try_from(since.as_millis()).ok());

    bytes += metadata.len();
    newest = newest.max(written);
  }

  let digest = digest_with(dir, &names, cancel)?;

  Ok(TuningReport {
    folder: dir.to_path_buf(),
    files: names.len(),
    bytes,
    written_unix_ms: newest,
    digest,
  })
}

/// BLAKE3 of the regular files under `dir`: each file's path relative to `dir`, its size and its bytes, in path
/// order. A folder that does not exist is a folder with no files.
///
/// # Errors
///
/// [`ComputeError::Io`] when a file cannot be listed or read, and [`ComputeError::Store`] holding
/// [`the_store::StoreError::Cancelled`] when `cancel` fires between files.
pub(crate) fn digest(dir: &Path, cancel: &Cancel) -> Result<Key, ComputeError> {
  let names = listing(dir)?;

  digest_with(dir, &names, cancel)
}

/// The bytes of a tuning file read and hashed at once.
const DIGEST_BLOCK: usize = 1 << 20;

// BLAKE3's own advice: below about 128 KiB, spreading the work costs more than it saves.
/// The smallest block hashed on several threads.
const PARALLEL_FROM: usize = 128 << 10;

/// The regular files under `dir` as relative paths with `/` separators, sorted.
fn listing(dir: &Path) -> Result<Vec<String>, ComputeError> {
  let mut names = Vec::new();
  collect(dir, dir, &mut names)?;
  names.sort();

  Ok(names)
}

/// Hashes `names`, the sorted files under `dir`, stopping between files when `cancel` fires.
fn digest_with(dir: &Path, names: &[String], cancel: &Cancel) -> Result<Key, ComputeError> {
  let mut hasher = blake3::Hasher::new_derive_key("thought-embeddings 2026-11 tuning digest");
  let mut block = vec![0_u8; DIGEST_BLOCK];

  // The files go in path order, into one hash. Inside a file, BLAKE3 spreads each large block over the caller's
  // rayon pool; the hash is the same however many threads did it.
  for name in names {
    cancel.check()?;

    let path = dir.join(name);
    let mut file = File::open(&path).map_err(io(&path))?;
    // The size comes from the open handle, so it is the one of the bytes read below.
    let size = file.metadata().map_err(io(&path))?.len();

    hasher.update(&(name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());
    hasher.update(&size.to_le_bytes());

    let mut left = size;

    while left > 0 {
      let want = usize::try_from(left).map_or(DIGEST_BLOCK, |left| left.min(DIGEST_BLOCK));
      let read = file.read(&mut block[..want]).map_err(io(&path))?;

      if read == 0 {
        let changed = io::Error::new(io::ErrorKind::UnexpectedEof, "the file shrank while it was read");
        return Err(ComputeError::Io { path, source: changed });
      }

      if read >= PARALLEL_FROM {
        hasher.update_rayon(&block[..read]);
      } else {
        hasher.update(&block[..read]);
      }

      left -= read as u64;
    }
  }

  Ok(Key::from(hasher.finalize()))
}

/// Pushes the path of every regular file under `dir`, relative to `root` and with `/` separators, onto `files`.
fn collect(root: &Path, dir: &Path, files: &mut Vec<String>) -> Result<(), ComputeError> {
  let listing = match fs::read_dir(dir) {
    Ok(listing) => listing,
    Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
    Err(source) => {
      return Err(ComputeError::Io {
        path: dir.to_path_buf(),
        source,
      });
    }
  };

  for entry in listing {
    let entry = entry.map_err(io(dir))?;
    let path = entry.path();
    let kind = entry.file_type().map_err(io(&path))?;

    if kind.is_dir() {
      collect(root, &path, files)?;
    } else if kind.is_file()
      && let Ok(relative) = path.strip_prefix(root)
    {
      let name = relative
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>();
      files.push(name.join("/"));
    }
  }

  Ok(())
}
