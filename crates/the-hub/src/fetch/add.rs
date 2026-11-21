//! `add`: the files of a model that are already on disk.

use std::fs::File;
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};

use sha2::{Digest as _, Sha256};
use the_store::{Cancel, FileWriter, Key, Store};
use tracing::info;

use super::publish;
use super::state::{ModelState, status};
use crate::HubError;
use crate::scratch::Scratch;
use crate::source::{ModelEntry, SourceFile, regular_file};

/// The size of the buffer a source file is copied through.
const COPY_BUFFER: usize = 1 << 20;

/// What one copy of a source file gave: its size and both of its digests.
#[derive(Debug)]
struct Copied {
  /// Bytes read and written.
  bytes: u64,
  /// The SHA-256 of the bytes, lowercase hexadecimal: what the registry names.
  sha256: String,
  /// The BLAKE3 of the bytes: what the store keys the copy by, so publishing it reads nothing.
  blake3: Key,
}

/// Imports the files of `entry` from `dir`, under the keys `fetch` (with the `net` feature) would give them.
///
/// Each file is read once and checked against the registry's size and SHA-256 before anything is published, so a
/// wrong file publishes nothing. The folder's files are copied, never moved or linked: each is read once into a
/// scratch folder of the store, hashed as it is copied, and the copies are published by rename. A file the store
/// already holds is not read. `cancel` is checked before each buffer; a cancelled add publishes nothing and leaves no
/// copy behind.
///
/// # Errors
///
/// [`HubError::Unpinned`] if a file has no SHA-256 in the registry, [`HubError::NotRegular`] if a path is a link or a
/// folder, [`HubError::Io`] if a file is missing, [`HubError::Size`] or [`HubError::Checksum`] if a file is not the
/// one the registry names, [`HubError::Store`] if an artifact cannot be published, and [`HubError::Cancelled`] once
/// `cancel` fires.
///
/// # Examples
///
/// ```
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let folder = tempfile::tempdir()?;
/// the_hub::testing::write_files(folder.path())?;
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
///
/// assert!(the_hub::fetch::add(&store, entry, folder.path(), &the_store::Cancel::new())?.complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn add(store: &Store, entry: &ModelEntry, dir: &Path, cancel: &Cancel) -> Result<ModelState, HubError> {
  cancel.check()?;

  let before = status(store, entry)?;

  // Made on the first file to copy, so an entry the store already holds touches nothing.
  let mut scratch: Option<Scratch> = None;
  let mut checked: Vec<(&SourceFile, PathBuf, Key)> = Vec::new();

  // One file after another: the crate has no thread pool in its default build, and one stream keeps the disk busy.
  for file in &entry.source.files {
    if file.sha256.is_empty() {
      return Err(HubError::Unpinned {
        name: entry.name.clone(),
        path: file.path.clone(),
      });
    }

    let present = before
      .files
      .iter()
      .any(|state| state.path == file.path && state.present);

    if present {
      continue;
    }

    let path = regular_file(dir, &file.path)?;
    let on_disk = path.metadata().map_err(|source| HubError::io(&path, source))?.len();

    // A file of another size is refused before a byte of it is read.
    if on_disk != file.bytes {
      return Err(HubError::Size {
        path,
        expected: file.bytes,
        actual: on_disk,
      });
    }

    let folder = match &scratch {
      Some(made) => made.path(),
      None => scratch.insert(Scratch::new(store)?).path(),
    };

    let source = File::open(&path).map_err(|source| HubError::io(&path, source))?;

    tracing::trace!(target: the_store::READS, path = %path.display(), "reading a file to add");

    let copied = copy_checked(source, &path, folder, &file.path, cancel)?;

    check(file, &path, &copied)?;

    checked.push((file, folder.join(&file.path), copied.blake3));
  }

  for (file, copy, blake3) in checked {
    // The key is the registry's, so these bytes land where a download of them would; the copy moves by rename.
    let (_, outcome) = publish(store, &entry.source, file, copy, false, Some(blake3))?;

    info!(path = %file.path, ?outcome, "added");
  }

  // A copy the store already held (another process added it first) goes with the folder.
  drop(scratch);

  status(store, entry)
}

/// Whether `copied` is the file the registry names.
///
/// # Errors
///
/// [`HubError::Size`] or [`HubError::Checksum`], naming `path`.
fn check(file: &SourceFile, path: &Path, copied: &Copied) -> Result<(), HubError> {
  if copied.bytes != file.bytes {
    return Err(HubError::Size {
      path: path.to_path_buf(),
      expected: file.bytes,
      actual: copied.bytes,
    });
  }

  if !copied.sha256.eq_ignore_ascii_case(&file.sha256) {
    return Err(HubError::Checksum {
      path: path.to_path_buf(),
      expected: file.sha256.clone(),
      actual: copied.sha256.clone(),
    });
  }

  Ok(())
}

/// Copies `reader` (the file at `from`) to `relative` under `folder` in one pass, hashing the bytes with SHA-256 and,
/// as they are written, BLAKE3; `cancel` is checked before each buffer.
///
/// # Errors
///
/// [`HubError::Io`] naming `from` if a read fails, [`HubError::Store`] if the copy cannot be written, and
/// [`HubError::Cancelled`] once `cancel` fires.
fn copy_checked(
  mut reader: impl Read,
  from: &Path,
  folder: &Path,
  relative: &str,
  cancel: &Cancel,
) -> Result<Copied, HubError> {
  let mut writer = FileWriter::create(folder, relative)?;
  let mut sha256 = Sha256::new();
  let mut buffer = vec![0_u8; COPY_BUFFER];
  let mut bytes = 0_u64;

  loop {
    cancel.check()?;

    let read = match reader.read(&mut buffer) {
      Ok(0) => break,
      Ok(read) => read,
      Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(source) => return Err(HubError::io(from, source)),
    };

    let piece = &buffer[..read];

    sha256.update(piece);
    writer
      .write_all(piece)
      .map_err(|source| HubError::io(folder.join(relative), source))?;

    bytes += read as u64;
  }

  #[cfg(feature = "testing")]
  crate::testing::count_source_bytes(bytes);

  let written = writer.finish()?;

  Ok(Copied {
    bytes,
    sha256: the_ingest::fetch::hex(&sha256.finalize()),
    blake3: written.blake3,
  })
}

#[cfg(test)]
mod tests;
