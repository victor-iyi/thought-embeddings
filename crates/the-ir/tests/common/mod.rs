//! What the integration tests share beyond the crate's own fixtures (`the_ir::testing`).
//!
//! A writer without features, a file of samples to adopt, table forgery, the files of an artifact against their
//! entries, and the reason a refusal gives.

// Each test binary compiles this module on its own and uses only some of it. An `expect` would fail in a binary that
// uses every helper, so the lint is allowed here.
#![allow(dead_code, reason = "each test binary uses a subset of these helpers")]

use std::path::{Path, PathBuf};

use the_ir::testing::{id, provenance};
use the_ir::{IrError, RecordingWriter, SignalForm};
use the_store::{FileEntry, Key, NpyDtype, NpyWriter};

/// The result type of tests that use `?`.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A writer in `dir` for subject `S1` doing task `T`: a continuous recording with no feature and no stream yet.
pub fn plain_writer(dir: &Path) -> Result<RecordingWriter, IrError> {
  RecordingWriter::create(dir, id("S1", "T"), SignalForm::Continuous, provenance(), vec![])
}

/// Creates the folder `name` under `root` and returns its path.
pub fn folder(root: &Path, name: &str) -> std::io::Result<PathBuf> {
  let path = root.join(name);
  std::fs::create_dir_all(&path)?;

  Ok(path)
}

/// Writes `part.npy` into `dir`: `rows` rows of two f32 channels, every sample `value`.
///
/// Returns the file's path and its entry, as a published artifact would hand them to
/// [`RecordingWriter::adopt_part`].
pub fn source_part(dir: &Path, rows: usize, value: f32) -> Result<(PathBuf, FileEntry), Box<dyn std::error::Error>> {
  let entry = NpyWriter::write_array(dir, "part.npy", &[rows as u64, 2], &vec![value; 2 * rows])?;

  Ok((dir.join("part.npy"), entry))
}

/// Replaces table `name` of the artifact in `dir` with `data` of `shape`, as a tampering hand would.
///
/// Whatever opened the artifact must be dropped first: a mapped file must not be rewritten.
pub fn forge<T: NpyDtype>(dir: &Path, name: &str, shape: &[u64], data: &[T]) -> TestResult {
  let path = dir.join(name);

  if path.exists() {
    std::fs::remove_file(&path)?;
  }

  NpyWriter::write_array(dir, name, shape, data)?;

  Ok(())
}

/// Rewrites the artifact's `recording.json` (or any JSON file `name`) by replacing `from` with `to`, which must occur.
pub fn edit_json(dir: &Path, name: &str, from: &str, to: &str) -> TestResult {
  let path = dir.join(name);
  let text = std::fs::read_to_string(&path)?;

  if !text.contains(from) {
    return Err(format!("{from:?} is not in {name}").into());
  }

  std::fs::write(&path, text.replace(from, to))?;

  Ok(())
}

/// Every file under `dir`, as a path relative to it with `/` between its parts, sorted.
pub fn files_under(dir: &Path) -> std::io::Result<Vec<String>> {
  let mut files = Vec::new();
  let mut folders = vec![dir.to_path_buf()];

  while let Some(folder) = folders.pop() {
    for entry in std::fs::read_dir(&folder)? {
      let path = entry?.path();

      if path.is_dir() {
        folders.push(path);
      } else {
        let relative = path.strip_prefix(dir).unwrap_or(&path);
        files.push(relative.to_string_lossy().replace('\\', "/"));
      }
    }
  }

  files.sort_unstable();

  Ok(files)
}

/// Checks that `entries` are exactly the files under `dir`, each with the size and hash of its file.
///
/// A writer that returns such entries leaves the store nothing to hash.
///
/// # Panics
///
/// When a file has no entry, an entry has no file, or a size or a hash differs.
pub fn assert_entries_are_the_files(dir: &Path, entries: &[FileEntry]) -> TestResult {
  let mut paths: Vec<&str> = entries.iter().map(|entry| entry.path.as_str()).collect();
  paths.sort_unstable();

  assert_eq!(paths, files_under(dir)?, "one entry per file on disk");

  for entry in entries {
    let bytes = std::fs::read(dir.join(&entry.path))?;

    assert_eq!(bytes.len() as u64, entry.bytes, "{}", entry.path);
    assert_eq!(Key::from(blake3::hash(&bytes)), entry.blake3, "{}", entry.path);
  }

  Ok(())
}

/// The reason of an [`IrError::Invalid`].
///
/// # Panics
///
/// On success or any other error, so an assertion on the reason can never pass by accident: the `Debug` form of
/// an opened recording contains words such as `span` and `counts`.
pub fn invalid_reason<T: std::fmt::Debug>(result: Result<T, IrError>) -> String {
  match result {
    Err(IrError::Invalid { reason, .. }) => reason,
    other => panic!("expected an invalid-IR error, got {other:?}"),
  }
}
