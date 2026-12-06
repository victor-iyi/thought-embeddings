//! The result cache: a test binary that passed is not run again while nothing it could read has changed.
//!
//! The key of a binary is a BLAKE3 hash of:
//!
//! * the executable's bytes (every `.rs` change reaches the key here, through the compiled code),
//! * the bytes of every other executable the build made (binaries and examples), since a test may start one,
//! * the arguments it runs with,
//! * the environment it can read (`THE_*`, `RUST_*` except the test thread count, `PROPTEST_*`),
//! * the sorted list of git-tracked paths,
//! * the contents of every git-tracked file that is not a `.rs` file: docs, tomls, fixtures and Python are data a
//!   test may read at run time, and no compiled code carries them, and
//! * the bytes of the workspace's untracked `.env`, which fills the `THE_*` variables a test reads.
//!
//! The rule is conservative on purpose: any tracked non-Rust file changing re-runs every binary.
//!
//! A run that asks for ignored tests (`--ignored`, `--include-ignored`) is never cached: those tests read the
//! untracked corpora under `res/data` and `res/parity` (or wherever `THE_DATA` and `THE_PARITY` point), which no key
//! can cover, so every such run measures again.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use rayon::prelude::*;

use crate::error::{GuardError, io_at, spawn_of};

/// The most entries a cache folder keeps; the oldest go first.
const MAX_ENTRIES: usize = 4096;

/// A folder of keys of binaries that passed.
#[derive(Debug)]
pub struct Cache {
  /// The folder.
  dir: PathBuf,
}

impl Cache {
  /// Opens the cache in `dir`, creating the folder.
  ///
  /// # Errors
  ///
  /// [`GuardError::Io`] if the folder cannot be created.
  pub fn open(dir: &Path) -> Result<Self, GuardError> {
    std::fs::create_dir_all(dir).map_err(io_at(dir.display()))?;

    Ok(Self { dir: dir.to_path_buf() })
  }

  /// Whether a binary with this key already passed.
  #[must_use]
  pub fn contains(&self, key: &str) -> bool {
    self.dir.join(key).is_file()
  }

  /// Records that the binary called `label` passed under `key`, and drops the oldest entries past the bound.
  ///
  /// # Errors
  ///
  /// [`GuardError::Io`] if the entry cannot be written.
  pub fn store(&self, key: &str, label: &str) -> Result<(), GuardError> {
    let path = self.dir.join(key);

    std::fs::write(&path, label).map_err(io_at(path.display()))?;

    self.prune();

    Ok(())
  }

  /// Removes the oldest entries while there are more than [`MAX_ENTRIES`]; a failure to prune is not an error.
  fn prune(&self) {
    let Ok(listing) = std::fs::read_dir(&self.dir) else {
      return;
    };

    let mut entries: Vec<_> = listing
      .filter_map(Result::ok)
      .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
      .collect();

    if entries.len() <= MAX_ENTRIES {
      return;
    }

    entries.sort();

    for (_, path) in entries.iter().take(entries.len() - MAX_ENTRIES) {
      // A stale entry that cannot be removed only costs a little disk.
      drop(std::fs::remove_file(path));
    }
  }
}

/// The git-tracked files under `root`, as paths relative to it, sorted.
///
/// # Errors
///
/// [`GuardError::Spawn`] if git cannot start, [`GuardError::Cargo`] if `root` is not inside a repository.
pub fn tracked_files(root: &Path) -> Result<Vec<PathBuf>, GuardError> {
  let output = Command::new("git")
    .arg("-C")
    .arg(root)
    .args(["ls-files", "-z"])
    .output()
    .map_err(spawn_of("git ls-files"))?;

  if !output.status.success() {
    return Err(GuardError::Cargo(format!(
      "`git ls-files` failed in {}: the result cache needs a git repository",
      root.display()
    )));
  }

  let mut files: Vec<PathBuf> = output
    .stdout
    .split(|&byte| byte == 0)
    .filter(|name| !name.is_empty())
    .map(|name| PathBuf::from(String::from_utf8_lossy(name).into_owned()))
    .collect();

  files.sort();

  Ok(files)
}

/// What one tracked file contributes to the tree digest.
enum Content {
  /// A `.rs` file: only its name counts, since its bytes reach the key through the compiled code.
  Skipped,
  /// A file that is gone or unreadable.
  Missing,
  /// Its length and the hash of its bytes.
  Hashed(u64, blake3::Hash),
}

/// The hash of the tracked paths and of the contents of those that are not `.rs` files.
///
/// A tracked file that is gone or unreadable (a deleted file git still lists, a dangling link) is hashed as missing,
/// so its absence is part of the key too. The files are read in parallel and combined in index order, so the digest
/// does not depend on the thread count.
#[must_use]
pub fn tree_digest(root: &Path, files: &[PathBuf]) -> blake3::Hash {
  let contents: Vec<Content> = files
    .par_iter()
    .map(|file| {
      if file.extension().is_some_and(|extension| extension == "rs") {
        return Content::Skipped;
      }

      let mut hasher = blake3::Hasher::new();

      match File::open(root.join(file)).and_then(|mut handle| copy_into(&mut hasher, &mut handle)) {
        Ok(length) => Content::Hashed(length, hasher.finalize()),
        Err(_) => Content::Missing,
      }
    })
    .collect();

  let mut hasher = blake3::Hasher::new();

  for (file, content) in files.iter().zip(&contents) {
    let name = file.to_string_lossy();

    hasher.update(&(name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());

    match content {
      Content::Skipped => {}
      Content::Hashed(length, hash) => {
        hasher.update(&length.to_le_bytes());
        hasher.update(hash.as_bytes());
      }
      Content::Missing => {
        hasher.update(b"missing");
      }
    }
  }

  hasher.finalize()
}

/// `tree` combined with the bytes of the `.env` file at the top of `root`, or with its absence.
///
/// The file is git-ignored, yet it fills `THE_DATA`, `THE_STORE` and the like for every test that reads them.
#[must_use]
pub fn with_dotenv(root: &Path, tree: &blake3::Hash) -> blake3::Hash {
  let mut hasher = blake3::Hasher::new();

  hasher.update(tree.as_bytes());

  match File::open(root.join(".env")).and_then(|mut handle| copy_into(&mut hasher, &mut handle)) {
    Ok(length) => hasher.update(&length.to_le_bytes()),
    Err(_) => hasher.update(b"no .env"),
  };

  hasher.finalize()
}

/// Whether a run with these test-binary `arguments` includes tests that read data no cache key covers.
#[must_use]
pub fn reads_untracked_data(arguments: &[String]) -> bool {
  arguments
    .iter()
    .any(|argument| argument == "--ignored" || argument == "--include-ignored")
}

/// Streams `reader` into `hasher` and returns how many bytes it held.
fn copy_into(hasher: &mut blake3::Hasher, reader: &mut impl io::Read) -> io::Result<u64> {
  let mut buffer = vec![0_u8; 1 << 16];
  let mut length = 0_u64;

  loop {
    let read = reader.read(&mut buffer)?;

    if read == 0 {
      return Ok(length);
    }

    hasher.update(&buffer[..read]);

    length += read as u64;
  }
}

/// The hash of the bytes of `programs`, in the order given.
///
/// The files are read in parallel and combined in index order, so the digest does not depend on the thread count.
///
/// # Errors
///
/// [`GuardError::Io`] if a program cannot be read.
pub fn programs_digest(programs: &[PathBuf]) -> Result<blake3::Hash, GuardError> {
  let hashes = programs
    .par_iter()
    .map(|program| {
      let mut hasher = blake3::Hasher::new();
      let mut handle = File::open(program).map_err(io_at(program.display()))?;

      copy_into(&mut hasher, &mut handle).map_err(io_at(program.display()))?;

      Ok(hasher.finalize())
    })
    .collect::<Result<Vec<_>, GuardError>>()?;

  let mut combined = blake3::Hasher::new();

  for (program, hash) in programs.iter().zip(&hashes) {
    let name = program.to_string_lossy();

    combined.update(&(name.len() as u64).to_le_bytes());
    combined.update(name.as_bytes());
    combined.update(hash.as_bytes());
  }

  Ok(combined.finalize())
}

/// The environment variables a test can read that belong in the key, sorted by name.
///
/// Thread counts are left out: results do not depend on them, and a run at one thread proves it.
#[must_use]
pub fn relevant_environment(variables: impl IntoIterator<Item = (String, String)>) -> Vec<(String, String)> {
  let mut kept: Vec<_> = variables
    .into_iter()
    .filter(|(name, _)| {
      name.starts_with("THE_")
        || name.starts_with("PROPTEST_")
        || (name.starts_with("RUST_") && name != "RUST_TEST_THREADS")
    })
    .collect();

  kept.sort();

  kept
}

/// The key of the binary at `executable` run with `arguments` and `environment`, over a tree whose digest is `tree`
/// and a build whose other executables hash to `programs`.
///
/// # Errors
///
/// [`GuardError::Io`] if the executable cannot be read.
pub fn key(
  executable: &Path,
  programs: &blake3::Hash,
  arguments: &[String],
  environment: &[(String, String)],
  tree: &blake3::Hash,
) -> Result<String, GuardError> {
  let mut hasher = blake3::Hasher::new();

  let mut handle = File::open(executable).map_err(io_at(executable.display()))?;

  copy_into(&mut hasher, &mut handle).map_err(io_at(executable.display()))?;

  hasher.update(programs.as_bytes());

  // Each part is length-prefixed so that moving a byte from one to the next changes the key.
  for argument in arguments {
    hasher.update(b"arg");
    hasher.update(&(argument.len() as u64).to_le_bytes());
    hasher.update(argument.as_bytes());
  }

  for (name, value) in environment {
    hasher.update(b"env");
    hasher.update(&(name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());
    hasher.update(&(value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
  }

  hasher.update(tree.as_bytes());

  Ok(hasher.finalize().to_hex().to_string())
}

#[cfg(test)]
mod tests;
