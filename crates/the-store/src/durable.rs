//! Flushing to stable storage: a staging directory before it is renamed into place, and a directory after a rename
//! into it.

use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::error::{StoreError, io};

// Order matters only between this call and the rename that follows it: nothing in a staging directory is visible
// until the rename, so its files, its manifest and its directories are flushed together in one parallel step. On
// macOS `sync_all` is `F_FULLFSYNC`, a flush of the whole device and by far the slowest step of a small publication;
// flushes issued at the same time share one device flush, while each sequential step pays it again. The directories
// are flushed too, so the names the files are reached by survive with them.
/// Flushes the files of a staging directory to stable storage, with their directories, all in parallel.
///
/// `paths` are the files to flush (the artifact's files and its manifest), relative to `dir` and `/`-separated.
/// Every directory between a file and `dir` is flushed too, and so is `dir` itself.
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

/// Flushes a directory's entries (a rename into it, say) to stable storage, so they survive a power loss.
///
/// Does nothing where directories cannot be opened (off Unix).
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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn sync_staging_flushes_nested_files_and_names_the_missing_one() -> TestResult {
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

  #[cfg(unix)]
  #[test]
  fn syncing_a_missing_directory_is_an_error() {
    let dir = tempfile::tempdir().map(|dir| dir.path().join("absent"));
    assert!(dir.is_ok_and(|dir| matches!(sync_dir(&dir), Err(StoreError::Io { .. }))));
  }
}
