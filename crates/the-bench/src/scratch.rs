//! Scratch space: the folders and stores a benchmark writes into, removed when it is done.
//!
//! Scratch lives under the real store's `tmp/`, so a benchmark measures the disk the store is on. Every scratch
//! folder's name starts with [`SCRATCH_PREFIX`]. The store's sweep of interrupted work leaves such a folder alone for
//! a day, so a running benchmark keeps its files, and a benchmark that was killed is still cleaned up later.

use std::path::{Path, PathBuf};

use the::store::Store;

use crate::error::{BenchError, io};

/// How the name of every scratch folder starts.
pub const SCRATCH_PREFIX: &str = "bench-scratch-";

/// Where scratch folders are made: one parent folder, or nowhere.
///
/// A set-up closure that makes a fresh folder or store for every iteration takes this from
/// [`Bencher::scratch`](crate::Bencher::scratch) first, since the bencher itself is busy measuring by then.
#[derive(Clone, Debug)]
pub struct Scratch {
  /// The folder scratch folders are made in; `None` outside a workspace and without a store.
  parent: Option<PathBuf>,
}

impl Scratch {
  /// Scratch under `parent`, which is created when first needed.
  pub(crate) fn under(parent: Option<PathBuf>) -> Self {
    Self { parent }
  }

  /// A fresh, empty folder, removed when dropped. It is on the same disk as the store.
  ///
  /// # Errors
  ///
  /// [`BenchError::NoScratch`] outside a workspace and without `THE_STORE`, and [`BenchError::Io`] if the folder
  /// cannot be made.
  pub fn dir(&self) -> Result<tempfile::TempDir, BenchError> {
    let parent = self.parent.as_deref().ok_or(BenchError::NoScratch)?;
    std::fs::create_dir_all(parent).map_err(io(parent))?;

    tempfile::Builder::new()
      .prefix(SCRATCH_PREFIX)
      .tempdir_in(parent)
      .map_err(io(parent))
  }

  /// The folder a run with no store keeps the compute runtime's tuning state in, beside the scratch folders. Its name
  /// carries [`SCRATCH_PREFIX`]: what it holds is scratch, which the store's sweep of `tmp/` may remove.
  ///
  /// # Errors
  ///
  /// [`BenchError::NoScratch`] outside a workspace and without `THE_STORE`.
  pub(crate) fn tuning(&self) -> Result<PathBuf, BenchError> {
    let parent = self.parent.as_deref().ok_or(BenchError::NoScratch)?;

    Ok(parent.join(format!("{SCRATCH_PREFIX}compute")))
  }

  /// A fresh, empty store, removed when dropped. It is on the same disk as the real store.
  ///
  /// # Errors
  ///
  /// As [`Scratch::dir`], and [`BenchError::Store`] if the store cannot be opened.
  pub fn store(&self) -> Result<ScratchStore, BenchError> {
    let dir = self.dir()?;
    let store = Store::open(dir.path())?;

    Ok(ScratchStore { store, dir })
  }
}

/// A store of its own for one benchmark: empty when made, removed with everything in it when dropped.
///
/// It dereferences to [`Store`], so every store method is called on it directly. Nothing published here reaches the
/// real store, and a remote tier is never attached.
#[derive(Debug)]
pub struct ScratchStore {
  /// The store, rooted in `dir`.
  store: Store,
  /// The folder, removed on drop.
  dir: tempfile::TempDir,
}

impl ScratchStore {
  /// The store's root folder.
  #[must_use]
  pub fn path(&self) -> &Path {
    self.dir.path()
  }
}

impl std::ops::Deref for ScratchStore {
  type Target = Store;

  fn deref(&self) -> &Store {
    &self.store
  }
}

#[cfg(test)]
mod tests {
  use the::store::{Determinism, Recipe};

  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn scratch_folders_are_named_for_the_sweep_to_spare_and_removed_on_drop() -> TestResult {
    let root = crate::testing::scratch()?;
    let real = Store::open(root.path())?;
    let scratch = Scratch::under(Some(real.root().join("tmp")));

    let dir = scratch.dir()?;

    let name = dir
      .path()
      .file_name()
      .and_then(|name| name.to_str())
      .unwrap_or_default();

    assert!(name.starts_with(SCRATCH_PREFIX), "{name}");
    assert_eq!(dir.path().parent(), Some(real.root().join("tmp").as_path()));

    assert_eq!(real.sweep_staging()?, 0, "a running benchmark keeps its scratch folder");
    assert!(dir.path().is_dir());

    let path = dir.path().to_path_buf();
    drop(dir);

    assert!(!path.exists());

    Ok(())
  }

  #[test]
  fn a_scratch_store_is_a_working_store_that_leaves_nothing_behind() -> TestResult {
    let root = crate::testing::scratch()?;
    let scratch = Scratch::under(Some(root.path().join("made/on/demand")));

    let store = scratch.store()?;
    let recipe = Recipe::new("bench.test", the::store::producer!("the-bench/test", 1));

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      std::fs::write(dir.join("payload.bin"), b"scratch")?;

      Ok(())
    })?;

    assert!(artifact.dir.starts_with(store.path()));
    assert_eq!(store.status()?.artifacts, 1);

    let path = store.path().to_path_buf();
    drop(store);

    assert!(!path.exists());

    Ok(())
  }

  #[test]
  fn without_a_parent_folder_scratch_is_refused_rather_than_put_in_the_system_temp_folder() {
    let scratch = Scratch::under(None);

    assert!(matches!(scratch.dir(), Err(BenchError::NoScratch)));
    assert!(matches!(scratch.store(), Err(BenchError::NoScratch)));
  }
}
