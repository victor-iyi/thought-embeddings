//! A folder for files on their way into the store (what `pin` downloads to read, what `add` copies before it
//! publishes), inside the store's downloads area, removed when it goes out of scope.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use the_store::Store;

use crate::HubError;

/// Makes the names of scratch folders differ within one process.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh folder in `store`'s downloads area, deleted on drop. Nothing in it is an artifact.
pub(crate) struct Scratch(PathBuf);

impl Scratch {
  /// Creates the folder.
  pub(crate) fn new(store: &Store) -> Result<Self, HubError> {
    let path = store.local(the_store::areas::DOWNLOADS)?.join(format!(
      "scratch-{}-{}",
      std::process::id(),
      COUNTER.fetch_add(1, Ordering::Relaxed)
    ));

    std::fs::create_dir_all(&path).map_err(|source| HubError::io(&path, source))?;

    Ok(Self(path))
  }

  /// The folder.
  pub(crate) fn path(&self) -> &Path {
    &self.0
  }
}

impl Drop for Scratch {
  fn drop(&mut self) {
    // A folder that cannot be removed is left in the downloads area, which a prune ages out.
    let _ = std::fs::remove_dir_all(&self.0);
  }
}

#[cfg(test)]
mod tests {
  use the_store::Store;

  use super::Scratch;

  #[test]
  fn a_scratch_folder_is_removed_when_it_is_dropped() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let scratch = Scratch::new(&store)?;
    let path = scratch.path().to_path_buf();

    assert!(path.starts_with(root.path()), "inside the store's root");

    std::fs::create_dir_all(path.join("nested"))?;
    std::fs::write(path.join("nested/file"), "x")?;

    assert!(path.is_dir());

    drop(scratch);

    assert!(!path.exists());

    Ok(())
  }
}
