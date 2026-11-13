//! What the tests share beside the adapters: a fresh source folder with its store, and a reference digest.

use std::fs;
use std::path::{Path, PathBuf};

use the_ingest::testing::CheckedDemo;
use the_store::Store;

/// A source folder holding `files` (name and text) and an empty reference folder, in a fresh temporary directory,
/// with its store. Returns the directory (dropping it removes everything), the two folders and the store.
pub(super) fn workspace(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf, PathBuf, Store) {
  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  let references = work.path().join("references");
  fs::create_dir_all(&root).unwrap();
  fs::create_dir_all(&references).unwrap();

  for (name, text) in files {
    fs::write(root.join(name), text).unwrap();
  }

  let store = Store::open(work.path().join("store")).unwrap();

  (work, root, references, store)
}

/// Writes the reference digest of unit `<stem>.csv` as an independent reader of a file holding `text` would.
pub(super) fn reference(references: &Path, stem: &str, text: &str) {
  fs::write(references.join(format!("{stem}.json")), CheckedDemo::reference(text)).unwrap();
}
