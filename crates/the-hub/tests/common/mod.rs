//! What the-hub's test binaries share: the result type and a store in a fresh folder.

use the_store::Store;

/// What every test returns.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A store in a fresh temporary folder; the folder goes when the pair is dropped.
///
/// # Errors
///
/// When the folder or the store cannot be made.
pub fn scratch_store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;

  Ok((root, store))
}
