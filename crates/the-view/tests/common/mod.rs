//! Helpers shared by the view tests: scratch stores of synthetic datasets, the small cohort, one store shared by the
//! tests that only read, work run on a pool of a given size, every view artifact's content hash, and a deadline for
//! work that could hang.
//!
//! Each test binary declares this module `pub`, so a helper that binary leaves unused is not dead code there.

use std::error::Error;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use the_ir::IrError;
use the_store::{Key, Store};

/// What a test returns.
pub type TestResult = Result<(), Box<dyn Error>>;

/// A store and the temporary directory that holds it; the directory is removed when this is dropped.
pub type Scratch = (tempfile::TempDir, Store);

/// A synthetic dataset of `the_view::testing`: a function that builds and pins it under an id.
pub type Fixture = fn(&Store, &str) -> Result<Key, IrError>;

/// One artifact a view made, as (kind, key, content hash).
pub type Output = (String, Key, Key);

/// A store in a fresh directory, with each of `datasets` built and pinned under its id.
///
/// # Errors
///
/// If the directory or the store cannot be made, or a dataset cannot be built.
pub fn scratch(datasets: &[(&str, Fixture)]) -> Result<Scratch, Box<dyn Error>> {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;

  for (id, build) in datasets {
    build(&store, id)?;
  }

  Ok((root, store))
}

/// A [`CohortSize::SMALL`](the_view::testing::CohortSize::SMALL) cohort: four subjects reading, foldable, with several
/// fixations per word.
///
/// # Errors
///
/// [`IrError`] if the dataset cannot be built.
pub fn small_cohort(store: &Store, id: &str) -> Result<Key, IrError> {
  the_view::testing::cohort(store, id, the_view::testing::CohortSize::SMALL)
}

/// The store of `datasets` that the tests of one binary share when they only read what views hold. The first test to
/// ask builds it, it is kept while any test holds it, and it is removed with the last.
///
/// Every caller in a binary passes the same `datasets`. A test that counts artifacts, asserts an outcome or builds
/// more datasets takes a [`scratch`] store of its own.
///
/// # Errors
///
/// As [`scratch`].
pub fn shared(datasets: &[(&str, Fixture)]) -> Result<Arc<Scratch>, Box<dyn Error>> {
  // Weak, so the directory goes with the last test: a static that owned it would never be dropped, and every run
  // would leave a store behind.
  static SHARED: Mutex<Weak<Scratch>> = Mutex::new(Weak::new());

  let mut held = SHARED.lock().unwrap_or_else(PoisonError::into_inner);

  if let Some(found) = held.upgrade() {
    return Ok(found);
  }

  let built = Arc::new(scratch(datasets)?);
  *held = Arc::downgrade(&built);

  Ok(built)
}

/// Runs `work` on a pool of `threads` threads and returns what it returns.
///
/// # Errors
///
/// If the pool cannot be built.
pub fn on_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T, Box<dyn Error>> {
  let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

  Ok(pool.install(work))
}

/// Every artifact the views made in `store`, sorted: what must be the same on one thread as on every core.
///
/// # Errors
///
/// If the store cannot be listed.
pub fn view_outputs(store: &Store) -> Result<Vec<Output>, Box<dyn Error>> {
  let mut outputs: Vec<Output> = store
    .list()?
    .into_iter()
    .filter(|manifest| manifest.recipe.kind.starts_with("view."))
    .map(|manifest| (manifest.recipe.kind, manifest.key, manifest.output))
    .collect();

  outputs.sort();

  Ok(outputs)
}

/// Runs `work` on a thread of its own and fails if it has not finished within `limit`, so work that hangs fails
/// the test instead of stopping the run.
///
/// # Errors
///
/// `work`'s error, or a timeout once `limit` has passed.
pub fn within(limit: Duration, work: impl FnOnce() -> Result<(), String> + Send + 'static) -> TestResult {
  let (sender, receiver) = std::sync::mpsc::channel();

  std::thread::spawn(move || {
    let _ = sender.send(work());
  });

  let outcome = receiver
    .recv_timeout(limit)
    .map_err(|_| "hung: a lock held across parallel work")?;

  Ok(outcome?)
}
