//! What this crate's unit tests share.

use the_store::Cancel;

/// What a unit test returns, so a set-up failure surfaces through `?`.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A pool of `threads` threads, for a test whose result must not depend on how many there are.
pub(crate) fn pool(threads: usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
  rayon::ThreadPoolBuilder::new().num_threads(threads).build()
}

/// A cancellation flag that has already fired.
pub(crate) fn fired() -> Cancel {
  let cancel = Cancel::new();
  cancel.cancel();

  cancel
}
