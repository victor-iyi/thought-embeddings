//! [`View::prefetch`]: the recordings a cold build reads, fetched from the tier before any build starts.

use the_store::{Cancel, Key};

use crate::error::ViewError;
use crate::view::View;

impl View {
  // A build opens its recordings inside parallel loops, where each fetch from a slow tier would hold a core while it
  // waits. Fetched first, from the caller's thread, every later open is local.
  /// Fetches every recording a cold build of this view reads that the local store lacks, in index order.
  ///
  /// One row per recording of the dataset's index, in index order: `true` when a local copy exists after the call. A
  /// recording the local store already holds asks the tier nothing; without a tier nothing is asked at all, and each
  /// row says whether the local store holds that recording. It opens nothing: a build opens what it reads.
  ///
  /// # Errors
  ///
  /// [`ViewError::Cancelled`] once `cancel` fires, and [`ViewError::Store`] with the error of the lowest-index
  /// recording whose fetch failed.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_store::Cancel;
  /// use the_view::{View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// // Without a tier, each row says the recording is local.
  /// let view = View::open(&store, "trials")?;
  /// assert_eq!(view.prefetch(&Cancel::new())?, [true, true, true]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn prefetch(&self, cancel: &Cancel) -> Result<Vec<bool>, ViewError> {
    cancel.check()?;

    let recordings = &self.dataset().index().recordings;
    let store = self.store();

    let keys: Vec<Key> = self
      .build_positions()
      .map(|position| recordings[position].key)
      .collect();

    let mut rows: Vec<bool> = keys.iter().map(|key| store.contains(key)).collect();

    if !store.has_remote() {
      return Ok(rows);
    }

    // Rows of `keys` the local store lacks, rising: the tier is asked for these alone, and answers in their order.
    let absent: Vec<usize> = (0..rows.len()).filter(|&row| !rows[row]).collect();

    if absent.is_empty() {
      return Ok(rows);
    }

    let wanted: Vec<Key> = absent.iter().map(|&row| keys[row]).collect();
    let fetched = store.prefetch(&wanted, cancel)?;

    for (row, held) in absent.into_iter().zip(fetched) {
      rows[row] = held;
    }

    Ok(rows)
  }
}
