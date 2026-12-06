//! A finished run's record on the tier: pushed again by the worker when the run's uploader left it behind, since a
//! record that never reaches the tier makes every other machine train the run again.

use std::time::Duration;

use the_compute::NUMERICS_EPOCH;
use the_runs::segment::chain::{self, Sides};
use the_store::{Key, Pushed, Store};

use crate::error::TrainError;

/// Tries a worker makes to put a finished run's record on the tier.
const PUSH_TRIES: u32 = 3;

/// The pause after a failed try; each later one waits twice as long.
const PUSH_PAUSE: Duration = Duration::from_millis(250);

/// Whether `run`'s record is on `store`'s tier once this returns: when it is not, its local segments the tier lacks
/// are pushed in chain order, then the record, up to [`PUSH_TRIES`] times. A failure is logged, never raised.
pub(super) fn settle(store: &Store, run: &Key) -> bool {
  let mut pause = PUSH_PAUSE;

  for tried in 1..=PUSH_TRIES {
    match push(store, run) {
      Ok(on_tier) => return on_tier,
      Err(error) => {
        tracing::warn!(
          %run,
          tried,
          error = %the_store::WithCauses(&error),
          "the finished run's record did not reach the tier"
        );
      }
    }

    if tried < PUSH_TRIES {
      std::thread::sleep(pause);
      pause *= 2;
    }
  }

  false
}

/// One try: `true` when the tier holds a record of `run` afterwards, `false` when one of this store's segments lost
/// to another worker's copy (the tier's chain is not this store's, so its record is not pushed).
///
/// # Errors
///
/// The store's errors and those of reading the chain: an upload that failed.
fn push(store: &Store, run: &Key) -> Result<bool, TrainError> {
  if store.tier_manifest(run)?.is_some() {
    return Ok(true);
  }

  // Segments before the record, in chain order, as the uploader pushes them: the tier never holds a link without
  // those before it.
  let chain = chain::read(store, run, NUMERICS_EPOCH, Sides::LocalAndTier)?;

  for segment in &chain.unpushed {
    if let Pushed::Differs { .. } = store.push_one(segment)? {
      return Ok(false);
    }
  }

  // `Differs` on the record: another worker finished the run first, and the tier holds its record.
  Ok(!matches!(store.push_one(run)?, Pushed::NoTier))
}
