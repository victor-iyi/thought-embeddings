//! A state published the way a run's lifecycle publishes one, for a benchmark that needs one without a run.

use the::runs::artifacts::{StatePart, publish_state};
use the::runs::segment::chain::Attempt;
use the::runs::testing::EPOCH;
use the::store::{Artifact, Key, Store};

use crate::error::BenchError;

/// Publishes `files` in `store` as the `part` state at `unit` of the first attempt of `run`.
///
/// # Errors
///
/// [`BenchError::Other`] when the store refuses the state.
pub(crate) fn publish(
  store: &Store,
  run: &Key,
  unit: u64,
  part: StatePart,
  files: Vec<(String, Vec<u8>)>,
) -> Result<Artifact, BenchError> {
  let attempt = Attempt {
    number: 1,
    id: "0000000000000001".to_owned(),
    restored: None,
  };
  let card = serde_json::json!({ "bench": "state" });

  let (state, _) = publish_state(store, run, unit, &attempt, part, EPOCH, files, &card).map_err(BenchError::other)?;

  Ok(state)
}
