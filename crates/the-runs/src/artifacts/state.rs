//! A state: the checkpoint unit, written from bytes already on the host and published prehashed.

use rayon::prelude::*;
use the_store::{Artifact, Determinism, Key, Outcome, Store, write_file};

use super::keys::{StatePart, state_recipe};
use super::{CARD, produce};
use crate::error::{RunsError, json};
use crate::segment::chain::Attempt;

/// Publishes a state of one attempt: `files` (relative path and bytes) and `card.json`.
///
/// `Outcome::Hit` means this attempt already wrote this unit and part (a seal while parked): it is returned as it
/// is and nothing is written. A state's key holds its attempt, so a publish never meets another attempt's state.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Json`] if the card does not serialise.
#[expect(
  clippy::too_many_arguments,
  reason = "each argument is one part of the state's key or content; a struct would only rename them"
)]
pub fn publish_state(
  store: &Store,
  run: &Key,
  unit: u64,
  attempt: &Attempt,
  part: StatePart,
  epoch: &str,
  files: Vec<(String, Vec<u8>)>,
  card: &serde_json::Value,
) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = state_recipe(run, unit, &attempt.id, part, epoch)?;
  let card = serde_json::to_vec_pretty(card).map_err(json(CARD))?;

  produce(store, &recipe, Determinism::Recipe, move |dir| {
    // Side by side on the caller's pool; each file makes its own folder, and the entries keep `files`' order.
    let mut entries = files
      .par_iter()
      .map(|(name, bytes)| write_file(dir, name, bytes))
      .collect::<Result<Vec<_>, _>>()?;

    entries.push(write_file(dir, CARD, &card)?);

    Ok(entries)
  })
}

#[cfg(test)]
mod tests;
