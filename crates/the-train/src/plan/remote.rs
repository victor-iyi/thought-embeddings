//! A plan on the store's tier: the plan and its bills pushed while the tier is asked which inputs it lacks; those are
//! listed with their sizes, and uploaded when asked.

use std::collections::BTreeSet;

use rayon::prelude::*;
use the_store::{Cancel, Key, Store};

use super::PlannedRun;
use crate::error::TrainError;

/// Pushes the plan and its bills to the store's tier, and lists the inputs the tier lacks with their sizes, uploading
/// them when `push_inputs` is set. The dataset's index `index` is one of them: a worker on another machine opens the
/// dataset by it. So are the artifacts the text targets `texts` are keyed on by content ([`keyed_on`]).
///
/// The pushes and the tier's manifests of the inputs are asked side by side, each through the store's batch call
/// ([`Store::push_many`], [`Store::tier_manifests`]), which bounds what is in flight and answers in key order;
/// [`plan`](super::plan) shows it from the outside, and the unit test
/// `a_remote_plan_lists_and_pushes_what_the_tier_lacks` on a folder tier.
///
/// # Errors
///
/// The store's errors: a push's first, then a lookup's, each the lowest key's that failed.
pub(super) fn remote(
  store: &Store,
  plan: Key,
  index: Key,
  runs: &[(PlannedRun, Vec<Key>)],
  texts: &[Key],
  (push_inputs, cancel): (bool, &Cancel),
) -> Result<Vec<(Key, u64)>, TrainError> {
  // The plan first, then each bill once, in plan order: runs of one fold share theirs.
  let mut uploads = vec![plan];

  for (run, _) in runs {
    if !uploads.contains(&run.bill) {
      uploads.push(run.bill);
    }
  }

  let mut inputs: Vec<Key> = runs.iter().flat_map(|(_, inputs)| inputs.iter().copied()).collect();
  inputs.push(index);
  inputs.extend(keyed_on(store, texts)?);
  inputs.sort_unstable();
  inputs.dedup();

  // The two touch other keys (a bill is no run's input), so neither waits for the other.
  let (pushed, found) = rayon::join(
    || store.push_many(&uploads, cancel),
    || store.tier_manifests(&inputs, cancel),
  );
  pushed?;

  let absent: Vec<Key> = inputs
    .into_iter()
    .zip(found?)
    .filter_map(|(key, found)| found.is_none().then_some(key))
    .collect();

  // One local manifest read per absent input, collected in key order.
  let missing = absent
    .par_iter()
    .map(|key| Ok((*key, store.manifest(key)?.map_or(0, |manifest| manifest.total_bytes()))))
    .collect::<Result<Vec<(Key, u64)>, TrainError>>()?;

  if push_inputs {
    store.push_many(&absent, cancel)?;
  }

  Ok(missing)
}

// A text provider keys its targets on the content of the token ids they were computed from, so a worker that is to
// find the targets on the tier must find those ids there too; with both at hand it never needs the encoder's files.
// The model's files are named by key, not by content, so they are never among these.
/// The local artifacts the recipes of `texts` name by their content rather than by their key: the token ids the text
/// targets were computed from.
///
/// One pass over the local manifests, made only when there are text targets.
///
/// # Errors
///
/// The store's errors.
fn keyed_on(store: &Store, texts: &[Key]) -> Result<Vec<Key>, TrainError> {
  let local = store.without_tier();
  let mut contents = BTreeSet::new();

  for key in texts {
    if let Some(manifest) = local.manifest(key)? {
      contents.extend(manifest.recipe.inputs.iter().copied());
    }
  }

  if contents.is_empty() {
    return Ok(Vec::new());
  }

  let (manifests, _) = local.scan()?;

  Ok(
    manifests
      .into_iter()
      .filter(|manifest| contents.contains(&manifest.output) && !contents.contains(&manifest.key))
      .map(|manifest| manifest.key)
      .collect(),
  )
}
