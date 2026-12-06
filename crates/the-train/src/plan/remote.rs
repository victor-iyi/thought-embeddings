//! A plan on the store's tier: the plan and its bills pushed while the tier is asked which inputs it lacks; those are
//! listed with their sizes, and uploaded when asked.

use std::collections::BTreeSet;

use rayon::prelude::*;
use the_store::io::Lane;
use the_store::{Cancel, Key, Store, StoreError};

use crate::error::TrainError;

/// Pushes the plan and its bills to the store's tier, and lists the inputs the tier lacks with their sizes, uploading
/// them when `push_inputs` is set. The inputs are `reads`, every fold's bill lines, and the dataset's index `index`: a
/// worker on another machine opens the dataset by it. So are the artifacts the text targets `texts` are keyed on by
/// content ([`keyed_on`]).
///
/// Each of the two tier waits runs beside a push. The tier's manifests of the inputs ([`Store::tier_manifests`], a
/// whole-store call) are asked on the store's call lane while this thread pushes the plan and its bills
/// ([`Store::push_many`], which spreads its uploads over that lane); the local sizes of the absent inputs are read on
/// the leaf lane while this thread pushes those inputs. Both lane jobs are started through [`the_io::blocking`] and
/// waited for with [`the_io::block_on`], so a cancel ends either wait and no worker of the compute pool waits on a
/// lane. [`plan`](super::plan) shows it from the outside, and the unit test
/// `a_remote_plan_lists_and_pushes_what_the_tier_lacks` on a folder tier.
///
/// # Errors
///
/// The store's errors: a push's first, then a lookup's, each the lowest key's that failed. [`TrainError::Cancelled`]
/// when `cancel` fires during a wait, and [`TrainError::Io`] when the caller is a thread that may not block on the
/// runtime (a rayon worker, a runtime thread).
pub(super) fn remote(
  store: &Store,
  (plan, index): (Key, Key),
  bills: impl IntoIterator<Item = Key>,
  (reads, texts): (Vec<Key>, &[Key]),
  (push_inputs, cancel): (bool, &Cancel),
) -> Result<Vec<(Key, u64)>, TrainError> {
  // The plan first, then each bill once, in plan order: runs of one fold share theirs.
  let mut seen = BTreeSet::from([plan]);
  let mut uploads = vec![plan];

  uploads.extend(bills.into_iter().filter(|bill| seen.insert(*bill)));

  let mut inputs = reads;
  inputs.push(index);
  inputs.extend(keyed_on(store, texts)?);
  inputs.sort_unstable();
  inputs.dedup();

  // The two touch other keys (a bill is no run's input), so neither waits for the other. The lookup starts on the
  // call lane at once; the pushes stay on this thread, so their uploads have that lane's threads to spread over.
  let lookup = the_io::blocking(Lane::Call, cancel, {
    let store = store.clone();

    move |cancel| {
      let found = store.tier_manifests(&inputs, cancel);

      (inputs, found)
    }
  });
  let pushed = store.push_many(&uploads, cancel);
  let (inputs, found) = the_io::block_on(lookup, cancel)??;

  pushed?;

  let absent: Vec<Key> = inputs
    .into_iter()
    .zip(found?)
    .filter_map(|(key, found)| found.is_none().then_some(key))
    .collect();

  // One local manifest read per absent input, on the leaf lane (a manifest read takes no key lock) and collected in
  // key order, while this thread pushes them. The tier lacks each of them, so only the local copy is asked.
  let sizes = the_io::blocking(Lane::Leaf, cancel, {
    let (store, absent) = (store.without_tier(), absent.clone());

    move |_| {
      absent
        .par_iter()
        .map(|key| Ok((*key, store.manifest(key)?.map_or(0, |manifest| manifest.total_bytes()))))
        .collect::<Result<Vec<(Key, u64)>, StoreError>>()
    }
  });
  let pushed = if push_inputs {
    store.push_many(&absent, cancel)
  } else {
    Ok(Vec::new())
  };
  let missing = the_io::block_on(sizes, cancel)??;

  pushed?;

  Ok(missing?)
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
