//! The check a worker makes before it starts a planned run: every input of the plan's bill is held here or on the
//! tier, and holds the content the plan's bill recorded.

use std::sync::Arc;

use rayon::prelude::*;
use the_runs::artifacts::{BILL, Bill, Naming, read_json};
use the_store::{Cancel, Key, Manifest, Store, StoreError};
use the_verdict::artifacts::text::TextProvider;
use the_view::View;

use super::MatrixError;
use crate::contrastive::{Inputs, planned_inputs};
use crate::error::TrainError;
use crate::plan::PlannedRun;

/// What the check found.
pub(super) enum Checked {
  /// The inputs are the plan's: the run may start on them.
  Ready(Box<Inputs>),
  /// An inexact input this store holds is not the plan's copy: the run is refused, and why.
  Refused(String),
}

/// Checks planned `run` against its bill, in `store` (with its tier, when the worker works through one).
///
/// Every line must be held here or on the tier; then this machine prepares the run's inputs from the plan's spec on
/// `view` (the plan's dataset on the run's tasks, asked for only then), and each input's content must equal what the
/// bill recorded and, where the tier holds the input, the tier's copy. An exact input that differs is the store's
/// [`StoreError::Nondeterministic`]; an inexact one (the text targets) means this store built its own copy before the
/// plan was published, and refuses the run.
///
/// # Errors
///
/// [`MatrixError::Missing`] naming the inputs neither side holds, the errors of `view`, [`MatrixError::KeyDiffers`]
/// when this machine computes another run key, [`StoreError::Nondeterministic`] for an exact input that differs, and
/// the errors of preparing the inputs.
pub(super) fn check(
  store: &Store,
  run: &PlannedRun,
  view: impl FnOnce() -> Result<Arc<View>, TrainError>,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Checked, TrainError> {
  let Some(artifact) = store.get(&run.bill)? else {
    return Err(
      MatrixError::Missing {
        run: run.key,
        missing: vec![run.bill],
      }
      .into(),
    );
  };
  let bill: Bill = read_json(&artifact, BILL)?;

  let local = store.without_tier();

  // Each line's local and tier manifests, read once, in parallel and collected in bill order: both the missing inputs
  // and the content check below are answered from them.
  let held: Vec<(Option<Manifest>, Option<Manifest>)> = bill
    .lines
    .par_iter()
    .map(|line| Ok((local.manifest(&line.key)?, store.tier_manifest(&line.key)?)))
    .collect::<Result<_, StoreError>>()?;
  let missing: Vec<Key> = bill
    .lines
    .iter()
    .zip(&held)
    .filter_map(|(line, (here, tiers))| (here.is_none() && tiers.is_none()).then_some(line.key))
    .collect();

  if !missing.is_empty() {
    return Err(MatrixError::Missing { run: run.key, missing }.into());
  }

  let inputs = planned_inputs(store, &run.spec, view()?, provider, cancel)?;

  if inputs.key != run.key {
    return Err(
      MatrixError::KeyDiffers {
        name: run.name.clone(),
        planned: run.key,
        computed: inputs.key,
      }
      .into(),
    );
  }

  // In bill order: the first input that differs is the one named.
  for ((planned, ours), (here, tiers)) in bill.lines.iter().zip(&inputs.bill.reads).zip(&held) {
    let content = |manifest: &Manifest| {
      ours
        .group
        .as_deref()
        .map_or(manifest.output, |prefix| manifest.group_hash(prefix))
    };
    let tiers = tiers.as_ref().map(content);
    let here = here.as_ref().map(content);

    // The tier's copy is the plan's where the tier holds one: the first published copy wins.
    let theirs = tiers.unwrap_or(planned.content);
    let mine = here.unwrap_or(ours.content);

    if planned.key == ours.key && mine == theirs && ours.content == theirs {
      continue;
    }

    return match planned.named {
      Naming::Key => Ok(Checked::Refused(format!(
        "run {}: this store's copy of the {} input {} holds {mine}, the plan's holds {theirs}; this store built its \
         own before the plan was published. Continue with a store that lacks that copy, so the plan's is fetched \
         from the tier",
        run.name, ours.role, planned.key
      ))),
      Naming::Content => Err(
        StoreError::Nondeterministic {
          key: planned.key,
          local: mine,
          remote: theirs,
        }
        .into(),
      ),
    };
  }

  Ok(Checked::Ready(Box::new(inputs)))
}
