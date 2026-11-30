//! Each fold's inputs prepared once for every spec that reads them, folds side by side: the bill they make, published,
//! and each spec's key, in spec order.

use rayon::prelude::*;
use the_runs::artifacts::publish_inputs;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};

use crate::catalog::Protocol;
use crate::contrastive::{Inputs, Text, prepare};
use crate::error::TrainError;
use crate::keys::{InputsBill, RunSpec};
use crate::parts::{FitPart, TextPart, ViewPart};

// Arms x seeds read a handful of folds, and each fold being made holds its frame and its fit in memory.
/// Folds whose inputs are made at once, at the most.
const FOLDS_AT_ONCE: usize = 4;

/// What decides a run's text targets: its dataset, its tasks, its text encoder and the level of text it embeds.
type TextAsk = (String, Vec<String>, String, TextLevel);

// Every part of a spec that its inputs (the view, the fold's frame, the fit, the text targets) are made from, and
// nothing that only its key reads: the arm's model, loss, optimiser and budget, the experiment and the seed. Two specs
// equal here read the same inputs, so they share one bill.
/// The inputs a spec reads, as the spec names them.
///
/// The unit test `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` plans the seeds of three folds
/// and finds one bill per fold.
#[derive(PartialEq)]
struct FoldAsk<'s> {
  /// The dataset.
  dataset: &'s str,
  /// Its tasks, sorted.
  tasks: &'s [String],
  /// The protocol and its split seed.
  protocol: &'s Protocol,
  /// The view slot: the epochs, the unit, the reference and the rate.
  view: &'s ViewPart,
  /// The fit slot.
  fit: &'s FitPart,
  /// The text slot.
  text: &'s TextPart,
  /// The held-out subject.
  held_out: &'s str,
  /// The training subjects that validate.
  validation: &'s [String],
}

impl<'s> FoldAsk<'s> {
  /// The inputs `spec` reads; [`primed`] groups the specs by it, as the unit test
  /// `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` shows.
  fn of(spec: &'s RunSpec) -> Self {
    Self {
      dataset: &spec.dataset,
      tasks: &spec.tasks,
      protocol: &spec.protocol,
      view: &spec.recipe.view,
      fit: &spec.recipe.fit,
      text: &spec.recipe.text,
      held_out: &spec.held_out,
      validation: &spec.validation,
    }
  }
}

/// One fold's inputs, made: the bill they make and the published bill's key; [`primed`] makes one per fold, as the
/// unit test `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` shows.
struct Made {
  /// The bill.
  bill: InputsBill,
  /// The published `train.inputs` artifact's key.
  published: Key,
}

impl Made {
  /// The bill of `inputs`, published; the unit test `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec`
  /// checks its key against a bill published spec by spec.
  ///
  /// # Errors
  ///
  /// The store's errors.
  fn of(store: &Store, inputs: Inputs) -> Result<Self, TrainError> {
    let (published, _) = publish_inputs(&store.without_tier(), &inputs.bill.lines())?;

    Ok(Self {
      bill: inputs.bill,
      published: published.manifest.key,
    })
  }
}

/// One spec's inputs, as its plan names them: what [`plan`](super::plan) puts in each
/// [`PlannedRun`](super::PlannedRun), as the unit test
/// `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` shows.
pub(super) struct Primed {
  /// The bill of inputs.
  pub(super) bill: InputsBill,
  /// The published bill's key.
  pub(super) published: Key,
  /// The run's key.
  pub(super) key: Key,
}

/// Every spec's inputs built or found, each fold's once, with the bill and key each spec makes, in spec order.
///
/// The first fold of each text ask resolves its targets through `provider`, one after another (a resolve may open a
/// device); every other fold reads the handle that resolve gave, and up to [`FOLDS_AT_ONCE`] of them are made side by
/// side. Every value is a store artifact or a function of one, so the result is the same at any thread count, as the
/// unit test `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` checks; [`plan`](super::plan) shows it
/// from the outside.
///
/// # Errors
///
/// [`TrainError::Cancelled`] once `cancel` is set, and the errors of preparing the inputs and of the store; of two
/// folds that fail, a resolving one's error comes first, then the lower fold's.
pub(super) fn primed(
  store: &Store,
  specs: &[RunSpec],
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Vec<Primed>, TrainError> {
  // Each fold, by the first spec that reads it; a plan holds a handful, so a list is the map.
  let mut folds: Vec<(FoldAsk<'_>, usize)> = Vec::new();
  let mut fold_of = Vec::with_capacity(specs.len());

  for (index, spec) in specs.iter().enumerate() {
    let ask = FoldAsk::of(spec);
    let fold = if let Some(fold) = folds.iter().position(|(held, _)| *held == ask) {
      fold
    } else {
      folds.push((ask, index));
      folds.len() - 1
    };

    fold_of.push(fold);
  }

  // The provider resolves each text ask once, on the first fold that asks it; the later folds check the store's copy
  // against that handle.
  let mut handles: Vec<(TextAsk, TextHandle)> = Vec::new();
  let mut made: Vec<(usize, Made)> = Vec::with_capacity(folds.len());
  let mut later: Vec<(usize, usize)> = Vec::new();

  for (fold, &(_, first)) in folds.iter().enumerate() {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let spec = &specs[first];
    let ask = text_ask(spec);

    if let Some(handle) = handles.iter().position(|(held, _)| *held == ask) {
      later.push((fold, handle));
      continue;
    }

    let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;
    handles.push((ask, inputs.text.clone()));
    made.push((fold, Made::of(store, inputs)?));
  }

  for window in later.chunks(FOLDS_AT_ONCE) {
    let rows: Vec<Result<Made, TrainError>> = window
      .par_iter()
      .map(|&(fold, handle)| {
        cancel.check().map_err(|_| TrainError::Cancelled)?;

        let inputs = prepare(store, &specs[folds[fold].1], Text::Handle(&handles[handle].1), cancel)?;

        Made::of(store, inputs)
      })
      .collect();

    for (&(fold, _), row) in window.iter().zip(rows) {
      made.push((fold, row?));
    }
  }

  // One entry per fold, in fold order.
  made.sort_unstable_by_key(|(fold, _)| *fold);

  specs
    .iter()
    .zip(fold_of)
    .map(|(spec, fold)| {
      let Made { bill, published } = &made[fold].1;

      Ok(Primed {
        key: spec.key(bill)?,
        bill: bill.clone(),
        published: *published,
      })
    })
    .collect()
}

/// The text ask of `spec`: what its provider resolves, once per plan for every fold that asks it; the unit test
/// `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` plans folds that share one.
fn text_ask(spec: &RunSpec) -> TextAsk {
  (
    spec.dataset.clone(),
    spec.tasks.clone(),
    spec.recipe.text.model().to_owned(),
    spec.recipe.text_level(),
  )
}
