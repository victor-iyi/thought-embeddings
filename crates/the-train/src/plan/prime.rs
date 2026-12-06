//! Each fold's inputs prepared once for every spec that reads them, folds side by side: the bill they make, published,
//! and each spec's key, in spec order.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::prelude::*;
use the_runs::artifacts::publish_inputs;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
use the_view::View;

use crate::catalog::Protocol;
use crate::contrastive::{Inputs, Text, on_tasks, prepare, resolve};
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
pub(super) struct Made {
  /// The bill.
  pub(super) bill: InputsBill,
  /// The published `train.inputs` artifact's key.
  pub(super) published: Key,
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
  /// The published bill's key.
  pub(super) published: Key,
  /// The run's key.
  pub(super) key: Key,
}

/// Every spec's inputs: each spec's published bill and key, in spec order, and each fold's bill once, in the order
/// of the fold's first spec.
pub(super) struct Prepared {
  /// One per spec.
  pub(super) specs: Vec<Primed>,
  /// One per fold.
  pub(super) folds: Vec<Made>,
}

/// Every spec's inputs built or found, each fold's once, with the published bill and key each spec makes, in spec
/// order, and each fold's bill once.
///
/// Each text ask resolves its targets through `provider` once, one ask after another (a resolve may open a device);
/// then every fold reads its ask's handle, up to [`FOLDS_AT_ONCE`] of them made side by side, each worker taking the
/// next fold as soon as its last ends, so a slow fold holds up none of the others. Every value is a
/// store artifact or a function of one, so the result is the same at any thread count, as the unit test
/// `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` checks; [`plan`](super::plan) shows it from the
/// outside.
///
/// # Errors
///
/// [`TrainError::Cancelled`] once `cancel` is set, and the errors of preparing the inputs and of the store; a
/// resolve's error comes before any fold's, and of two folds that fail, the lower fold's comes first.
pub(super) fn primed(
  store: &Store,
  specs: &[RunSpec],
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Prepared, TrainError> {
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

  // The provider resolves each text ask once, one ask after another (a resolve may open a device), before any fold
  // is made; every fold then checks the store's copy against its ask's handle.
  let mut handles: Vec<(TextAsk, TextHandle)> = Vec::new();
  let mut asked: Vec<(usize, usize)> = Vec::with_capacity(folds.len());

  for (fold, &(_, first)) in folds.iter().enumerate() {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let spec = &specs[first];
    let ask = text_ask(spec);
    let handle = if let Some(handle) = handles.iter().position(|(held, _)| *held == ask) {
      handle
    } else {
      let view = on_tasks(View::open(store, &spec.dataset)?, &spec.tasks, cancel)?;
      handles.push((ask, resolve(store, &view, spec, provider, cancel)?));
      handles.len() - 1
    };

    asked.push((fold, handle));
  }

  // One entry per fold, in fold order: `asked` holds every fold, in order.
  let made = side_by_side(&asked, |fold, handle| {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let inputs = prepare(store, &specs[folds[fold].1], Text::Handle(&handles[handle].1), cancel)?;

    Made::of(store, inputs)
  })?;

  let specs = specs
    .iter()
    .zip(fold_of)
    .map(|(spec, fold)| {
      let Made { bill, published } = &made[fold].1;

      Ok(Primed {
        key: spec.key(bill)?,
        published: *published,
      })
    })
    .collect::<Result<_, TrainError>>()?;

  Ok(Prepared {
    specs,
    folds: made.into_iter().map(|(_, made)| made).collect(),
  })
}

/// `make` of each `(fold, handle)` of `asked`, at most [`FOLDS_AT_ONCE`] at a time on the caller's pool, each worker
/// taking the next fold as soon as its last ends; the folds in `asked`'s order.
///
/// A failure stops the workers from taking more folds; every fold below it was taken before it and finishes, so the
/// error is the lowest failing fold's, as one fold after another would give it.
///
/// # Errors
///
/// The lowest failing fold's error.
///
/// # Examples
///
/// [`primed`] makes every fold through it; the unit test
/// `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec` compares the result with folds made one by one.
fn side_by_side(
  asked: &[(usize, usize)],
  make: impl Fn(usize, usize) -> Result<Made, TrainError> + Sync,
) -> Result<Vec<(usize, Made)>, TrainError> {
  let next = AtomicUsize::new(0);
  let failed = AtomicBool::new(false);
  let rows: Vec<OnceLock<Result<Made, TrainError>>> = asked.iter().map(|_| OnceLock::new()).collect();

  (0..FOLDS_AT_ONCE.min(asked.len())).into_par_iter().for_each(|_| {
    while !failed.load(Ordering::Acquire) {
      let at = next.fetch_add(1, Ordering::AcqRel);
      let Some(&(fold, handle)) = asked.get(at) else {
        break;
      };
      let row = make(fold, handle);

      if row.is_err() {
        failed.store(true, Ordering::Release);
      }

      // Each index is taken once, so its cell is empty.
      let _ = rows[at].set(row);
    }
  });

  // Folds a failure kept from starting are left empty; the first row that is not a fold made is the error.
  let mut folds = Vec::with_capacity(asked.len());

  for (&(fold, _), row) in asked.iter().zip(rows) {
    match row.into_inner() {
      Some(Ok(row)) => folds.push((fold, row)),
      Some(Err(error)) => return Err(error),
      None => break,
    }
  }

  Ok(folds)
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
