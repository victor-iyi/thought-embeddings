//! [`warm`]: one forward and one backward pass at every distinct shape of one epoch's plan of a run, so the first
//! steps of a matrix on a fresh device do not pay for compiling and tuning its kernels.

use std::collections::BTreeSet;
use std::time::Instant;

use serde::Serialize;
use the_compute::Compute;
use the_compute::measure::sync;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::TextProvider;

use super::ContrastiveFit;
use super::inputs::{Text, prepare};
use super::pass::Pass;
use super::score::Scorer;
use super::words::fold_readings;
use crate::error::TrainError;
use crate::feed::{Shape, StepPlan};
use crate::keys::RunSpec;
use crate::plan::{Plan, PlannedRun};
use crate::recipe::Exec;

/// One tile of a step's temporal stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct WarmTile {
  /// Samples per window, the stem's padding included.
  pub samples: usize,
  /// Windows in the tile.
  pub windows: u32,
}

/// One distinct shape of a step, and what its first pass cost.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WarmShape {
  /// The temporal stage's tiles, in rising token order.
  pub tiles: Vec<WarmTile>,
  /// Word slots per reading.
  pub words: u32,
  /// Readings in the batch, padding included.
  pub rows: usize,
  /// Unique texts in the batch: the loss's columns.
  pub texts: usize,
  /// Milliseconds the first forward and backward pass at this shape took, the device waited for.
  pub first_ms: f64,
}

/// What [`warm`] ran.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WarmReport {
  /// The run's name.
  pub run: String,
  /// The run's key.
  pub key: Key,
  /// Steps in the epoch read.
  pub steps: u64,
  /// Distinct shapes among them: one pass each.
  pub count: usize,
  /// Each shape, in the order the epoch first meets it.
  pub shapes: Vec<WarmShape>,
  /// Milliseconds the passes took in all.
  pub total_ms: f64,
}

/// Runs one forward and one backward pass of `spec`'s model at every distinct step shape of its first epoch's plan,
/// on the device of `compute` under `exec` (whose feed and ladder settings make the shapes), so that a training run
/// that follows finds its kernels compiled and tuned.
///
/// The inputs are built or found as [`run`](super::run) finds them, the text targets through `provider`; the model
/// is the run's at update 0. No optimiser step is taken and nothing of the run is stored: no state, segment or record.
/// A step's shape is its tiles' shapes, its word slots, its rows and its unique texts.
///
/// # Errors
///
/// [`TrainError::Cancelled`] when `cancel` fires between two steps; the errors of preparing the inputs, of the
/// program (an empty run, a recipe the program cannot run), of the feed and of the device.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Store};
/// use the_train::recipe::Exec;
/// use the_train::{Catalog, PlanOptions};
/// use the_verdict::artifacts::text::TextProvider;
///
/// /// Warms the device for the demo plan, one run per distinct recipe.
/// fn warm(store: &Store, compute: &Compute, provider: &dyn TextProvider) -> Result<(), the_train::error::TrainError> {
///   let cancel = Cancel::new();
///   let plan = the_train::plan(store, &Catalog::find()?, "demo", "demo", &PlanOptions::default(), provider, &cancel)?;
///
///   for run in the_train::warm_runs(&plan) {
///     let report = the_train::warm(store, &run.spec, compute, &Exec::default(), provider, &cancel)?;
///     println!("{}: {} shapes in {:.0} ms", report.run, report.count, report.total_ms);
///   }
///
///   Ok(())
/// }
/// ```
pub fn warm(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  exec: &Exec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<WarmReport, TrainError> {
  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;
  let stored = fold_readings(store, &inputs.view, &inputs.frame, &inputs.spec.recipe, None, cancel)?;
  let scorer = Scorer::load(store, &inputs, stored, cancel)?;
  let mut program = ContrastiveFit::new(&inputs, scorer, exec, compute)?;

  // The worker only plans: a step is packed and uploaded here, once its shape is one not seen yet.
  program.options.plan_only = true;

  let mut seen = BTreeSet::new();
  let mut shapes = Vec::new();
  let mut steps = 0;

  // One step after the other on the one device thread: each pass is timed alone, the device waited for.
  while let Some((_, plan)) = program.next_batch(false, cancel)? {
    cancel.check().map_err(|_| TrainError::Cancelled)?;
    steps += 1;

    let signature = signature(&plan);

    // A step of a shape already seen goes back to the feed, never packed.
    if !seen.insert(signature.clone()) {
      if let Some(feed) = program.feed.as_mut() {
        feed.recycle(plan);
      }

      continue;
    }

    // `GradCache` packs its chunks inside the pass, and the windowed model lays its windows out from the plan;
    // every other step is packed here as the worker would have packed it.
    let batch = if program.chunk > 0 || program.windowed.is_some() {
      None
    } else {
      Some(program.feed(cancel)?.packed(&plan)?)
    };

    let started = Instant::now();
    let gradients = program.pass((batch, plan), Pass::Warm)?;
    sync(compute)?;
    drop(gradients);

    let (tiles, words, rows, texts) = signature;

    shapes.push(WarmShape {
      tiles: tiles
        .into_iter()
        .map(|shape| WarmTile {
          samples: shape.samples(),
          windows: shape.windows,
        })
        .collect(),
      words,
      rows,
      texts,
      first_ms: started.elapsed().as_secs_f64() * 1000.0,
    });
  }

  Ok(WarmReport {
    run: spec.name(),
    key: inputs.key,
    steps,
    count: shapes.len(),
    total_ms: shapes.iter().map(|shape| shape.first_ms).sum(),
    shapes,
  })
}

/// The runs of `plan` worth warming a device for: one per distinct recipe, the first the plan holds (its first fold
/// and first seed, as the plan orders arms, then folds, then seeds).
///
/// A step's shapes follow from the recipe and the fold's lengths, so another fold or seed of the same recipe rarely
/// meets a shape the first did not. Which runs are warmed is a default taken here, the owner to confirm.
#[must_use]
pub fn warm_runs(plan: &Plan) -> Vec<&PlannedRun> {
  let mut seen = BTreeSet::new();

  plan
    .runs
    .iter()
    .filter(|run| seen.insert(run.spec.recipe.keyed().to_string()))
    .collect()
}

/// What makes a step's kernels: its tiles' shapes, its word slots, its rows and its unique texts.
type Signature = (Vec<Shape>, u32, usize, usize);

/// The signature of `plan`.
fn signature(plan: &StepPlan) -> Signature {
  (
    plan.tiles.iter().map(|tile| tile.shape).collect(),
    plan.slots,
    plan.rows(),
    plan.texts(),
  )
}
