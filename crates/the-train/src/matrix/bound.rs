//! The disk bound of a matrix: the states one attempt of each pending run may leave on the store's disk until a
//! collection, at the model's two state sizes.

use the_nn::config::ModelConfig;
use the_nn::cost::ClosedForm;
use the_runs::list::{RunSummary, State};
use the_store::{Npy, Store};
use the_verdict::artifacts::text::TEXT_VECTORS;

use super::MatrixError;
use crate::error::TrainError;
use crate::plan::{Plan, PlannedRun};
use crate::recipe::Exec;

/// Bytes of one `f32` parameter.
const PARAMETER_BYTES: u64 = 4;

// `AdamW` keeps two moments per parameter beside the parameter itself; a `Weights` state holds the parameter alone.
/// Parameter-sized tensors in a full state: the weights and the optimiser's two moments.
const FULL_TENSORS: u64 = 3;

/// The sizes of a run's two kinds of state, from its model's parameter count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSizes {
  /// A full state: model, optimiser, cursor.
  pub full: u64,
  /// A `Weights` state: the model alone.
  pub weights: u64,
}

impl StateSizes {
  /// The sizes of a state of a model with `parameters` `f32` parameters.
  #[must_use]
  pub const fn of(parameters: u64) -> Self {
    let weights = parameters * PARAMETER_BYTES;

    Self {
      full: weights * FULL_TENSORS,
      weights,
    }
  }
}

/// What a matrix's pending runs may leave on disk, one attempt each.
#[derive(Clone, Debug, PartialEq)]
pub struct Bound {
  /// The pending runs counted.
  pub runs: usize,
  /// The seconds one run is estimated to take: the mean of the plan's finished runs here, `None` when none has
  /// finished yet (each run then counts one checkpoint interval, so the bound is a floor).
  pub seconds: Option<f64>,
  /// Full states (and as many `Weights` states) one attempt leaves: `ceil(seconds / checkpoint.secs) + 1`.
  pub states: u64,
  /// The bound, in bytes.
  pub bytes: u64,
}

/// The bound of `pending` runs of `plan` under `exec`: per run `ceil(estimated seconds / exec.checkpoint.secs) + 1`
/// full states and as many `Weights` states, at the sizes of its model. The free space it is compared with already
/// lacks what earlier attempts left.
///
/// # Errors
///
/// The errors of reading the plan's runs and text targets.
pub fn bound(store: &Store, plan: &Plan, pending: &[&PlannedRun], exec: &Exec) -> Result<Bound, TrainError> {
  let rows = the_runs::plan::read(store, &plan.key)?.runs;

  bound_of(store, &rows, pending, exec)
}

/// [`bound`] over the plan's rows, read once by the caller.
///
/// # Errors
///
/// As [`bound`].
pub(super) fn bound_of(
  store: &Store,
  rows: &[the_runs::plan::PlannedRun],
  pending: &[&PlannedRun],
  exec: &Exec,
) -> Result<Bound, TrainError> {
  let seconds = mean_seconds(store, rows)?;
  let interval = exec.checkpoint.secs.max(1);

  // Without a finished run the estimate is one interval: two states a run, a floor the printed bound says it is.
  #[expect(
    clippy::cast_precision_loss,
    reason = "a checkpoint interval in seconds is far below 2^52"
  )]
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive count of intervals"
  )]
  let states = seconds.map_or(1, |seconds| (seconds / interval as f64).ceil().max(0.0) as u64) + 1;

  let mut bytes = 0_u64;

  // One parameter count per run from its closed form; a plan is tens of runs and the reads are a header each.
  for run in pending {
    let sizes = sizes(store, run)?;

    bytes = bytes.saturating_add(states.saturating_mul(sizes.full + sizes.weights));
  }

  Ok(Bound {
    runs: pending.len(),
    seconds,
    states,
    bytes,
  })
}

/// The state sizes of `run`'s model, from the closed form of what its states store at its text targets' width.
///
/// The encoder stores its parameters; the windowed model also stores its constant harmonics, which its optimiser
/// moments do not hold, so three tensors of that size bound a full state from above.
///
/// # Errors
///
/// The errors of reading the targets.
pub(super) fn sizes(store: &Store, run: &PlannedRun) -> Result<StateSizes, TrainError> {
  let width = text_width(store, run)?;
  // A model whose channel count the frame decides is sized at the default count: the montages it is meant for (one
  // kind of channel, such as the EOG ones) hold fewer.
  let model = if run.spec.recipe.model.channels_from_frame() {
    run
      .spec
      .recipe
      .with(
        "model.channels",
        serde_json::json!(the_nn::config::WindowedConfig::default().channels),
      )?
      .model
  } else {
    run.spec.recipe.model.clone()
  };
  let values = match model.config() {
    ModelConfig::Encoder(encoder) => encoder.with_text(width).params(),
    ModelConfig::Windowed(windowed) => windowed.with_text(width).stored_values(),
  };

  Ok(StateSizes::of(values))
}

/// The width of the text vectors `run` trains towards, read from the header of its targets' vectors file.
///
/// # Errors
///
/// [`MatrixError::Plan`] when the bill names no text targets or they are not held, and the store's errors.
fn text_width(store: &Store, run: &PlannedRun) -> Result<u64, TrainError> {
  let unknown = |reason: &str| MatrixError::Plan {
    key: run.key,
    reason: format!("run {}: {reason}", run.name),
  };

  let bill = store.get(&run.bill)?.ok_or_else(|| unknown("its bill is not held"))?;
  let bill: the_runs::artifacts::Bill = the_runs::artifacts::read_json(&bill, the_runs::artifacts::BILL)?;

  // The text targets are the one line whose artifact holds a vectors file.
  for line in &bill.lines {
    let Some(manifest) = store.manifest(&line.key)? else {
      continue;
    };

    if !manifest.files.iter().any(|file| file.path == TEXT_VECTORS) {
      continue;
    }

    let artifact = store
      .get(&line.key)?
      .ok_or_else(|| unknown("its text targets are not held"))?;
    let vectors = Npy::open(artifact.path(TEXT_VECTORS)?)?;

    return vectors
      .shape()
      .get(1)
      .copied()
      .ok_or_else(|| unknown("its text vectors are not a matrix").into());
  }

  Err(unknown("its bill names no text targets").into())
}

/// The mean wall time, in seconds, of the plan's runs (its `rows`) this store holds as finished; `None` when there is
/// none.
///
/// # Errors
///
/// The errors of listing the plan's runs.
fn mean_seconds(store: &Store, rows: &[the_runs::plan::PlannedRun]) -> Result<Option<f64>, TrainError> {
  let finished: Vec<RunSummary> = the_runs::list::plan(store, rows)?
    .into_iter()
    .filter(|summary| summary.state == State::Finished && summary.updated_unix_ms > summary.started_unix_ms)
    .collect();

  if finished.is_empty() {
    return Ok(None);
  }

  #[expect(
    clippy::cast_precision_loss,
    reason = "milliseconds of a run and a count of runs are far below 2^52"
  )]
  let total: f64 = finished
    .iter()
    .map(|summary| (summary.updated_unix_ms - summary.started_unix_ms) as f64 / 1000.0)
    .sum::<f64>()
    / finished.len() as f64;

  Ok(Some(total))
}
