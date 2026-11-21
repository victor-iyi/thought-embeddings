//! A finished run's model rebuilt from its record: the recipe and montage its card names, the weights it kept, the fit
//! tables of its fold, on a device; and the optimiser state its last state kept.

use burn::module::Module;
use serde_json::Value;
use the_compute::Compute;
use the_nn::batch::FitTables;
use the_nn::harmonics::MontageBasis;
use the_nn::init::skeleton;
use the_nn::model::Model;
use the_nn::weights::from_bpk;
use the_runs::artifacts::{CURSOR, SELECTED_MODEL, read_json};
use the_store::{Cancel, Store};

use super::embed::QueuedEmbedding;
use super::fold::FoldEmbedder;
use super::inputs::{Inputs, Text, prepare};
use super::plain::FrameModel;
use super::{ContrastiveError, card_spec, montage, read_state_file};
use crate::error::TrainError;
use crate::evaluate::EvaluateError;
use crate::guard::HeldOutFrame;
use crate::keys::RunSpec;
use crate::lifecycle::FinishedRun;

/// The model file of the last state a record keeps.
const LAST_MODEL: &str = "last/model.bpk";

/// The optimiser record of the last state a record keeps.
const LAST_OPTIM: &str = "last/optim.bpk";

/// Which of a finished run's weights to load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weights {
  /// The weights selection chose: what every evaluation and embedding reads.
  #[default]
  Selected,
  /// The weights of the run's last state, which its record keeps when `exec.checkpoint.keep` is `last` or `all`: the
  /// weights the optimiser state belongs to.
  Last,
}

impl Weights {
  /// The weights' file inside the record.
  const fn file(self) -> &'static str {
    match self {
      Self::Selected => SELECTED_MODEL,
      Self::Last => LAST_MODEL,
    }
  }

  /// The weights' lowercase name.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Selected => "selected",
      Self::Last => "last",
    }
  }
}

/// The optimiser state a finished run's last state kept, as its record holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimiserState {
  /// The optimiser's record as burnpack bytes, keyed by parameter id: the model's parameters and the objective's
  /// learned logit scale.
  pub optimizer: Vec<u8>,
  /// The program's cursor: updates done, batches read, the epoch and its plan digest.
  pub cursor: Value,
}

/// A finished run's model on a device, with what it needs to embed: the fit of its fold and a feed over every reading
/// of that fold.
pub struct LoadedModel {
  /// The run.
  spec: RunSpec,
  /// Which weights.
  weights: Weights,
  /// The montage the model was built over.
  montage: MontageBasis,
  /// The sampling rate of the frame, in hertz.
  rate_hz: f64,
  /// Every unit of the fold, rising.
  units: Vec<u32>,
  /// The model over the fold, its fit on the device and the feed it embeds through.
  embedder: FoldEmbedder,
}

impl std::fmt::Debug for LoadedModel {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("LoadedModel")
      .field("run", &self.spec.name())
      .field("weights", &self.weights)
      .field("units", &self.units.len())
      .finish_non_exhaustive()
  }
}

/// `run`'s model with `weights`, rebuilt from its record on the device of `compute`.
///
/// The record's card names the spec and the text targets; the inputs are rebuilt (each found in the store) and must
/// make the run's key, as a held-out evaluation checks it. The model is built over the fold's montage and loaded with
/// the weights the record holds; the fit tables are those of the whole fold, held-out subject included, as the
/// held-out embeddings use them.
///
/// # Errors
///
/// [`EvaluateError::Inputs`] when the store's inputs are not the run's, [`ContrastiveError::Record`] for
/// [`Weights::Last`] on a record that keeps no last state, and the errors of the view, the model and the store.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Key, Store};
/// use the_train::contrastive::{Weights, load_model};
///
/// /// The width of a finished run's vectors.
/// fn width(store: &Store, key: &Key, compute: &Compute) -> Result<usize, the_train::error::TrainError> {
///   let Some(run) = the_train::find_finished(store, key)? else { return Ok(0) };
///   let mut model = load_model(store, &run, Weights::Selected, compute, &Cancel::new())?;
///   let units = model.units()[..1].to_vec();
///
///   Ok(model.embed(&units, &Cancel::new())?.len())
/// }
/// ```
pub fn load_model(
  store: &Store,
  run: &FinishedRun,
  weights: Weights,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<LoadedModel, TrainError> {
  let inputs = rebuilt(store, run, cancel)?;

  LoadedModel::on(run, &inputs, weights, compute)
}

/// The optimiser state `run`'s last state kept, when its record keeps one (`exec.checkpoint.keep` `last` or `all`).
///
/// # Errors
///
/// The errors of reading the record's files.
pub fn last_state(run: &FinishedRun) -> Result<Option<OptimiserState>, TrainError> {
  if !holds(run, LAST_OPTIM) {
    return Ok(None);
  }

  Ok(Some(OptimiserState {
    optimizer: read_state_file(run.artifact(), LAST_OPTIM)?,
    cursor: read_json(run.artifact(), &format!("last/{CURSOR}"))?,
  }))
}

/// `run`'s inputs rebuilt from its record, checked to make its key.
///
/// # Errors
///
/// [`EvaluateError::Inputs`] when the store's inputs are not the run's, and the errors of the view and the store.
pub(crate) fn rebuilt(store: &Store, run: &FinishedRun, cancel: &Cancel) -> Result<Inputs, TrainError> {
  let (spec, handle) = card_spec(run)?;
  let inputs = prepare(store, &spec, Text::Handle(&handle), cancel)?;

  if inputs.key != run.key() {
    return Err(
      EvaluateError::Inputs {
        run: run.key(),
        found: inputs.key,
      }
      .into(),
    );
  }

  Ok(inputs)
}

/// Whether `run`'s record holds the file `name`.
fn holds(run: &FinishedRun, name: &str) -> bool {
  run.artifact().manifest.files.iter().any(|file| file.path == name)
}

/// `run`'s model with `weights`, over `inputs` (its own, rebuilt and checked), on the device of `compute`: no feed,
/// no sampler and no fit on the device.
///
/// # Errors
///
/// [`ContrastiveError::Record`] for weights the record does not keep, and the errors of the model and the store.
pub(crate) fn model_only(
  run: &FinishedRun,
  inputs: &Inputs,
  weights: Weights,
  compute: &Compute,
) -> Result<FrameModel, TrainError> {
  if !holds(run, weights.file()) {
    return Err(
      ContrastiveError::Record {
        key: run.key(),
        reason: format!(
          "it keeps no {} weights (`{}`): `exec.checkpoint.keep` was `best`",
          weights.name(),
          weights.file()
        ),
      }
      .into(),
    );
  }

  // The weights are loaded over a skeleton: the model's shape and constants with no initial draw and no throw-away
  // upload, its config and montage as `built_over` makes them.
  let config = inputs.spec.recipe.model.config();
  let montage = montage(&inputs.frame, &config)?;
  let rate_hz = inputs.frame.rate_hz();
  let skeleton = skeleton(&config, &montage, rate_hz, inputs.text.dim, compute)?;
  let bytes = read_state_file(run.artifact(), weights.file())?;
  let (model, _) = from_bpk(skeleton, &bytes, compute)?;

  Ok(FrameModel {
    model: model.valid(),
    montage,
    rate_hz,
  })
}

impl LoadedModel {
  /// `run`'s model with `weights`, over `inputs` (its own, rebuilt and checked), on the device of `compute`.
  ///
  /// # Errors
  ///
  /// As [`load_model`].
  pub(crate) fn on(
    run: &FinishedRun,
    inputs: &Inputs,
    weights: Weights,
    compute: &Compute,
  ) -> Result<Self, TrainError> {
    let FrameModel {
      model,
      montage,
      rate_hz,
    } = model_only(run, inputs, weights, compute)?;

    let spec = &inputs.spec;
    let held = HeldOutFrame::of(inputs.frame.clone(), run, spec)?;
    let embedder = FoldEmbedder::new(model, held.frame(), inputs.fitted.as_ref(), spec, compute)?;

    Ok(Self {
      spec: spec.clone(),
      weights,
      montage,
      rate_hz,
      units: held.units().to_vec(),
      embedder,
    })
  }

  /// The vectors of `units` (rows of the fold's units table), dropout off, `units.len()` rows of f32 in that order,
  /// a batch of the recipe's size at a time.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires between two batches; the feed's errors for a unit the fold does
  /// not hold; [`ContrastiveError::Read`] when a vector cannot be read back.
  pub fn embed(&mut self, units: &[u32], cancel: &Cancel) -> Result<Vec<f32>, TrainError> {
    self.embed_queued(units, cancel)?.resolve()
  }

  /// Queues every batch of `units` and resolves all but the last group's read; [`QueuedEmbedding::resolve`]
  /// finishes it. The queued embedding borrows nothing, so the caller may queue other device work (the next run's
  /// build) before it resolves.
  ///
  /// # Errors
  ///
  /// As [`embed`](Self::embed).
  pub fn embed_queued(&mut self, units: &[u32], cancel: &Cancel) -> Result<QueuedEmbedding, TrainError> {
    self.embedder.embed_queued(units, cancel)
  }

  /// The run.
  #[must_use]
  pub const fn spec(&self) -> &RunSpec {
    &self.spec
  }

  /// Which weights were loaded.
  #[must_use]
  pub const fn weights(&self) -> Weights {
    self.weights
  }

  /// The model, recording no graph.
  #[must_use]
  pub const fn model(&self) -> &Model {
    self.embedder.model()
  }

  /// The fit's tables: what an ONNX export bakes in.
  #[must_use]
  pub const fn fit_tables(&self) -> &FitTables {
    self.embedder.fit_tables()
  }

  /// The montage the model was built over: its channels, positions and degree.
  #[must_use]
  pub const fn montage(&self) -> &MontageBasis {
    &self.montage
  }

  /// The frame's sampling rate, in hertz.
  #[must_use]
  pub const fn rate_hz(&self) -> f64 {
    self.rate_hz
  }

  /// Every unit of the fold, rising: what [`embed`](Self::embed) can be asked for.
  #[must_use]
  pub fn units(&self) -> &[u32] {
    &self.units
  }
}
