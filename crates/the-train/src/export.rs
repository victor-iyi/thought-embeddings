//! [`export`]: a finished run's weights written to a file as `bpk`, `safetensors`, `torch` or `onnx`, with Burn or
//! `PyTorch` names, with or without the optimiser state, through `the-nn`'s writers.
//!
//! What a container cannot hold is refused by [`check`] before anything is read or written. A file is written whole
//! or not at all, through [`weights::save_staged`]: everything goes to a folder of the call's own beside the target
//! first and is renamed into place once it is complete.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use burn::store::ModuleSnapshot;
use the_compute::Compute;
use the_nn::config::ModelConfig;
use the_nn::onnx::{self, OnnxOptions};
use the_nn::weights::{self, Format, Naming, SaveOptions, TrainState};
use the_store::{Cancel, Key, Store};

use crate::contrastive::{FrameModel, LoadedModel, Weights, card_spec, last_state, model_only, rebuilt};
use crate::error::TrainError;
use crate::lifecycle::FinishedRun;
use crate::optim::record_for;

/// The metadata key that names the run an export came from.
pub const RUN_KEY: &str = "the.run";

/// The metadata key that names which of the run's weights an export holds: `selected` or `last`.
pub const WEIGHTS_KEY: &str = "the.weights";

/// The errors of the `export` module.
///
/// # Examples
///
/// ```
/// use the_nn::weights::Format;
/// use the_train::export::ExportError;
///
/// let error = ExportError::Refused { format: Format::Torch, limit: "a state dict holds PyTorch names only".into() };
///
/// assert_eq!(error.to_string(), "cannot export as torch: a state dict holds PyTorch names only");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ExportError {
  /// A request the container cannot hold, refused before anything is read or written.
  #[error("cannot export as {format}: {limit}")]
  Refused {
    /// The container.
    format: Format,
    /// What it cannot hold, in words.
    limit: String,
  },

  /// The optimiser state was asked for, and the run's record keeps none.
  #[error(
    "run {} kept no last state, so it has no optimiser state to export: it ran with \
     `exec.checkpoint.keep = \"best\"`; export its weights without the optimiser state",
    the_runs::pins::id(.run)
  )]
  NoState {
    /// The run.
    run: Key,
  },
}

/// How [`export`] writes a run's weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportOptions {
  /// The container.
  pub format: Format,
  /// The names the tensors carry: Burn's for `bpk` and `onnx`, `PyTorch`'s for `torch`, either for `safetensors`.
  pub naming: Naming,
  /// Whether the optimiser state rides along (`bpk` beside the file, `safetensors` inside it). The weights are then
  /// those of the run's last state, which the state belongs to, rather than the selected ones.
  pub state: bool,
  /// String metadata the container carries (none for `torch`) and the export card records.
  pub metadata: BTreeMap<String, String>,
}

impl Default for ExportOptions {
  fn default() -> Self {
    Self {
      format: Format::Safetensors,
      naming: Naming::Burn,
      state: false,
      metadata: BTreeMap::new(),
    }
  }
}

/// What [`export`] wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportReport {
  /// The weight file.
  pub path: PathBuf,
  /// Its container.
  pub format: Format,
  /// The names its tensors carry.
  pub naming: Naming,
  /// Which of the run's weights it holds.
  pub weights: Weights,
  /// The weight file's size in bytes.
  pub bytes: u64,
  /// The weights digest: the same for these weights in any container.
  pub digest: Key,
  /// Every file written, the weight file first: the optimiser's file of a `bpk` with state, and the export card
  /// (`<file name>.export.json`).
  pub files: Vec<PathBuf>,
  /// What the file does not hold, one line each.
  pub left_out: Vec<String>,
}

/// Refuses what `options` ask that their container cannot hold, before anything is read or written.
///
/// # Errors
///
/// [`ExportError::Refused`] naming the container and its limit: `PyTorch` names in a `bpk` or an ONNX graph, Burn
/// names in a `torch` file, and the optimiser state in a `torch` file or an ONNX graph.
///
/// # Examples
///
/// ```
/// use the_nn::weights::{Format, Naming};
/// use the_train::export::{ExportOptions, check};
///
/// let onnx = ExportOptions { format: Format::Onnx, state: true, ..ExportOptions::default() };
/// let torch = ExportOptions { format: Format::Torch, naming: Naming::Torch, ..ExportOptions::default() };
///
/// assert!(check(&onnx).is_err(), "an ONNX graph carries no optimiser state");
/// assert!(check(&torch).is_ok());
/// ```
pub fn check(options: &ExportOptions) -> Result<(), ExportError> {
  let format = options.format;
  let refused = |limit: &str| ExportError::Refused {
    format,
    limit: limit.to_owned(),
  };

  match (format, options.naming) {
    (Format::Bpk, Naming::Torch) => return Err(refused("a burnpack holds Burn names only")),
    (Format::Onnx, Naming::Torch) => return Err(refused("an ONNX graph's initializers carry Burn names only")),
    (Format::Torch, Naming::Burn) => return Err(refused("a state dict holds PyTorch names only")),
    _ => {}
  }

  match (format, options.state) {
    (Format::Torch, true) => Err(refused(
      "a state dict never holds an optimiser state; export safetensors or bpk with it",
    )),
    (Format::Onnx, true) => Err(refused(
      "an ONNX graph is the encoder's inference only and carries no optimiser state",
    )),
    _ => Ok(()),
  }
}

/// Writes `run`'s weights to `path` as `options` say, with its export card beside it
/// ([`sidecar_name`](weights::sidecar_name)), the model rebuilt on the device of `compute`.
///
/// The container's limits are checked first ([`check`]); then, from the record alone, that the run kept a last state
/// when the optimiser state is asked for, and that an ONNX export is of the thought encoder. Only an ONNX export
/// builds the fold's fit on the device; the others need the model alone. The optimiser state rides with the weights
/// of the run's last state, the ones it belongs to, narrowed to the model's parameters: the objective's logit scale
/// is not a weight of the model. A file already at `path` is replaced only once the new one is complete.
///
/// # Errors
///
/// [`ExportError::Refused`] for what the container cannot hold, [`ExportError::NoState`] for a state the run did not
/// keep; the errors of rebuilding the model ([`load_model`](crate::contrastive::load_model)) and of `the-nn`'s
/// writers, [`WeightsError::Stage`](the_nn::weights::WeightsError::Stage) among them when the files cannot be put in
/// place.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use the_compute::Compute;
/// use the_nn::weights::{Format, Naming};
/// use the_store::{Cancel, Key, Store};
/// use the_train::export::ExportOptions;
///
/// /// Writes a finished run's selected weights as a PyTorch state dict.
/// fn to_torch(store: &Store, key: &Key, compute: &Compute) -> Result<(), the_train::error::TrainError> {
///   let Some(run) = the_train::find_finished(store, key)? else { return Ok(()) };
///   let options = ExportOptions { format: Format::Torch, naming: Naming::Torch, ..ExportOptions::default() };
///   let report = the_train::export(store, &run, Path::new("model.pt"), &options, compute, &Cancel::new())?;
///
///   println!("{} bytes, weights {}", report.bytes, report.digest);
///
///   Ok(())
/// }
/// ```
pub fn export(
  store: &Store,
  run: &FinishedRun,
  path: &Path,
  options: &ExportOptions,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<ExportReport, TrainError> {
  check(options)?;

  let format = options.format;
  let state = if options.state {
    Some(last_state(run)?.ok_or(ExportError::NoState { run: run.key() })?)
  } else {
    None
  };

  // The record's card names the model: a windowed model is refused before anything is built.
  if format == Format::Onnx && matches!(card_spec(run)?.0.recipe.model.config(), ModelConfig::Windowed(_)) {
    return Err(
      ExportError::Refused {
        format,
        limit: "an ONNX export holds the thought encoder only; this run trained the windowed model".to_owned(),
      }
      .into(),
    );
  }

  let inputs = rebuilt(store, run, cancel)?;

  let which = if state.is_some() {
    Weights::Last
  } else {
    Weights::Selected
  };

  // Only the ONNX graph bakes in the fold's fit; every other container needs the model alone.
  let (model, onnx) = if format == Format::Onnx {
    let loaded = LoadedModel::on(run, &inputs, which, compute)?;
    let options = (loaded.fit_tables().clone(), loaded.montage().clone());

    (loaded.model().clone(), Some(options))
  } else {
    let FrameModel { model, .. } = model_only(run, &inputs, which, compute)?;

    (model, None)
  };

  let mut metadata = options.metadata.clone();
  metadata.insert(RUN_KEY.to_owned(), run.key().to_hex());
  metadata.insert(WEIGHTS_KEY.to_owned(), which.name().to_owned());

  // The optimiser's record also holds the objective's logit scale, which is no parameter of the model.
  let optimizer = match &state {
    Some(state) => Some(record_for(&state.optimizer, &parameter_ids(&model))?),
    None => None,
  };
  let train = match (&state, &optimizer) {
    (Some(state), Some(optimizer)) => Some(TrainState {
      optimizer,
      cursor: &state.cursor,
    }),
    _ => None,
  };

  let saved = weights::save_staged(path, |staged| match &onnx {
    Some((tables, montage)) => onnx::export(
      &model,
      tables,
      staged,
      &OnnxOptions {
        metadata: metadata.clone(),
        montage: Some(montage.clone()),
      },
    ),
    None => weights::save(
      &model,
      train.as_ref(),
      staged,
      format,
      &SaveOptions {
        naming: options.naming,
        state: train.is_some(),
        metadata: metadata.clone(),
      },
    ),
  })
  .map_err(TrainError::from)?;

  let dir = path.parent().unwrap_or_else(|| Path::new(""));
  let bytes = saved.files.first().map_or(0, |file| file.bytes);

  Ok(ExportReport {
    path: path.to_owned(),
    format,
    naming: options.naming,
    weights: which,
    bytes,
    digest: saved.digest,
    files: saved.files.iter().map(|file| dir.join(&file.path)).collect(),
    left_out: left_out(format, options.state),
  })
}

/// The path-derived ids of `model`'s parameters.
fn parameter_ids(model: &the_nn::model::Model) -> BTreeSet<u64> {
  model
    .collect(None, None, false)
    .into_iter()
    .filter_map(|tensor| tensor.param_id)
    .collect()
}

/// What an export as `format` leaves out of the run's last state and record.
fn left_out(format: Format, state: bool) -> Vec<String> {
  let mut out = vec!["the objective's learned logit scale: a training parameter, not one of the model".to_owned()];

  if state {
    out.push("the logit scale's optimiser moments".to_owned());
  } else {
    out.push("the optimiser state".to_owned());
  }

  if format == Format::Onnx {
    out.push("dropout: the graph is the inference computation".to_owned());
  }

  out
}
