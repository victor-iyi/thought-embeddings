//! `thought_embeddings.nn`: what a recipe's model costs in closed form, and a finished run's held-out embeddings.
//!
//! Parameter counts and multiply-adds come from the closed forms of `the-nn`, so they need no device and no weights.

mod demo;
mod embedded;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{Value, json};
use the::nn::config::ModelConfig;
use the::nn::cost::{ClosedForm, CostShape};
use the::train::{EmbedRole, Recipe};

pub(crate) use demo::train_demo;
pub(crate) use embedded::PyEmbedded;

use crate::arrays::ints;
use crate::cancel::{PyCancel, job_cancel};
use crate::choice::Choice;
use crate::compute::DeviceName;
use crate::error::native_error;
use crate::models::find_entry;
use crate::store::PyStore;
use crate::task::PyTask;
use crate::view::{Given, Typed, record_hint};

record_hint!(ModelCostHint, "thought_embeddings.nn", "ModelCostRecord");
record_hint!(CostHint, "thought_embeddings.nn", "CostRecord");
record_hint!(RecipeLikeHint, "thought_embeddings.nn", "RecipeLike");

/// A recipe argument: TOML text, a mapping or an object with `to_toml`, typed `thought_embeddings.nn.RecipeLike`.
type RecipeArg<'py> = Given<'py, RecipeLikeHint>;

native_error! {
  /// An error raised by the model layer.
  ///
  /// Raised for a recipe that does not read, a channel count the model is not built for, or a run that is unknown or
  /// has not finished.
  ///
  /// Store and device failures raise `StoreError` and `ComputeError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     nn.describe('model = 3', channels=64, text_dim=64)
  ///     ... except thought_embeddings.nn.NnError as error:
  ///     ...     print(type(error).__name__)
  ///     NnError
  NnError in "thought_embeddings.nn";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(NnError('no such run'))
  ///     'no such run'
  new;

  /// The model layer's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// A message as an `NnError`.
pub(crate) fn refuse(message: impl Into<String>) -> PyErr {
  PyErr::new::<NnError, _>(message.into())
}

/// A recipe from what Python holds: TOML text, a mapping, or an object that writes itself as TOML.
///
/// # Errors
///
/// `NnError` carrying the recipe parser's message if the recipe does not read, and `TypeError` for any other object.
pub(crate) fn recipe_of(py: Python<'_>, recipe: &Bound<'_, PyAny>) -> PyResult<Recipe> {
  let read = |result: Result<Recipe, the::train::recipe::RecipeError>| {
    result.map_err(|error| refuse(crate::error::with_causes(&error)))
  };

  if let Ok(text) = recipe.extract::<String>() {
    return read(Recipe::parse(&text));
  }

  if recipe.hasattr("to_toml")? {
    let text: String = recipe.call_method0("to_toml")?.extract()?;

    return read(Recipe::parse(&text));
  }

  if recipe.hasattr("items")? {
    let text: String = py.import("json")?.call_method1("dumps", (recipe,))?.extract()?;
    let value: Value =
      serde_json::from_str(&text).map_err(|error| PyValueError::new_err(crate::error::with_causes(&error)))?;

    return read(Recipe::from_value(value));
  }

  Err(pyo3::exceptions::PyTypeError::new_err(
    "a recipe is TOML text, a mapping, or an object with `to_toml`",
  ))
}

/// What a recipe's model is and costs in parameters, with the text width it maps into.
///
/// Args:
///     recipe: The recipe: TOML text, a mapping, or an object with a `to_toml` method.
///     channels: The channels of the frames the model reads. The encoder's parameters do not depend on it; the
///         windowed model is built for one channel count and refuses another.
///     text_dim: The width of the text encoder's vectors, which the model's head maps into.
///
/// Returns:
///     A record: the model's `kind`, `channels`, `text_dim`, `params` in all and `by_module`.
///
/// Raises:
///     NnError: The recipe does not read, or the windowed model is asked for a channel count it is not built for.
///
/// Example:
///     >>> _native.nn.describe(recipe_text, channels=64, text_dim=768)['params']
///     3855145
#[pyfunction]
#[pyo3(signature = (recipe, *, channels, text_dim))]
pub(crate) fn describe<'py>(
  py: Python<'py>,
  recipe: RecipeArg<'py>,
  channels: u32,
  text_dim: u64,
) -> PyResult<Typed<'py, ModelCostHint>> {
  let RecipeArg { 0: given, .. } = recipe;
  let recipe = recipe_of(py, &given)?;

  let (kind, params, by_module) = match recipe.model.config() {
    ModelConfig::Encoder(config) => {
      let parts = config.with_text(text_dim).params_by_module();

      ("encoder", parts.total(), json!(parts))
    }
    ModelConfig::Windowed(config) => {
      if config.channels != channels {
        return Err(refuse(format!(
          "the windowed model is built for {} channels, not {channels}",
          config.channels
        )));
      }

      let parts = config.with_text(text_dim).params_by_part();

      ("windowed", parts.total(), json!(parts))
    }
  };

  let record = json!({
    "kind": kind,
    "channels": channels,
    "text_dim": text_dim,
    "params": params,
    "by_module": by_module,
  });

  Ok(Typed::new(crate::convert::to_python(py, &record)?))
}

/// What one batch costs, in closed form: parameters, multiply-adds and element operations of the forward pass.
///
/// A multiply-add is one multiply and one add. A training step costs three times the forward, by convention.
///
/// Args:
///     recipe: The recipe: TOML text, a mapping, or an object with a `to_toml` method.
///     samples: The samples of each window of the batch.
///     words: The words of each reading of the batch.
///     channels: The channels of the frames.
///     text_dim: The width of the text encoder's vectors; the width of the recipe's registry model when None.
///
/// Returns:
///     A record: `params`, `macs`, `elementwise` and `train_macs`.
///
/// Raises:
///     NnError: The recipe does not read, or a model of the recipe's text slot is not in the registry.
///
/// Example:
///     >>> _native.nn.cost(recipe_text, samples=[500, 400], words=[7], channels=64, text_dim=64)['macs'] > 0
///     True
#[pyfunction]
#[pyo3(signature = (
  recipe,
  *,
  samples: "typing.Sequence[int]",
  words: "typing.Sequence[int]",
  channels,
  text_dim = None,
))]
pub(crate) fn cost<'py>(
  py: Python<'py>,
  recipe: RecipeArg<'py>,
  samples: &Bound<'_, PyAny>,
  words: &Bound<'_, PyAny>,
  channels: u32,
  text_dim: Option<u64>,
) -> PyResult<Typed<'py, CostHint>> {
  let RecipeArg { 0: given, .. } = recipe;
  let recipe = recipe_of(py, &given)?;
  let (samples, words): (Vec<u32>, Vec<u32>) = (ints(py, "samples", samples)?, ints(py, "words", words)?);

  let text_dim = match text_dim {
    Some(width) => width,
    None => registry_width(&recipe)?,
  };

  let shape = CostShape {
    channels,
    window_samples: &samples,
    words_per_reading: &words,
  };

  let forward = match recipe.model.config() {
    ModelConfig::Encoder(config) => config.with_text(text_dim).forward(&shape),
    ModelConfig::Windowed(config) => config.with_text(text_dim).forward(&shape),
  };

  let record = json!({
    "params": forward.params,
    "macs": forward.macs,
    "elementwise": forward.elementwise,
    "train_macs": forward.train(),
  });

  Ok(Typed::new(crate::convert::to_python(py, &record)?))
}

/// The width of the registry model a recipe's text slot names.
///
/// # Errors
///
/// `ModelError` if the model is not in the registry, and `NnError` if it embeds nothing.
fn registry_width(recipe: &Recipe) -> PyResult<u64> {
  let entry = find_entry(recipe.text.model())?;

  match entry.spec {
    the::hub::source::ModelSpec::TextEncoder { dim, .. } | the::hub::source::ModelSpec::StaticEmbedding { dim, .. } => {
      Ok(u64::from(dim))
    }
    _ => Err(refuse(format!(
      "the model {:?} embeds no text, so it has no width",
      entry.name
    ))),
  }
}

/// A finished run's embeddings of one role of its fold, with the readings they are.
///
/// Every reading of the run's fold is embedded once by the run's selected weights, on `device`, and stored; a later
/// call (or the run's own evaluation) finds them. The vectors and the units are read-only arrays, and
/// `embeddings()` makes them a `verdict.Embeddings` with their readings. The interpreter is free meanwhile, and Ctrl-C
/// stops the work.
///
/// Args:
///     store: The store the run lives in.
///     run: The run, by key, name or a unique prefix of its key.
///     role: Which readings: one role of the run's fold, or `all` of them.
///     device: The device that embeds what the store lacks, as `compute.resolve` takes it.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The embeddings: the artifact's `key`, the `run`, each row's `units` and `roles`, the `vectors` and the
///     `readings`.
///
/// Raises:
///     NnError: The run is unknown, or has not finished (the message names its key).
///     ValueError: The role is not one `embed` takes.
///     ComputeError: The device name does not parse, or names no device here.
///     StoreError: The store failed, or the work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.nn.embed(store, run, role='test').vectors.shape[1]
///     64
#[pyfunction]
#[pyo3(signature = (
  store,
  run,
  *,
  role = Choice(EmbedRole::Test),
  device = DeviceName::AUTO,
  cancel = None,
))]
pub(crate) fn embed(
  py: Python<'_>,
  store: &PyStore,
  run: &str,
  role: Choice<EmbedRole>,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyEmbedded> {
  embedded::embed(
    py,
    &store.inner,
    run,
    role.0,
    device,
    &job_cancel(cancel.map(Bound::get)),
  )
}

/// Starts `embed` and returns its `Task` at once: the embedding runs on a Task thread.
///
/// It takes `embed`'s arguments and its result is `embed`'s, from the running loop.
///
/// Args:
///     store: The store the run lives in.
///     run: The run, by key, name or a unique prefix of its key.
///     role: Which readings: one role of the run's fold, or `all` of them.
///     device: The device that embeds what the store lacks, as `compute.resolve` takes it.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the `Embedded`.
///
/// Raises:
///     ValueError: The role is not one `embed` takes.
///     ComputeError: The device name does not parse.
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  store,
  run,
  *,
  role = Choice(EmbedRole::Test),
  device = DeviceName::AUTO,
  cancel = None,
))]
pub(crate) fn start_embed(
  py: Python<'_>,
  store: &PyStore,
  run: &str,
  role: Choice<EmbedRole>,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  embedded::start_embed(
    py,
    &store.inner,
    run,
    role.0,
    device,
    job_cancel(cancel.map(Bound::get)),
  )
}
