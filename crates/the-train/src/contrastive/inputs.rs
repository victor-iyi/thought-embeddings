//! What a contrastive run is keyed on, prepared once: the view, the folded frame, the fit, the text targets' handle,
//! and the bill and key they make. Each piece is its own store artifact, so a rerun finds them. What only training
//! and scoring read (the text vectors, the readings, the gaze features) is loaded later, by the scorer.

use std::sync::Arc;

use serde_json::json;
use the_nn::config::ModelConfig;
use the_nn::harmonics::MontageBasis;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
use the_view::{Fitted, Frame, Splits, View};

use super::ContrastiveError;
use crate::error::TrainError;
use crate::keys::{InputsBill, RunSpec, bill};

/// What a run of one spec is keyed on, built or found in the store: enough for its bill and key, and for the program
/// and the scorer to load the rest.
pub(crate) struct Inputs {
  /// The run.
  pub spec: RunSpec,
  /// The dataset's view, on the run's tasks: shared by the runs a worker starts on the same tasks.
  pub view: Arc<View>,
  /// The protocol's splits on the dataset.
  pub splits: Splits,
  /// The run's frame, folded on its held-out subject.
  pub frame: Frame,
  /// The fit, fitted on the training role; `None` for `fit.kind = "none"`.
  pub fitted: Option<Fitted>,
  /// The text targets' handle.
  pub text: TextHandle,
  /// The bill of inputs.
  pub bill: InputsBill,
  /// The run's key.
  pub key: Key,
}

impl std::fmt::Debug for Inputs {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Inputs")
      .field("run", &self.spec.name())
      .field("key", &self.key)
      .finish_non_exhaustive()
  }
}

/// The text a provider resolves for a run: where the vectors come from.
#[derive(Clone, Copy)]
pub(crate) enum Text<'a> {
  /// A provider resolves the targets (and builds them when the store lacks them).
  Provider(&'a dyn TextProvider),
  /// The targets a finished run read, as its record names them: what a held-out evaluation reads.
  Handle(&'a TextHandle),
}

/// Builds, or finds, what a run of `spec` is keyed on, and its bill and key.
///
/// # Errors
///
/// [`ContrastiveError::HeldOutValidates`] when the run validates on its held-out subject, [`ContrastiveError`] when
/// the held-out subject has no fold, the validators are not the fold's or the text targets do not read; the errors of
/// the view, the provider and the store.
pub(crate) fn prepare(store: &Store, spec: &RunSpec, text: Text<'_>, cancel: &Cancel) -> Result<Inputs, TrainError> {
  let view = on_tasks(View::open(store, &spec.dataset)?, &spec.tasks, cancel)?;

  prepare_in(store, Arc::new(view), spec, text, cancel)
}

/// `dataset` narrowed to `tasks`, its builds polling `cancel`: the view a run of those tasks reads.
///
/// # Errors
///
/// The view's error naming a task the dataset does not have.
pub(crate) fn on_tasks(dataset: View, tasks: &[String], cancel: &Cancel) -> Result<View, TrainError> {
  let tasks: Vec<&str> = tasks.iter().map(String::as_str).collect();

  Ok(dataset.tasks(&tasks)?.with_cancel(cancel.clone()))
}

/// [`prepare`] on `view`, the spec's dataset on its tasks ([`on_tasks`]) however it was opened: by its pin, or by the
/// index key a plan carries on a machine that never built it.
///
/// # Errors
///
/// As [`prepare`].
pub(crate) fn prepare_in(
  store: &Store,
  view: Arc<View>,
  spec: &RunSpec,
  text: Text<'_>,
  cancel: &Cancel,
) -> Result<Inputs, TrainError> {
  let Folded { splits, frame, fitted } = folded(&view, spec)?;
  let spec = &with_frame_channels(spec, &frame)?;

  let handle = match text {
    Text::Provider(provider) => resolve(store, &view, spec, provider, cancel)?,
    Text::Handle(handle) => checked(store, handle)?,
  };

  let bill = bill(store, &frame, fitted.as_ref(), &handle, None)?;
  let key = spec.key(&bill)?;

  Ok(Inputs {
    spec: spec.clone(),
    view,
    splits,
    frame,
    fitted,
    text: handle,
    bill,
    key,
  })
}

/// `spec`, its model's channel count set to `frame`'s kept channels when the recipe leaves it to the frame
/// (`model.channels = 0`), so the key, the card and the model all name the count the run reads.
///
/// # Errors
///
/// The recipe's error for a count that does not set.
fn with_frame_channels(spec: &RunSpec, frame: &Frame) -> Result<RunSpec, TrainError> {
  let mut spec = spec.clone();

  if spec.recipe.model.channels_from_frame() {
    spec.recipe = spec
      .recipe
      .with("model.channels", serde_json::json!(frame.channels().len()))?;
  }

  Ok(spec)
}

/// The text targets `provider` resolves for `spec` on `view`, the spec's dataset on its tasks ([`on_tasks`]): what
/// every fold of the spec's text ask reads.
///
/// # Errors
///
/// [`ContrastiveError::Resolve`], the provider's error its source.
///
/// # Examples
///
/// [`prepare`] resolves through it; the unit test `a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec`
/// plans folds that read one resolve's handle.
pub(crate) fn resolve(
  store: &Store,
  view: &View,
  spec: &RunSpec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<TextHandle, TrainError> {
  let model = spec.recipe.text.model();
  let level = spec.recipe.text_level();

  // Word targets are read at a hidden layer of the text model, so the layer is part of what is asked.
  let resolved = if level == TextLevel::Word {
    provider.resolve_words(store, view, model, spec.recipe.text.layer() as usize, cancel)
  } else {
    provider.resolve(store, view, model, level, cancel)
  };

  resolved.map_err(|source| {
    ContrastiveError::Resolve {
      model: model.to_owned(),
      source,
    }
    .into()
  })
}

/// A run's fold of a dataset: the protocol's splits, the frame folded on the held-out subject, and the fit.
pub(crate) struct Folded {
  /// The protocol's splits on the dataset.
  pub splits: Splits,
  /// The frame, folded on `spec.held_out`.
  pub frame: Frame,
  /// The fit, fitted on the training role; `None` for `fit.kind = "none"`.
  pub fitted: Option<Fitted>,
}

/// The fold `spec` names on `view` (its dataset on its tasks), with the fit fitted on its training role.
///
/// # Errors
///
/// [`ContrastiveError::NoFold`] when the held-out subject has no fold, [`ContrastiveError::HeldOutValidates`] when
/// the spec validates on it, [`ContrastiveError::Validators`] when its validators are not the fold's; the view's
/// errors.
pub(crate) fn folded(view: &View, spec: &RunSpec) -> Result<Folded, TrainError> {
  let stream = view.stream(named("neural")?)?.to_owned();
  let epochs = view.epochs(&spec.recipe.epoch(&stream)?)?;
  let masks = view.masks(&epochs, spec.recipe.unit_kind())?;
  let splits = view.splits(&spec.split()?)?;

  let fold = splits
    .folds()
    .iter()
    .position(|fold| fold.held_out == spec.held_out)
    .ok_or_else(|| ContrastiveError::NoFold {
      held_out: spec.held_out.clone(),
    })?;

  // Named on its own before the spec is compared with the fold: selection on the held-out subject is the one mistake
  // that would leak it, whatever the fold says.
  if spec.validation.contains(&spec.held_out) {
    return Err(
      ContrastiveError::HeldOutValidates {
        subject: spec.held_out.clone(),
      }
      .into(),
    );
  }

  let validators = &splits.folds()[fold].validation;

  if *validators != spec.validation {
    return Err(
      ContrastiveError::Validators {
        spec: spec.validation.clone(),
        fold: validators.clone(),
      }
      .into(),
    );
  }

  let frame = view
    .frame(&epochs, &spec.recipe.signal())?
    .fold(&masks, &splits, fold)?;
  let fitted = spec
    .recipe
    .fit_spec_under(&splits.spec().protocol)
    .map(|fit| frame.fit(&fit))
    .transpose()?;

  // The clamp changes what a model sees but not the fitted artifact, so it is applied after the fit is found.
  let fitted = match (fitted, spec.recipe.clamp()) {
    (Some(fitted), Some(limit)) => Some(fitted.with_clamp(limit)?),
    (fitted, _) => fitted,
  };

  Ok(Folded { splits, frame, fitted })
}

/// The montage basis of `frame`'s kept channels at the degree `config` names.
///
/// # Errors
///
/// The view's error when a channel has no position; the basis's for a montage it cannot be made from.
pub(crate) fn montage(frame: &Frame, config: &ModelConfig) -> Result<MontageBasis, TrainError> {
  let degree = match config {
    ModelConfig::Encoder(encoder) => encoder.degree,
    ModelConfig::Windowed(windowed) => windowed.degree,
  };
  let positions = frame.positions()?;

  Ok(MontageBasis::from_positions(frame.channels(), &positions.xyz, degree)?)
}

/// A value of the IR's vocabulary by its serialised name, its type the one the view's call asks for.
///
/// # Errors
///
/// [`ContrastiveError::Text`] naming the value, if the IR has no such name.
pub(crate) fn named<T: serde::de::DeserializeOwned>(name: &str) -> Result<T, TrainError> {
  serde_json::from_value(json!(name)).map_err(|error| ContrastiveError::Ir(format!("`{name}`: {error}")).into())
}

/// `handle`, once the store's copy of its targets is checked to hold the vectors it records.
///
/// # Errors
///
/// [`ContrastiveError::Missing`] when the store lacks the targets, and [`ContrastiveError::TextChanged`] when its
/// copy is not the one the run read.
fn checked(store: &Store, handle: &TextHandle) -> Result<TextHandle, TrainError> {
  let manifest = store.manifest(&handle.targets)?.ok_or(ContrastiveError::Missing {
    what: "text targets",
    key: handle.targets,
  })?;

  let found = manifest.group_hash(&crate::keys::vectors_group());

  if found != handle.vectors {
    return Err(
      ContrastiveError::TextChanged {
        key: handle.targets,
        recorded: handle.vectors,
        found,
      }
      .into(),
    );
  }

  Ok(handle.clone())
}
