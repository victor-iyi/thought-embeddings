//! `train.embeddings`: every reading of a finished run's fold, embedded in f32 by its selected weights, in unit order,
//! with its `lens.labels` beside it.

use the_compute::{Compute, DeviceSpec};
use the_ir::{Capability, ContentId};
use the_runs::artifacts::labels::{LabelSource, Labels, NO_WORD, labels_recipe, publish_labels};
use the_runs::artifacts::{NO_ROLE, embeddings_recipe, publish_embeddings, read_embeddings};
use the_store::{Artifact, Cancel, Key, Outcome, Store};
use the_verdict::artifacts::StoredUnitReadings;
use the_verdict::{READINGS_VERSION, UnitReadings, has_gaze_route, stored_gaze, stored_word_gaze};
use the_view::Role;

use crate::contrastive::{Inputs, LoadedModel, Weights, card_spec, fold_readings, rebuilt};
use crate::error::TrainError;
use crate::lifecycle::FinishedRun;
use crate::recipe::EvalDevice;

/// Which readings of a run's fold to embed: one role of the three a fold scores with, or every role it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "lowercase", kind = "role")]
pub enum EmbedRole {
  /// The readings the model trained on.
  Train,
  /// The readings that selected the model.
  Validation,
  /// The held-out subject's readings that are scored.
  Test,
  /// Every role of the fold.
  All,
}

impl EmbedRole {
  /// The fold roles this names: one of them, or every role for [`EmbedRole::All`].
  #[must_use]
  pub const fn roles(self) -> &'static [Role] {
    match self {
      Self::Train => &[Role::Train],
      Self::Validation => &[Role::Validation],
      Self::Test => &[Role::Test],
      Self::All => &Role::ALL,
    }
  }
}

/// What runs beside a held-out embedding's last device read: the next run's build, on the same thread.
pub(crate) type Next<'n> = &'n mut dyn FnMut() -> Result<(), TrainError>;

/// Stored embeddings of a fold's readings, a run's or a plain model's (see [`key`](Self::key)): the rows asked for,
/// in unit order.
#[derive(Clone, Debug)]
pub struct StoredEmbeddings {
  /// The artifact's key: `train.embeddings` for a run's rows, `train.model_embeddings` for a plain model's.
  pub key: Key,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
  /// Each row's unit, rising.
  pub units: Vec<u32>,
  /// Each row's role in the fold.
  pub roles: Vec<Option<Role>>,
  /// Values per row.
  pub dim: usize,
  /// The rows, row-major.
  pub vectors: Vec<f32>,
}

/// Embeddings with their readings: row `i` of the vectors is reading `i`.
///
/// [`embed_with_readings`] makes one from a run; the fields are public, so a host can also assemble one from a plain
/// model's rows. Nothing relies on it being a run's: [`evaluate`](fn@crate::evaluate::evaluate) takes a
/// [`FinishedRun`] and nothing else, so no score is ever made from it.
#[derive(Clone, Debug)]
pub struct Embedded {
  /// The rows, as stored.
  pub embeddings: StoredEmbeddings,
  /// One reading per row, in the same order: subject, task, stimulus and word count, unit and role.
  pub readings: UnitReadings,
}

/// What a held-out evaluation reads: the run's inputs rebuilt, the readings of its frame, and every reading's
/// embedding.
pub(crate) struct HeldOut {
  /// The inputs, rebuilt from the record and checked to make the run's key.
  pub(crate) inputs: Inputs,
  /// One reading per unit of the frame that has a role in the fold or is one of its gallery-only units, in unit order.
  pub(crate) readings: StoredUnitReadings,
  /// Every reading's embedding.
  pub(crate) embeddings: StoredEmbeddings,
}

/// The embeddings of the readings of `roles` of `run`'s fold, by its selected weights: the stored
/// `train.embeddings`, or made and stored.
///
/// # Errors
///
/// [`EvaluateError::Inputs`](super::EvaluateError::Inputs) when the store's inputs are not the run's, and the errors
/// of the view, the model and the store.
pub fn embed(
  store: &Store,
  run: &FinishedRun,
  roles: &[Role],
  compute: &Compute,
  cancel: &Cancel,
) -> Result<StoredEmbeddings, TrainError> {
  Ok(embed_with_readings(store, run, roles, compute, cancel)?.embeddings)
}

/// [`embed`], with the readings the rows are: one per row, in the same order, as Verdict scores them.
///
/// # Errors
///
/// As [`embed`], and Verdict's error for readings that do not subset.
pub fn embed_with_readings(
  store: &Store,
  run: &FinishedRun,
  roles: &[Role],
  compute: &Compute,
  cancel: &Cancel,
) -> Result<Embedded, TrainError> {
  let HeldOut {
    readings, embeddings, ..
  } = held_out(store, run, None, compute, cancel, None)?;
  let all = embeddings;
  let keep: Vec<usize> = (0..all.units.len())
    .filter(|&row| all.roles[row].is_some_and(|role| roles.contains(&role)))
    .collect();

  let readings = readings.readings.rows(&keep)?;
  let embeddings = StoredEmbeddings {
    units: keep.iter().map(|&row| all.units[row]).collect(),
    roles: keep.iter().map(|&row| all.roles[row]).collect(),
    vectors: keep
      .iter()
      .flat_map(|&row| all.vectors[row * all.dim..(row + 1) * all.dim].iter().copied())
      .collect(),
    ..all
  };

  Ok(Embedded { embeddings, readings })
}

/// `run`'s inputs (`given`, when they are its own, else rebuilt from its record), and every reading of its fold
/// embedded: the stored `train.embeddings`, looked up by its key first, or made and stored. `next` runs once, while
/// the last read of the embedding is queued on the device, or after the stored embedding was found.
///
/// [`embed`] shows it from the outside; the unit test `held_out_inputs_handed_in_embed_as_rebuilt_ones` shows `given`.
///
/// # Errors
///
/// As [`embed`], and the error of `next`.
pub(super) fn held_out(
  store: &Store,
  run: &FinishedRun,
  given: Option<Inputs>,
  compute: &Compute,
  cancel: &Cancel,
  next: Option<Next<'_>>,
) -> Result<HeldOut, TrainError> {
  let recipe = embeddings_recipe(&run.key(), record_epoch(run))?;
  let found = store.get(&recipe.key())?;
  let inputs = inputs_of(store, run, given, cancel)?;
  // Units the fold left out have no role: no model reads them and no score counts them, but for its gallery-only
  // units, which are scored as candidates.
  let readings = fold_readings(
    store,
    &inputs.view,
    &inputs.frame,
    &inputs.spec.recipe,
    Some(true),
    cancel,
  )?;

  if let Some(found) = found {
    let embeddings = stored_embeddings(&found)?;
    readings.readings.check_order(&embeddings.units)?;
    labelled(store, &embeddings, &readings, &inputs, cancel)?;

    // A stored embedding queues nothing: what was to run beside its last read runs now.
    if let Some(next) = next {
      next()?;
    }

    return Ok(HeldOut {
      inputs,
      readings,
      embeddings,
    });
  }

  let embeddings = make(store, run, (&inputs, &readings), compute, cancel, next)?;
  labelled(store, &embeddings, &readings, &inputs, cancel)?;

  Ok(HeldOut {
    inputs,
    readings,
    embeddings,
  })
}

// A run's embeddings are its own numbers: keyed on the epoch its record was made under, so a reader that finds the run
// finds them, whatever epoch the code that embeds it now runs.
/// The numerics epoch `run`'s record was made under: its producer's closure.
fn record_epoch(run: &FinishedRun) -> &str {
  run.artifact().manifest.recipe.producer.closure.as_str()
}

// A worker holds the inputs it trained the run on: they make the run's key, so their frame, fit and bill are the ones a
// rebuild would find. The spec and the text handle are still read from the record's card, since its `[exec]` (the
// evaluation device among it) and the text card are the run's own, and neither moves the key.
/// `given` with the spec and text handle `run`'s record names, when `given` makes the run's key and reads the same
/// text targets; else the inputs rebuilt from the record.
///
/// [`held_out`]'s unit test `held_out_inputs_handed_in_embed_as_rebuilt_ones` shows both branches.
///
/// # Errors
///
/// As [`rebuilt`], and [`ContrastiveError::Record`](crate::contrastive::ContrastiveError::Record) for a card that
/// does not read.
fn inputs_of(store: &Store, run: &FinishedRun, given: Option<Inputs>, cancel: &Cancel) -> Result<Inputs, TrainError> {
  let Some(given) = given else {
    return rebuilt(store, run, cancel);
  };

  let (spec, text) = card_spec(run)?;
  let same_text = given.text.targets == text.targets && given.text.vectors == text.vectors;

  if given.key != run.key() || !same_text {
    return rebuilt(store, run, cancel);
  }

  Ok(Inputs { spec, text, ..given })
}

/// Embeds every reading of `stored` (those of `inputs`' fold that have a role, and its gallery-only readings) by
/// `run`'s selected weights and publishes them as `train.embeddings`, one row per reading.
///
/// The device is the one the run was started with in mind: `compute`'s, or Flex when its `exec.eval_device` (as the
/// run's record names it) says so. `next` runs while the last group's read is queued on the device.
///
/// # Errors
///
/// The errors of the feed, the model and the store; Verdict's for rows that are not the readings' units; the error
/// of `next`.
fn make(
  store: &Store,
  run: &FinishedRun,
  (inputs, stored): (&Inputs, &StoredUnitReadings),
  compute: &Compute,
  cancel: &Cancel,
  next: Option<Next<'_>>,
) -> Result<StoredEmbeddings, TrainError> {
  let flex;
  let compute = match inputs.spec.recipe.exec.eval_device {
    EvalDevice::Same => compute,
    EvalDevice::Flex => {
      flex = Compute::resolve(Some(DeviceSpec::FLEX), compute.settings())?;
      &flex
    }
  };

  let readings = &stored.readings;
  let mut loaded = LoadedModel::on(run, inputs, Weights::Selected, compute)?;
  let queued = loaded.embed_queued(&readings.units, cancel)?;

  if let Some(next) = next {
    next()?;
  }

  let vectors = queued.resolve()?;
  let dim = vectors.len().checked_div(readings.units.len()).unwrap_or(0);

  let roles: Vec<u8> = readings
    .roles
    .iter()
    .map(|role| role.map_or(NO_ROLE, |role| role as u8))
    .collect();
  let (artifact, outcome) = publish_embeddings(
    store,
    &run.key(),
    record_epoch(run),
    &readings.units,
    &roles,
    &vectors,
    dim,
  )?;

  Ok(StoredEmbeddings {
    key: artifact.key(),
    outcome,
    units: readings.units.clone(),
    roles: readings.roles.clone(),
    dim,
    vectors,
  })
}

// The rows' readings are at hand only here, where the frame was rebuilt: writing their labels now lets every reader of
// the space join by row from the store, with no frame, model or device of its own.
/// Publishes the `lens.labels` of `embeddings` (one per row, joined from `stored`, with the texts of `view`'s
/// dataset), unless the store already holds them.
///
/// # Errors
///
/// [`EvaluateError::Labels`](super::EvaluateError::Labels) when the rows and readings do not join or the store fails.
fn labelled(
  store: &Store,
  embeddings: &StoredEmbeddings,
  stored: &StoredUnitReadings,
  inputs: &Inputs,
  cancel: &Cancel,
) -> Result<(), TrainError> {
  let view = &inputs.view;
  let lens = |error: the_runs::RunsError| TrainError::from(super::EvaluateError::Labels(error));

  if store.contains(&labels_recipe(embeddings.key, READINGS_VERSION).map_err(lens)?.key()) {
    return Ok(());
  }

  let roles: Vec<u8> = embeddings
    .roles
    .iter()
    .map(|role| role.map_or(NO_ROLE, |role| role as u8))
    .collect();
  let texts = view.dataset().texts();
  let text = |id: u64| texts.get(ContentId(id)).map(|(_, text)| text.to_owned());
  // Word readings are named by their epoch rows, so each row's word index is its epoch's.
  let word_index: Option<Vec<u32>> = inputs.spec.recipe.view.unit().is_word().then(|| {
    embeddings
      .units
      .iter()
      .map(|&row| inputs.frame.word_index(row).unwrap_or(NO_WORD))
      .collect()
  });
  // A fixation's own duration, where the dataset measures gaze: under an onset window it is in no epoch's length.
  let first_fixation: Option<Vec<f32>> = if view.dataset().index().has(Capability::GazeFeatures) {
    Some(inputs.frame.anchor_seconds(&embeddings.units)?)
  } else {
    None
  };
  // The rows' gaze, made once in the store, so a probe's floor reads what gaze alone says of the same rows.
  let gaze = if !has_gaze_route(&inputs.frame) {
    None
  } else if inputs.spec.recipe.view.unit().is_word() {
    stored_word_gaze(store, view, &inputs.frame, stored, cancel)?
  } else {
    stored_gaze(store, view, &inputs.frame, stored, cancel)?
  };
  let readings = &stored.readings.readings;
  // A word reading is held out by its sentence: probes that must not lean on the stimulus group by it.
  let sentence: Option<Vec<u64>> = word_index
    .is_some()
    .then(|| (0..readings.len()).map(|row| readings.unit_stimulus(row)).collect());
  let columns = readings.columns();
  let source = LabelSource {
    embeddings: embeddings.key,
    readings_key: stored.key,
    dataset: vec![view.dataset().index().card.id.to_string()],
    units: &embeddings.units,
    roles: &roles,
    role_names: &Role::NAMES,
    subjects: &columns.subjects,
    tasks: &columns.tasks,
    subject: &columns.subject,
    task: &columns.task,
    stimulus: &columns.stimulus,
    length: &columns.length,
    text: &text,
    word_index: word_index.as_deref(),
    first_fixation: first_fixation.as_deref(),
    sentence: sentence.as_deref(),
    gaze: gaze.map(|gaze| gaze.key),
  };

  publish_labels(store, &Labels::join(&source).map_err(lens)?, READINGS_VERSION).map_err(lens)?;

  Ok(())
}

/// The rows a stored `train.embeddings` holds, each role code read back as the fold's role.
///
/// # Errors
///
/// The runs crate's error for a file that is missing or of another shape.
fn stored_embeddings(artifact: &Artifact) -> Result<StoredEmbeddings, TrainError> {
  let stored = read_embeddings(artifact)?;
  let roles = stored
    .roles
    .iter()
    .map(|&code| Role::ALL.get(usize::from(code)).copied())
    .collect();

  Ok(StoredEmbeddings {
    key: artifact.key(),
    outcome: Outcome::Hit,
    units: stored.units,
    roles,
    dim: stored.dim,
    vectors: stored.vectors,
  })
}
