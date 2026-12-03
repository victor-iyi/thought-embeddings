//! A model that is not a run's: the model a recipe describes over a dataset ([`model_for`]), and the embeddings of a
//! fold's units made with any such model ([`embed_with`]), stored as their own kind, never under a run's key.

use serde_json::json;
use the_compute::{Compute, NUMERICS_EPOCH};
use the_nn::harmonics::MontageBasis;
use the_nn::model::Model;
use the_runs::artifacts::{NO_ROLE, read_embeddings, run_producer};
use the_store::{Artifact, Cancel, Determinism, Key, NpyWriter, Outcome, Recipe as StoreRecipe, Store};
use the_verdict::UnitReadings;
use the_view::{Fitted, Frame, Role, View};

use super::fold::FoldEmbedder;
use super::inputs::{Folded, folded, montage, named, on_tasks};
use super::words::fold_readings;
use crate::error::TrainError;
use crate::evaluate::StoredEmbeddings;
use crate::guard::ModelFrame;
use crate::keys::{InputLine, InputRole, RunSpec, line};
use crate::recipe::Recipe;

/// The kind of the artifact [`embed_with`] stores: a fold's units embedded by a model that is not a run's.
pub const MODEL_EMBEDDINGS_KIND: &str = "train.model_embeddings";

/// The version of the producer of [`MODEL_EMBEDDINGS_KIND`]; bumped when it writes other vectors for the same inputs.
const MODEL_EMBEDDINGS_VERSION: u32 = 1;

// The same files as a run's `train.embeddings`, so one reader reads both kinds.
/// Each row's unit, `u32`.
const UNITS: &str = "units.npy";

/// Each row's role code, `u8`.
const ROLES: &str = "roles.npy";

/// The rows, `[rows, dim]` f32.
const VECTORS: &str = "vectors.npy";

/// A model built as a recipe describes it over a dataset's frame, with the montage and sampling rate it was built
/// over.
#[derive(Debug)]
pub struct FrameModel {
  /// The model, its weights as built (or as loaded, for a run's).
  pub model: Model,
  /// The electrode basis of the frame's kept channels at the recipe's degree.
  pub montage: MontageBasis,
  /// The frame's sampling rate, in hertz.
  pub rate_hz: f64,
}

/// The rows a plain model made of a fold, with their readings: row `i` of the vectors is reading `i`.
///
/// Not a run's: nothing that scores a run takes it, and its artifact is of kind [`MODEL_EMBEDDINGS_KIND`].
#[derive(Clone, Debug)]
pub struct ModelEmbedded {
  /// The weights digest of the model that made the rows ([`the_nn::weights::digest`]).
  pub weights: Key,
  /// The rows, laid out as a run's embeddings are: each row's unit and role, the vectors row-major; their `key` is
  /// the [`MODEL_EMBEDDINGS_KIND`] artifact's.
  pub embeddings: StoredEmbeddings,
  /// One reading per row, in the same order: subject, task, stimulus and word count, unit and role.
  pub readings: UnitReadings,
}

/// The model `recipe` describes over `frame` (its montage at the recipe's degree, its sampling rate), its head
/// `text_dim` wide, its weights initialised from `seed`, on the device of `compute`.
///
/// # Errors
///
/// The view's error when a channel has no position, and the model's errors.
pub(crate) fn built_over(
  frame: &Frame,
  recipe: &Recipe,
  text_dim: usize,
  seed: u64,
  compute: &Compute,
) -> Result<FrameModel, TrainError> {
  let config = recipe.model.config();
  let montage = montage(frame, &config)?;
  let rate_hz = frame.rate_hz();
  let mut model = Model::build(&config, &montage, rate_hz, text_dim, seed, compute)?;
  recipe.control.apply_to(&mut model);

  Ok(FrameModel {
    model,
    montage,
    rate_hz,
  })
}

/// The model `recipe` describes over `dataset` with no run: built over the dataset's frame as the recipe cuts it
/// (its montage, its rate), its head `text_dim` wide (the width of the recipe's text model's vectors, which the
/// registry gives), its weights initialised from `seed`, on the device of `compute`. Load weights into it to use it.
///
/// # Errors
///
/// The view's errors for a dataset that is not built, has no neural stream or whose channels have no positions; the
/// recipe's for a cut the view does not have; the model's errors.
///
/// # Examples
///
/// ```no_run
/// use the_compute::{Compute, DeviceSpec, Settings};
/// use the_store::{Cancel, Store};
/// use the_train::contrastive::model_for;
/// use the_train::recipe::Recipe;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let store = Store::open("res/store")?;
/// let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(std::env::temp_dir()))?;
/// let recipe = Recipe::parse(&std::fs::read_to_string("experiments/recipes/berger.toml")?)?;
///
/// let built = model_for(&store, &recipe, "zuco1", 768, 0, &compute, &Cancel::new())?;
/// println!("{} channels at {} Hz", built.montage.channels.len(), built.rate_hz);
/// # Ok(())
/// # }
/// ```
pub fn model_for(
  store: &Store,
  recipe: &Recipe,
  dataset: &str,
  text_dim: usize,
  seed: u64,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<FrameModel, TrainError> {
  let view = View::open(store, dataset)?.with_cancel(cancel.clone());
  let stream = view.stream(named("neural")?)?.to_owned();
  let epochs = view.epochs(&recipe.epoch(&stream)?)?;
  let frame = view.frame(&epochs, &recipe.signal())?;

  built_over(&frame, recipe, text_dim, seed, compute)
}

/// The readings of `roles` of the fold `spec` names, embedded by `model`: batched as a run's held-out embeddings are
/// (the recipe's batch size, its fit fitted on the fold's training role, dropout off), every unit of the fold in
/// unit order, then narrowed to `roles`.
///
/// `spec` only describes the view: its recipe, dataset, tasks, protocol, held-out subject and seed; nothing of a run
/// is read, and nothing is stored under a run's key. The rows are a store artifact of kind
/// [`MODEL_EMBEDDINGS_KIND`], keyed on the model's weights digest, the recipe, that view and the frame and fit it
/// reads, so a second call finds them. `model` must be on the device of `compute` and built over the same montage
/// (as [`model_for`] builds it).
///
/// # Errors
///
/// [`TrainError::Cancelled`] when `cancel` fires; the view's errors for a fold the dataset does not have; the
/// model's for weights it cannot read; the feed's; Verdict's for readings that do not subset; the store's.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Store};
/// use the_train::RunSpec;
/// use the_train::contrastive::{FrameModel, embed_with};
/// use the_view::Role;
///
/// /// The held-out rows of a model loaded from a file.
/// fn held_out_rows(
///   store: &Store,
///   built: &FrameModel,
///   spec: &RunSpec,
///   compute: &Compute,
/// ) -> Result<usize, the_train::error::TrainError> {
///   let embedded = embed_with(store, &built.model, spec, &[Role::Test], compute, &Cancel::new())?;
///
///   Ok(embedded.embeddings.units.len())
/// }
/// ```
pub fn embed_with(
  store: &Store,
  model: &Model,
  spec: &RunSpec,
  roles: &[Role],
  compute: &Compute,
  cancel: &Cancel,
) -> Result<ModelEmbedded, TrainError> {
  let view = on_tasks(View::open(store, &spec.dataset)?, &spec.tasks, cancel)?;
  let Folded { frame, fitted, .. } = folded(&view, spec)?;
  let readings = fold_readings(store, &view, &frame, &spec.recipe, Some(false), cancel)?;
  let weights = the_nn::weights::digest(model)?;
  let recipe = embeddings_recipe(store, weights, spec, &frame, fitted.as_ref())?;

  let all = if let Some(found) = store.get(&recipe.key())? {
    let stored = stored(&found, Outcome::Hit)?;
    readings.readings.check_order(&stored.units)?;

    stored
  } else {
    let frame = ModelFrame::new(frame)?;
    let mut embedder = FoldEmbedder::new(model.clone(), frame.frame(), fitted.as_ref(), spec, compute)?;
    let units = &readings.readings.units;
    let vectors = embedder.embed(units, cancel)?;

    publish(store, &recipe, units, &readings.readings.roles, &vectors)?
  };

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

  Ok(ModelEmbedded {
    weights,
    embeddings,
    readings,
  })
}

/// The recipe of a plain model's embeddings of `spec`'s fold: the weights digest, the keyed recipe and the view as
/// parameters, the frame's reads and the fit as inputs (each by content or by key), under the numerics epoch.
///
/// # Errors
///
/// The store's error for an input it lacks, and [`the_store::StoreError::Params`] for a parameter that is not finite.
fn embeddings_recipe(
  store: &Store,
  weights: Key,
  spec: &RunSpec,
  frame: &Frame,
  fitted: Option<&Fitted>,
) -> Result<StoreRecipe, TrainError> {
  let mut lines = frame
    .reads()
    .into_iter()
    .map(|read| line(store, read.role.into(), read.key, read.group))
    .collect::<Result<Vec<_>, _>>()?;

  if let Some(fitted) = fitted {
    lines.push(line(store, InputRole::Fit, fitted.key(), None)?);
  }

  let params = json!({
    "weights": weights.to_hex(),
    "recipe": spec.recipe.keyed(),
    "dataset": spec.dataset,
    "tasks": spec.tasks,
    "protocol": spec.protocol.name,
    "split_seed": spec.protocol.split_seed,
    "held_out": spec.held_out,
    "validation": spec.validation,
    "seed": spec.seed,
  });
  let producer = run_producer("model-embeddings", MODEL_EMBEDDINGS_VERSION, NUMERICS_EPOCH);

  Ok(
    StoreRecipe::new(MODEL_EMBEDDINGS_KIND, producer)
      .params(&params)?
      .inputs(lines.iter().map(InputLine::named_by)),
  )
}

/// Publishes the rows of `units` (their `roles` beside them) as `recipe`'s artifact.
///
/// # Errors
///
/// The store's errors; [`TrainError::Store`] holding a producer error for rows that do not divide `vectors`.
fn publish(
  store: &Store,
  recipe: &StoreRecipe,
  units: &[u32],
  roles: &[Option<Role>],
  vectors: &[f32],
) -> Result<StoredEmbeddings, TrainError> {
  let codes: Vec<u8> = roles
    .iter()
    .map(|role| role.map_or(NO_ROLE, |role| role as u8))
    .collect();
  let rows = units.len() as u64;
  let dim = vectors.len().checked_div(units.len()).unwrap_or(0);
  let width = dim as u64;

  let (artifact, outcome) = store.get_or_create_prehashed(recipe, Determinism::Recipe, |dir| {
    Ok(vec![
      NpyWriter::write_array(dir, UNITS, &[rows], units)?,
      NpyWriter::write_array(dir, ROLES, &[rows], &codes)?,
      NpyWriter::write_array(dir, VECTORS, &[rows, width], vectors)?,
    ])
  })?;

  stored(&artifact, outcome)
}

/// The rows `artifact` holds, each role code read back as the fold's role.
///
/// # Errors
///
/// The runs crate's error for a file that is missing or of another shape.
fn stored(artifact: &Artifact, outcome: Outcome) -> Result<StoredEmbeddings, TrainError> {
  let read = read_embeddings(artifact)?;
  let roles = read
    .roles
    .iter()
    .map(|&code| Role::ALL.get(usize::from(code)).copied())
    .collect();

  Ok(StoredEmbeddings {
    key: artifact.key(),
    outcome,
    units: read.units,
    roles,
    dim: read.dim,
    vectors: read.vectors,
  })
}
