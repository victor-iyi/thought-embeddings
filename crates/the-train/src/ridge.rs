//! The `ridge` program, the linear baseline: each conditioned word epoch flattened, standardised on the training
//! rows, and mapped to its word's target by closed-form ridge regression; the strength chosen on the validation rows;
//! every reading predicted and scored on the galleries and floors a contrastive run of the same recipe is scored on.
//!
//! No model is trained and no device is used: the moments are summed over bounded chunks of rows with Verdict's dense
//! product and solved by its Cholesky factorisation, so the result does not depend on the thread count.

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{Cancel, Closed, Determinism, Key, NpyWriter, Recipe, Store, producer};
use the_verdict::artifacts::text::TextProvider;
use the_verdict::{Embeddings, ModelFit, Normalised, VerdictError, gemm_abt, ridge_from_moments};
use the_view::{Batch, Fitted, Frame, Role};

use crate::contrastive::{Ask, ContrastiveError, Inputs, Scorer, Text, fold_readings, prepare};
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::parts::Program;

/// The schema of a ridge report.
pub const RIDGE_SCHEMA: &str = "the.train.ridge/1";

/// The kind of a ridge program's artifact.
pub const RIDGE_KIND: &str = "train.ridge";

/// The report's file name in the artifact.
pub const RIDGE_JSON: &str = "ridge.json";

/// The predicted embeddings' file name: one f32 row per reading, in reading order.
pub const RIDGE_EMBEDDINGS: &str = "embeddings.npy";

// Closures hash no source code, so a change to what this module writes for the same inputs must bump this. 3: its
// cards' gaze floors read each fixation's own duration and its word's fixations, not the epoch's length.
/// The ridge producer's version.
const RIDGE_VERSION: u32 = 3;

// Standardised features have unit variance, so the gram's diagonal is the training row count: a strength is a factor
// of it, which spans the same light to heavy pull toward zero on a corpus of any size.
/// The ridge strengths tried, as factors of the training row count; the validation rows pick one.
pub const RIDGE_FACTORS: [f64; 5] = [1.0e-2, 1.0e-1, 1.0, 1.0e1, 1.0e2];

/// Which end of the grid the chosen strength sits at: a sign that the best strength may lie beyond it.
///
/// # Examples
///
/// ```
/// use the_train::ridge::{GridEdge, RIDGE_FACTORS};
///
/// assert_eq!(GridEdge::of(0, RIDGE_FACTORS.len()), Some(GridEdge::Weakest));
/// assert_eq!(GridEdge::of(2, RIDGE_FACTORS.len()), None);
/// assert_eq!(GridEdge::Strongest.to_string(), "strongest");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum GridEdge {
  /// The weakest strength tried: less pull toward zero might fit better still.
  Weakest,
  /// The strongest strength tried: more pull toward zero might fit better still.
  Strongest,
}

impl GridEdge {
  /// The edge strength `at` of a grid of `len` sits at, if any.
  #[must_use]
  pub fn of(at: usize, len: usize) -> Option<Self> {
    if at == 0 {
      Some(Self::Weakest)
    } else if at + 1 == len {
      Some(Self::Strongest)
    } else {
      None
    }
  }
}

// One chunk holds its rows' features in f64 twice (as read and transposed): 2048 rows of 6300 features (105 channels
// for 0.6 s at 100 Hz) are about 200 MiB.
/// The most readings whose features are held at once.
const CHUNK_ROWS: usize = 2048;

/// Features per rayon task when columns are summed: a column is a few thousand adds.
const COLUMNS_PER_TASK: usize = 64;

/// How a ridge program's map was made and what it scored: published with its predicted embeddings.
///
/// # Examples
///
/// ```
/// use the_train::ridge::{RIDGE_SCHEMA, RidgeReport};
///
/// let report: RidgeReport = serde_json::from_str(&format!(
///   r#"{{"schema":"{RIDGE_SCHEMA}","inputs":"{}","features":6,"rows":[4,1,1],"grid":[[100.0,0.5]],
///      "ridge":100.0,"cards":{{}},"floors_missing":[]}}"#,
///   "0".repeat(64)
/// ))?;
/// assert_eq!(report.rows, [4, 1, 1]);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RidgeReport {
  /// [`RIDGE_SCHEMA`].
  pub schema: String,
  /// The run key of the spec's inputs: the same recipe, fold and seed a contrastive run is keyed on.
  pub inputs: Key,
  /// The features per reading: the epoch's samples times its channels.
  pub features: usize,
  /// The training, validation and test readings.
  pub rows: [usize; 3],
  /// Each ridge strength tried ([`RIDGE_FACTORS`] times the training rows) and its mean validation cosine to the
  /// targets (higher is better).
  pub grid: Vec<(f64, f64)>,
  /// The strength chosen.
  pub ridge: f64,
  /// The end of the grid the chosen strength sits at, if it does: the optimum may lie past it.
  #[serde(default)]
  pub edge: Option<GridEdge>,
  /// Each gallery's scorecard, by label, as a store key.
  pub cards: BTreeMap<String, Key>,
  /// The floors that could not be computed, with why.
  pub floors_missing: Vec<String>,
}

/// Runs the ridge program of `spec` (its recipe's `program` is `ridge`, its unit `word`), or finds its published
/// report: the report and the artifact's key.
///
/// # Errors
///
/// [`ContrastiveError::Unsupported`] for a recipe of another program or unit; the errors of preparing the inputs,
/// of Verdict and of the store.
///
/// # Examples
///
/// The test `the_ridge_arm_maps_word_epochs_to_their_targets_and_scores_every_gallery` in `tests/caton.rs` runs it on
/// a synthetic fixture.
pub fn ridge(
  store: &Store,
  spec: &RunSpec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<(RidgeReport, Key), TrainError> {
  if spec.recipe.program != Program::Ridge || !spec.recipe.view.unit().is_word() {
    return Err(
      ContrastiveError::Unsupported("the ridge program reads word readings under program = \"ridge\"".into()).into(),
    );
  }

  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;
  let recipe = Recipe::new(RIDGE_KIND, producer!("the-train/ridge", RIDGE_VERSION))
    .input(inputs.key)
    .params(&RIDGE_FACTORS)?;

  if let Some(found) = store.get(&recipe.key())? {
    return Ok((read_report(&found.dir)?, found.key()));
  }

  let stored = fold_readings(store, &inputs.view, &inputs.frame, &spec.recipe, None, cancel)?;
  let scorer = Scorer::load(store, &inputs, stored, cancel)?;
  let (report, predicted) = fit_and_score(store, &inputs, &scorer, cancel)?;

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
    let mut writer = NpyWriter::<f32>::create(dir, RIDGE_EMBEDDINGS, &[predicted.dim() as u64])?;
    writer.write(&predicted.as_slice().iter().map(|&v| narrow(v)).collect::<Vec<f32>>())?;
    writer.finish()?;
    std::fs::write(dir.join(RIDGE_JSON), serde_json::to_vec_pretty(&report)?)?;

    Ok(())
  })?;

  Ok((report, artifact.key()))
}

/// Reads a published report.
///
/// # Errors
///
/// [`ContrastiveError::Unsupported`] when the file is missing or does not read.
fn read_report(dir: &Path) -> Result<RidgeReport, TrainError> {
  let bytes = std::fs::read(dir.join(RIDGE_JSON))
    .map_err(|error| ContrastiveError::Unsupported(format!("the ridge report does not read: {error}")))?;

  Ok(
    serde_json::from_slice(&bytes)
      .map_err(|error| ContrastiveError::Unsupported(format!("the ridge report does not read: {error}")))?,
  )
}

/// An f64 value as the f32 the embeddings store.
#[expect(
  clippy::cast_possible_truncation,
  reason = "a predicted embedding of unit-scale targets fits an f32"
)]
fn narrow(value: f64) -> f32 {
  value as f32
}

/// The map fitted on the training readings, its strength chosen on the validation ones, every reading predicted, and
/// each gallery of `[eval]` scored: the report and the predictions.
///
/// # Errors
///
/// As [`ridge`].
fn fit_and_score(
  store: &Store,
  inputs: &Inputs,
  scorer: &Scorer,
  cancel: &Cancel,
) -> Result<(RidgeReport, Embeddings), TrainError> {
  let readings = &scorer.readings;
  let (train, validation, test) = (
    readings.with_role(Role::Train),
    readings.with_role(Role::Validation),
    readings.with_role(Role::Test),
  );

  if train.is_empty() || validation.is_empty() {
    return Err(
      ContrastiveError::Unsupported("the ridge program needs training and validation readings".into()).into(),
    );
  }

  let epochs: Vec<u32> = readings.units.clone();
  let reader = Reader::new(&inputs.frame, inputs.fitted.as_ref(), epochs[train[0]])?;
  let targets = &scorer.vectors.vectors;
  let target_of = |row: usize| scorer.text_row(readings.readings.stimulus(row));
  let d = targets.dim();

  // The standardisation and the target mean, from the training rows alone.
  let (mean, scale) = reader.moments(&epochs, &train, cancel)?;
  let mut aim = vec![0.0; d];

  for &row in &train {
    for (sum, &value) in aim.iter_mut().zip(targets.row(target_of(row)?)) {
      *sum += value;
    }
  }

  let count = f64::from(u32::try_from(train.len()).unwrap_or(u32::MAX));
  for sum in &mut aim {
    *sum /= count;
  }

  // The moments of the standardised features and the centred targets, summed chunk by chunk in row order.
  let p = reader.width;
  let (mut gram, mut cross) = (vec![0.0; p * p], vec![0.0; p * d]);

  for chunk in train.chunks(CHUNK_ROWS) {
    cancel.check()?;

    let features = reader.standardised(&epochs, chunk, (&mean, &scale))?;
    let ft = transposed(&features, chunk.len(), p);
    let mut tt = vec![0.0; d * chunk.len()];

    for (at, &row) in chunk.iter().enumerate() {
      for (column, (&value, &centre)) in targets.row(target_of(row)?).iter().zip(&aim).enumerate() {
        tt[column * chunk.len() + at] = value - centre;
      }
    }

    add_product(&ft, &ft, chunk.len(), &mut gram);
    add_product(&ft, &tt, chunk.len(), &mut cross);
  }

  // Each strength solved once; the validation rows' mean cosine picks one, the first of any tie.
  let mut grid = Vec::with_capacity(RIDGE_FACTORS.len());
  let mut best: Option<(usize, f64, Vec<f64>, f64)> = None;

  for (at, factor) in RIDGE_FACTORS.into_iter().enumerate() {
    cancel.check()?;

    let ridge = factor * count;
    let map = ridge_from_moments(gram.clone(), &cross, p, ridge)?;
    let predicted = reader.predict(&epochs, &validation, (&mean, &scale), (&map, &aim))?;
    let cosine = mean_cosine(&predicted, d, &validation, |row| Ok(targets.row(target_of(row)?)))?;

    grid.push((ridge, cosine));

    if best.as_ref().is_none_or(|(_, _, _, score)| cosine > *score) {
      best = Some((at, ridge, map, cosine));
    }
  }

  let (at, ridge, map, _) = best.ok_or(VerdictError::Shape("no ridge strength was tried".into()))?;
  let edge = GridEdge::of(at, RIDGE_FACTORS.len());

  if let Some(edge) = edge {
    tracing::warn!(ridge, %edge, "the ridge strength chosen is the {edge} of the grid: the optimum may lie past it");
  }

  let everyone = readings.readings.all_rows();
  let predicted = Embeddings::new(reader.predict(&epochs, &everyone, (&mean, &scale), (&map, &aim))?, d)?;

  // Scored as a contrastive run's held-out report scores, on every gallery of `[eval]` with its floors.
  let spec = &inputs.spec;
  let model = ModelFit::declared(scorer.subjects(&[Role::Train, Role::Validation]));
  let normalised = Normalised::new(predicted.clone());
  let roled: Vec<usize> = everyone
    .iter()
    .copied()
    .filter(|&row| readings.roles[row].is_some())
    .collect();
  let mut cards = BTreeMap::new();

  for &gallery in &spec.recipe.eval.galleries {
    let ask = Ask {
      spec: gallery,
      queries: &test,
      candidates: if gallery.is_text() { &roled } else { &everyone },
      model: &model,
      resamples: spec.recipe.eval.resamples,
    };

    cards.insert(gallery.label(), scorer.card(store, ask, &normalised, cancel)?.key);
  }

  let report = RidgeReport {
    schema: RIDGE_SCHEMA.to_owned(),
    inputs: inputs.key,
    features: p,
    rows: [train.len(), validation.len(), test.len()],
    grid,
    ridge,
    edge,
    cards,
    floors_missing: scorer.missing(),
  };

  Ok((report, predicted))
}

/// Reads readings' word epochs as flat feature rows: packed through the fit, cut or zero-padded to one width.
struct Reader<'a> {
  /// The folded frame.
  frame: &'a Frame,
  /// The fit, clamp included.
  fitted: Option<&'a Fitted>,
  /// Features per reading: the first training epoch's samples times its channels.
  width: usize,
}

impl<'a> Reader<'a> {
  /// The reader of `frame` through `fitted`, its width the width of epoch `first`.
  ///
  /// # Errors
  ///
  /// The view's errors.
  fn new(frame: &'a Frame, fitted: Option<&'a Fitted>, first: u32) -> Result<Self, TrainError> {
    let mut batch = Batch::default();
    frame.pack(&[first], fitted, &mut batch)?;

    Ok(Self {
      frame,
      fitted,
      width: batch.epoch(0).len(),
    })
  }

  /// The features of `rows` (readings, whose epochs are `epochs`), row-major f64.
  ///
  /// # Errors
  ///
  /// The view's errors.
  fn features(&self, epochs: &[u32], rows: &[usize]) -> Result<Vec<f64>, TrainError> {
    let mut batch = Batch::default();
    let wanted: Vec<u32> = rows.iter().map(|&row| epochs[row]).collect();
    self.frame.pack(&wanted, self.fitted, &mut batch)?;

    let mut out = vec![0.0; rows.len() * self.width];

    for (at, row) in out.chunks_exact_mut(self.width).enumerate() {
      for (value, &sample) in row.iter_mut().zip(batch.epoch(at)) {
        *value = f64::from(sample);
      }
    }

    Ok(out)
  }

  /// Each feature's mean and inverse deviation over the training `rows` (a constant feature scales by zero).
  ///
  /// # Errors
  ///
  /// The view's errors, or the token's.
  fn moments(&self, epochs: &[u32], rows: &[usize], cancel: &Cancel) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let (mut sums, mut squares) = (vec![0.0; self.width], vec![0.0; self.width]);

    for chunk in rows.chunks(CHUNK_ROWS) {
      cancel.check()?;

      let features = self.features(epochs, chunk)?;

      // Each column summed over the chunk's rows in order: no value depends on the thread count.
      sums
        .par_iter_mut()
        .zip(squares.par_iter_mut())
        .enumerate()
        .with_min_len(COLUMNS_PER_TASK)
        .for_each(|(column, (sum, square))| {
          for row in features.chunks_exact(self.width) {
            *sum += row[column];
            *square += row[column] * row[column];
          }
        });
    }

    let count = f64::from(u32::try_from(rows.len()).unwrap_or(u32::MAX));
    let mean: Vec<f64> = sums.iter().map(|sum| sum / count).collect();
    let scale = squares
      .iter()
      .zip(&mean)
      .map(|(square, mean)| {
        let deviation = (square / count - mean * mean).max(0.0).sqrt();

        if deviation > 0.0 { deviation.recip() } else { 0.0 }
      })
      .collect();

    Ok((mean, scale))
  }

  /// The features of `rows`, standardised by `(mean, scale)`.
  ///
  /// # Errors
  ///
  /// The view's errors.
  fn standardised(
    &self,
    epochs: &[u32],
    rows: &[usize],
    (mean, scale): (&[f64], &[f64]),
  ) -> Result<Vec<f64>, TrainError> {
    let mut features = self.features(epochs, rows)?;

    features.par_chunks_mut(self.width).for_each(|row| {
      for ((value, &mean), &scale) in row.iter_mut().zip(mean).zip(scale) {
        *value = (*value - mean) * scale;
      }
    });

    Ok(features)
  }

  /// `rows` predicted by the map `W^T` (d rows of the width) plus the target mean, row-major f64.
  ///
  /// # Errors
  ///
  /// The view's errors.
  fn predict(
    &self,
    epochs: &[u32],
    rows: &[usize],
    standard: (&[f64], &[f64]),
    (map, aim): (&[f64], &[f64]),
  ) -> Result<Vec<f64>, TrainError> {
    let d = aim.len();
    let mut out = Vec::with_capacity(rows.len() * d);

    for chunk in rows.chunks(CHUNK_ROWS) {
      let features = self.standardised(epochs, chunk, standard)?;
      let mut predicted = vec![0.0; chunk.len() * d];

      gemm_abt(&features, map, self.width, &mut predicted);

      for row in predicted.chunks_exact_mut(d) {
        row.iter_mut().zip(aim).for_each(|(value, &centre)| *value += centre);
      }

      out.extend(predicted);
    }

    Ok(out)
  }
}

/// `values` (rows of `columns`, row-major) transposed: `columns` rows of `rows`.
fn transposed(values: &[f64], rows: usize, columns: usize) -> Vec<f64> {
  (0..columns)
    .into_par_iter()
    .flat_map_iter(|column| (0..rows).map(move |row| values[row * columns + column]))
    .collect()
}

/// Adds `lhs rhs^T` (rows of `depth` each) to `sum`.
fn add_product(lhs: &[f64], rhs: &[f64], depth: usize, sum: &mut [f64]) {
  let mut product = vec![0.0; sum.len()];
  gemm_abt(lhs, rhs, depth, &mut product);

  sum.par_iter_mut().zip(&product).for_each(|(sum, &value)| *sum += value);
}

/// The mean cosine between each row of `predicted` (rows of `d`, in the order of `rows`) and its target.
///
/// # Errors
///
/// The error of finding a target.
fn mean_cosine<'t>(
  predicted: &[f64],
  d: usize,
  rows: &[usize],
  target: impl Fn(usize) -> Result<&'t [f64], TrainError>,
) -> Result<f64, TrainError> {
  let mut total = 0.0;

  for (values, &row) in predicted.chunks_exact(d).zip(rows) {
    let aim = target(row)?;
    let dot: f64 = values.iter().zip(aim).map(|(a, b)| a * b).sum();
    let norms = values.iter().map(|v| v * v).sum::<f64>().sqrt() * aim.iter().map(|v| v * v).sum::<f64>().sqrt();

    total += if norms > 0.0 { dot / norms } else { 0.0 };
  }

  Ok(total / f64::from(u32::try_from(rows.len().max(1)).unwrap_or(u32::MAX)))
}
