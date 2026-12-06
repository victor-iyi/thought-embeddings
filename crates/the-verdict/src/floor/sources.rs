//! The score sources behind each floor.

use std::collections::HashMap;
use std::ops::Range;

use rayon::prelude::*;

use super::ridge::{ridge_solve, transposed};
use super::{PieceCounts, SignatureKind, TextTargets, features_to_text_rows};
use crate::gallery::within;
use crate::score::gemm_abt;
use crate::stats::as_f64;
use crate::{Cosine, Embeddings, Gallery, ScoreSource, VerdictError, WordFacts};

/// Scores 1 when two lengths, both known, are within the tolerance.
pub(super) struct Length {
  /// Each query's length in the gallery's unit, NaN when unknown.
  queries: Vec<f64>,
  /// Each universe entry's length, NaN when unknown.
  universe: Vec<f64>,
  /// The tolerance.
  tol: u32,
}

impl Length {
  /// The length floor of `gallery` at `tol`.
  pub(super) fn new(gallery: &Gallery, tol: u32) -> Self {
    let unknown = |length: Option<f64>| length.unwrap_or(f64::NAN);

    Self {
      queries: (0..gallery.query_count())
        .map(|query| unknown(gallery.query_length(query)))
        .collect(),
      universe: (0..gallery.universe_len())
        .map(|candidate| unknown(gallery.universe_length(candidate)))
        .collect(),
      tol,
    }
  }
}

impl ScoreSource for Length {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    for (query, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      for (score, &length) in row.iter_mut().zip(&self.universe) {
        *score = f64::from(u8::from(within(self.queries[query], length, self.tol)));
      }
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}

/// Scores each candidate by its word's training frequency, the same for every query.
pub(super) struct Frequency {
  /// The number of queries.
  queries: usize,
  /// Each universe entry's `ln(1 + count)`.
  universe: Vec<f64>,
}

impl Frequency {
  /// The frequency floor of `gallery` under `words`.
  pub(super) fn new(gallery: &Gallery, words: &WordFacts) -> Self {
    Self {
      queries: gallery.query_count(),
      universe: (0..gallery.universe_len())
        .map(|candidate| {
          as_f64(usize::try_from(words.frequency(gallery.universe_stimulus(candidate))).unwrap_or(usize::MAX)).ln_1p()
        })
        .collect(),
    }
  }
}

impl ScoreSource for Frequency {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    for (_, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      row.copy_from_slice(&self.universe);
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries, self.universe.len())
  }
}

/// Scores 1 when two words' character counts, both known, are within the tolerance.
pub(super) struct Characters {
  /// Each query's word length in characters, NaN when unknown.
  queries: Vec<f64>,
  /// Each universe entry's, NaN when unknown.
  universe: Vec<f64>,
  /// The tolerance.
  tol: u32,
}

impl Characters {
  /// The character floor of `gallery` under `words` at `tol`.
  pub(super) fn new(gallery: &Gallery, words: &WordFacts, tol: u32) -> Self {
    let length = |stimulus: u64| words.characters(stimulus).map_or(f64::NAN, f64::from);

    Self {
      queries: (0..gallery.query_count())
        .map(|query| length(gallery.query_stimulus(query)))
        .collect(),
      universe: (0..gallery.universe_len())
        .map(|candidate| length(gallery.universe_stimulus(candidate)))
        .collect(),
      tol,
    }
  }
}

impl ScoreSource for Characters {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    for (query, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      for (score, &length) in row.iter_mut().zip(&self.universe) {
        *score = f64::from(u8::from(within(self.queries[query], length, self.tol)));
      }
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}

/// Scores 1 when a candidate was presented at the query's own place, both known.
pub(super) struct Position {
  /// Each query's presentation place.
  queries: Vec<Option<u64>>,
  /// Each universe entry's place; `None` for every text.
  universe: Vec<Option<u64>>,
}

impl Position {
  /// The position floor of `gallery`.
  pub(super) fn new(gallery: &Gallery) -> Self {
    Self {
      queries: (0..gallery.query_count())
        .map(|query| gallery.query_place(query))
        .collect(),
      universe: (0..gallery.universe_len())
        .map(|candidate| gallery.universe_place(candidate))
        .collect(),
    }
  }
}

impl ScoreSource for Position {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    for (query, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      let own = self.queries[query];

      for (score, &place) in row.iter_mut().zip(&self.universe) {
        *score = f64::from(u8::from(own.is_some() && place == own));
      }
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}

/// Scores 1 when two stimuli share a piece signature, both known.
pub(super) struct Signature {
  /// Each query's signature class, `None` when its stimulus has no counts.
  queries: Vec<Option<u32>>,
  /// Each universe entry's signature class.
  universe: Vec<Option<u32>>,
}

impl Signature {
  /// The `kind` signature floor of `gallery`.
  pub(super) fn new(gallery: &Gallery, pieces: &PieceCounts, kind: SignatureKind) -> Self {
    let mut classes: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut class = |stimulus: u64| {
      let signature = pieces.signature(stimulus, kind)?;
      let next = u32::try_from(classes.len()).unwrap_or(u32::MAX);

      Some(*classes.entry(signature).or_insert(next))
    };

    let queries = (0..gallery.query_count())
      .map(|query| class(gallery.query_stimulus(query)))
      .collect();
    let universe = (0..gallery.universe_len())
      .map(|candidate| class(gallery.universe_stimulus(candidate)))
      .collect();

    Self { queries, universe }
  }
}

impl ScoreSource for Signature {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    for (query, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      let own = self.queries[query];

      for (score, &class) in row.iter_mut().zip(&self.universe) {
        *score = f64::from(u8::from(own.is_some() && class == own));
      }
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}

/// Per-dimension means and deviations fitted on train rows: what standardises a brain-free feature table.
pub(crate) struct Standard {
  /// Each dimension's (mean, deviation); a deviation of 0 or a dimension with no value is kept at scale 1.
  moments: Vec<(f64, f64)>,
}

impl Standard {
  /// The mean and deviation (population, NaN ignored) of each dimension of `values` over the `train` rows.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a train row is past the table.
  pub(crate) fn fit(values: &Embeddings, train: &[usize]) -> Result<Self, VerdictError> {
    if let Some(row) = train.iter().find(|&&row| row >= values.len()) {
      return Err(VerdictError::Shape(format!(
        "train row {row} is past the {} feature rows",
        values.len()
      )));
    }

    // Two passes per dimension (mean, then squared deviations), so large offsets do not cancel the variance. The
    // dimensions are independent, each summed in train order, and collected in order: no thread count changes a bit.
    let moments = (0..values.dim())
      .into_par_iter()
      .map(|column| {
        let present = || {
          train
            .iter()
            .map(|&row| values.row(row)[column])
            .filter(|value| !value.is_nan())
        };
        let count = present().count();

        if count == 0 {
          return (0.0, 1.0);
        }

        let mean = present().sum::<f64>() / as_f64(count);
        let deviation = (present().map(|value| (value - mean).powi(2)).sum::<f64>() / as_f64(count)).sqrt();

        (mean, if deviation > 0.0 { deviation } else { 1.0 })
      })
      .collect();

    Ok(Self { moments })
  }

  /// The `rows` of `values` standardised, row-major; a missing value becomes 0.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a row is past the table.
  pub(crate) fn apply(
    &self,
    values: &Embeddings,
    rows: impl ExactSizeIterator<Item = usize>,
  ) -> Result<Vec<f64>, VerdictError> {
    let rows: Vec<usize> = rows.collect();

    if let Some(row) = rows.iter().find(|&&row| row >= values.len()) {
      return Err(VerdictError::Shape(format!(
        "reading {row} is past the {} feature rows",
        values.len()
      )));
    }

    // Each output row is its own: written in place, in the order asked, on the caller's pool.
    let mut data = vec![0.0; rows.len() * values.dim()];

    data
      .par_chunks_exact_mut(values.dim())
      .zip(rows.par_iter())
      .for_each(|(out, &row)| {
        for ((slot, &value), &(mean, deviation)) in out.iter_mut().zip(values.row(row)).zip(&self.moments) {
          let z = (value - mean) / deviation;

          *slot = if z.is_nan() { 0.0 } else { z };
        }
      });

    Ok(data)
  }
}

/// Cosine on features standardised with the per-dimension mean and deviation (population, NaN ignored) of the
/// train rows; missing values become 0 after standardising.
pub(super) fn features(gallery: &Gallery, values: &Embeddings, train: &[usize]) -> Result<Cosine, VerdictError> {
  let standard = Standard::fit(values, train)?;
  let standardise = |rows: &[u32]| -> Result<Embeddings, VerdictError> {
    Embeddings::new(
      standard.apply(values, rows.iter().map(|&row| row as usize))?,
      values.dim(),
    )
  };

  Cosine::from_rows(
    standardise(gallery.query_rows())?,
    standardise(gallery.universe_rows())?,
  )
}

/// Cosine between each query's mapped features and the gallery's texts: the features standardised on the train rows
/// as [`features`] does, mapped by a ridge regression fitted on the train readings that read a text.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the features are not one row per reading, a row is past them, a labelled train
/// reading's text or a candidate text has no vector, or fewer train readings read a text than there are features;
/// the errors of [`ridge_solve`] and [`Cosine::from_rows`].
pub(super) fn features_to_text(
  gallery: &Gallery,
  values: &Embeddings,
  targets: &TextTargets<'_>,
  train: &[usize],
  ridge: f64,
) -> Result<Cosine, VerdictError> {
  let (dim, width) = (values.dim(), targets.texts.vectors.dim());

  if values.len() != targets.readings.len() {
    return Err(VerdictError::Shape(format!(
      "{} feature rows for {} readings",
      values.len(),
      targets.readings.len()
    )));
  }

  let standard = Standard::fit(values, train)?;
  let texts: HashMap<u64, usize> = targets
    .texts
    .ids
    .iter()
    .enumerate()
    .map(|(row, &id)| (id, row))
    .collect();
  let text_of = |stimulus: u64| {
    texts
      .get(&stimulus)
      .map(|&row| targets.texts.vectors.row(row))
      .ok_or_else(|| VerdictError::Shape(format!("text {stimulus:016x} has no vector")))
  };

  // Every train reading that read a text must have its text's vector.
  let fitted =
    features_to_text_rows(targets.readings, train, dim).map_err(|refusal| VerdictError::Shape(refusal.to_string()))?;

  let mut aims = Vec::with_capacity(fitted.len() * width);

  for &row in &fitted {
    aims.extend_from_slice(text_of(targets.readings.stimulus(row))?);
  }

  let n = fitted.len();
  let ft = transposed(&standard.apply(values, fitted.iter().copied())?, n, dim);
  let tt = transposed(&aims, n, width);
  let map = ridge_solve(&ft, &tt, n, ridge)?;

  let queries = standard.apply(values, gallery.query_rows().iter().map(|&row| row as usize))?;
  let mut predicted = vec![0.0; gallery.query_count() * width];

  gemm_abt(&queries, &map, dim, &mut predicted);

  let mut universe = Vec::with_capacity(gallery.universe_len() * width);

  for candidate in 0..gallery.universe_len() {
    universe.extend_from_slice(text_of(gallery.universe_stimulus(candidate))?);
  }

  Cosine::from_rows(Embeddings::new(predicted, width)?, Embeddings::new(universe, width)?)
}
