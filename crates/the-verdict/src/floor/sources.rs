//! The score sources behind each floor.

use std::collections::HashMap;
use std::ops::Range;

use super::{PieceCounts, SignatureKind};
use crate::gallery::within;
use crate::stats::as_f64;
use crate::{Cosine, Embeddings, Gallery, ScoreSource, VerdictError};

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

/// Cosine on features standardised with the per-dimension mean and deviation (population, NaN ignored) of the
/// train rows; missing values become 0 after standardising.
pub(super) fn features(gallery: &Gallery, values: &Embeddings, train: &[usize]) -> Result<Cosine, VerdictError> {
  let dim = values.dim();

  if let Some(row) = train.iter().find(|&&row| row >= values.len()) {
    return Err(VerdictError::Shape(format!(
      "train row {row} is past the {} feature rows",
      values.len()
    )));
  }

  // Two passes per dimension (mean, then squared deviations), so large offsets do not cancel the variance.
  let moments: Vec<(f64, f64)> = (0..dim)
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

  let standardise = |rows: &[u32]| -> Result<Embeddings, VerdictError> {
    let mut data = Vec::with_capacity(rows.len() * dim);

    for &row in rows {
      let row = row as usize;

      if row >= values.len() {
        return Err(VerdictError::Shape(format!(
          "reading {row} is past the {} feature rows",
          values.len()
        )));
      }

      data.extend(
        values
          .row(row)
          .iter()
          .zip(&moments)
          .map(|(&value, &(mean, deviation))| {
            let z = (value - mean) / deviation;

            if z.is_nan() { 0.0 } else { z }
          }),
      );
    }

    Embeddings::new(data, dim)
  };

  Cosine::from_rows(
    standardise(gallery.query_rows())?,
    standardise(gallery.universe_rows())?,
  )
}
