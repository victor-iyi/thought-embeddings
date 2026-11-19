//! Scores of queries against a gallery's universe: cosine over embeddings, or a matrix the caller computed.

mod cosine;
mod gemm;

#[cfg(test)]
mod tests;

use std::ops::Range;

pub use cosine::{Cosine, Normalised};
pub(crate) use gemm::gemm_abt;
use rayon::prelude::*;

use crate::{Gallery, VerdictError};

/// Values hashed per batch by [`Embeddings::digest`].
const DIGEST_BATCH: usize = 8192;

/// The norm guard of cosine scoring: rows are divided by `||x|| + 1e-12`, so a zero row scores 0 against all.
pub const NORM_EPSILON: f64 = 1e-12;

/// Row vectors in f64, row-major: one row per reading, text or item.
///
/// # Examples
///
/// ```
/// use the_verdict::Embeddings;
///
/// let embeddings = Embeddings::from_f32(&[1.0, 0.0, 0.0, 2.0], 2)?;
///
/// assert_eq!(embeddings.len(), 2);
/// assert_eq!(embeddings.row(1), &[0.0, 2.0]);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Embeddings {
  /// The values, row-major.
  data: Vec<f64>,
  /// Values per row.
  dim: usize,
}

impl Embeddings {
  /// Wraps row-major values of `dim` per row.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when `dim` is 0 or the values are not whole rows.
  pub fn new(data: Vec<f64>, dim: usize) -> Result<Self, VerdictError> {
    if dim == 0 || !data.len().is_multiple_of(dim) {
      return Err(VerdictError::Shape(format!(
        "{} values are not whole rows of {dim}",
        data.len()
      )));
    }

    Ok(Self { data, dim })
  }

  /// Widens row-major f32 values to f64.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when `dim` is 0 or the values are not whole rows.
  pub fn from_f32(data: &[f32], dim: usize) -> Result<Self, VerdictError> {
    Self::new(data.iter().copied().map(f64::from).collect(), dim)
  }

  /// The number of rows.
  #[must_use]
  pub fn len(&self) -> usize {
    self.data.len() / self.dim
  }

  /// Whether there are no rows.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.data.is_empty()
  }

  /// Values per row.
  #[must_use]
  pub fn dim(&self) -> usize {
    self.dim
  }

  /// Row `row`.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Embeddings::len`].
  #[must_use]
  pub fn row(&self, row: usize) -> &[f64] {
    &self.data[row * self.dim..(row + 1) * self.dim]
  }

  /// Every value, row-major.
  #[must_use]
  pub fn as_slice(&self) -> &[f64] {
    &self.data
  }

  /// The rows `rows`, in that order, as a new matrix.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a row is out of range.
  pub fn gather(&self, rows: impl IntoIterator<Item = usize>) -> Result<Self, VerdictError> {
    let rows = rows.into_iter();

    // Exact when the iterator knows its length, so the matrix is allocated once, not grown by doubling.
    let mut data = Vec::with_capacity(rows.size_hint().0 * self.dim);

    for row in rows {
      if row >= self.len() {
        return Err(VerdictError::Shape(format!(
          "row {row} is past the {} embeddings",
          self.len()
        )));
      }

      data.extend_from_slice(self.row(row));
    }

    Ok(Self { data, dim: self.dim })
  }

  /// Whether each of `rows` holds only finite values, in the order given.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a row is out of range.
  pub fn finite_rows(&self, rows: &[u32]) -> Result<Vec<bool>, VerdictError> {
    if let Some(&row) = rows.iter().find(|&&row| row as usize >= self.len()) {
      return Err(VerdictError::Shape(format!(
        "row {row} is past the {} embeddings",
        self.len()
      )));
    }

    Ok(
      rows
        .par_iter()
        .map(|&row| self.row(row as usize).iter().all(|value| value.is_finite()))
        .collect(),
    )
  }

  /// The rows holding NaN or infinity, in order.
  #[must_use]
  pub fn non_finite_rows(&self) -> Vec<usize> {
    self
      .data
      .par_chunks_exact(self.dim)
      .enumerate()
      .filter(|(_, row)| !row.iter().all(|value| value.is_finite()))
      .map(|(row, _)| row)
      .collect()
  }

  /// Every row divided by its L2 norm plus `epsilon`, in a copy; with `epsilon` 0, zero rows stay zero.
  ///
  /// [`Embeddings::normalise`] does the same in place when the matrix is not needed afterwards.
  #[must_use]
  pub fn normalised(&self, epsilon: f64) -> Self {
    self.clone().normalise(epsilon)
  }

  /// Every row divided by its L2 norm plus `epsilon`, in place; with `epsilon` 0, zero rows stay zero.
  ///
  /// Rows are independent, so the work splits over the caller's rayon pool without changing any value.
  #[must_use]
  pub fn normalise(mut self, epsilon: f64) -> Self {
    self.data.par_chunks_exact_mut(self.dim).for_each(|row| {
      let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt() + epsilon;

      if norm != 0.0 {
        for value in row.iter_mut() {
          *value /= norm;
        }
      }
    });

    self
  }

  /// A digest of the values and the row width, 64 hex characters: equal for equal matrices.
  #[must_use]
  pub fn digest(&self) -> String {
    let mut hasher = blake3::Hasher::new();

    self.hash_into(&mut hasher);

    hasher.finalize().to_hex().to_string()
  }

  /// Feeds the width, then every value's bits (little-endian, row-major), to `hasher`.
  pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
    hasher.update(&(self.dim as u64).to_le_bytes());

    // Fixed-size batches: one `update` per value would spend more on calls than on hashing.
    let mut bytes = Vec::with_capacity(8 * DIGEST_BATCH);

    for batch in self.data.chunks(DIGEST_BATCH) {
      bytes.clear();
      bytes.extend(batch.iter().flat_map(|value| value.to_bits().to_le_bytes()));
      hasher.update(&bytes);
    }
  }
}

/// Where a ranking's scores come from: one block of a gallery's queries against its whole universe at a time.
pub trait ScoreSource: Sync {
  /// Writes the scores of the gallery's queries `queries` against every universe entry into `out`, row-major
  /// (`queries.len()` rows of [`Gallery::universe_len`]); higher is better, NaN ranks last.
  ///
  /// `queries` lies within [`ScoreSource::shape`]'s rows and `out` holds exactly `queries.len()` rows of its
  /// columns: [`rank`](crate::rank) checks the shape before it fills anything.
  fn fill(&self, queries: Range<usize>, out: &mut [f64]);

  /// The rows (queries) and columns (universe entries) this source scores.
  fn shape(&self) -> (usize, usize);

  /// Checks that the source scores exactly `gallery`'s queries against its universe.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when the rows or columns differ from the gallery's query and universe counts.
  fn check(&self, gallery: &Gallery) -> Result<(), VerdictError> {
    let (rows, columns) = self.shape();

    if rows != gallery.query_count() || columns != gallery.universe_len() {
      return Err(VerdictError::Shape(format!(
        "scores for {rows} queries and {columns} candidates, a gallery of {} queries and {} candidates",
        gallery.query_count(),
        gallery.universe_len()
      )));
    }

    Ok(())
  }
}

/// A score matrix the caller computed (a decoder's likelihoods, say): one row per gallery query, in
/// [`Gallery::query_rows`] order, one column per universe entry.
///
/// [`rank`](crate::rank) refuses a matrix of another shape than its gallery.
///
/// # Examples
///
/// ```
/// use the_verdict::{Precomputed, ScoreSource};
///
/// let matrix = Precomputed::new(vec![0.1, 0.9, 0.5, 0.2], 2)?;
/// let mut out = vec![0.0; 2];
/// matrix.fill(1..2, &mut out);
///
/// assert_eq!(out, vec![0.5, 0.2]);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Precomputed {
  /// The scores, row-major.
  values: Vec<f64>,
  /// Columns per row.
  columns: usize,
}

impl Precomputed {
  /// Wraps a row-major matrix of `columns` per row.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when `columns` is 0 or the values are not whole rows.
  pub fn new(values: Vec<f64>, columns: usize) -> Result<Self, VerdictError> {
    if columns == 0 || !values.len().is_multiple_of(columns) {
      return Err(VerdictError::Shape(format!(
        "{} scores are not whole rows of {columns}",
        values.len()
      )));
    }

    Ok(Self { values, columns })
  }
}

impl ScoreSource for Precomputed {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    out.copy_from_slice(&self.values[queries.start * self.columns..queries.end * self.columns]);
  }

  fn shape(&self) -> (usize, usize) {
    (self.values.len() / self.columns, self.columns)
  }
}
