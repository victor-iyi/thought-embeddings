//! [`Space`]: a run's embedded rows with their labels, as every read-out takes them.

use rayon::prelude::*;
use the_store::Key;
use the_verdict::draw_sorted;

use crate::LensError;
use crate::labels::Labels;

// A read-out holds the rows it reads in f64: 50 000 rows of 1 024 values are 400 MB, the most a lens takes at once.
/// The most rows of one role a read-out reads; above it, a seeded draw of this many, in row order.
pub const MAX_SPACE_ROWS: usize = 50_000;

/// The seed of the draw above [`MAX_SPACE_ROWS`].
const DRAW_SEED: u64 = 0x5bace;

/// A run's embedded rows and their labels, row `i` of each the same reading.
///
/// # Examples
///
/// ```
/// use the_lens::labels::{Dicts, Labels, LabelsHead};
/// use the_lens::space::Space;
/// use the_store::Key;
///
/// let labels = Labels {
///   head: LabelsHead {
///     schema: "the.lens.labels/1".into(),
///     embeddings: Key::from_bytes([1; 32]),
///     readings: Key::from_bytes([2; 32]),
///     dataset: vec!["demo".into()],
///     columns: Vec::new(),
///     gaze: None,
///   },
///   rows: vec![[0, 0, 0, 0, 0, u32::MAX], [1, 2, 0, 0, 0, u32::MAX]].into(),
///   n_words: vec![1, 1],
///   first_fixation: None,
///   sentence: None,
///   dicts: Dicts { role: vec!["train".into(), "validation".into(), "test".into()], ..Dicts::default() },
/// };
///
/// let space = Space::new(Key::from_bytes([3; 32]), labels, vec![1.0, 0.0, 0.0, 1.0], 2)?;
///
/// assert_eq!(space.rows_of(Some("test")), [1]);
/// assert_eq!(space.gather(&[1]), [0.0, 1.0]);
/// # Ok::<(), the_lens::LensError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Space {
  /// The `train.embeddings` artifact.
  pub embeddings: Key,
  /// The `lens.labels` artifact.
  pub labels_key: Key,
  /// The labels.
  pub labels: Labels,
  /// Values per row.
  pub dim: usize,
  /// The rows, row-major.
  vectors: Vec<f32>,
}

impl Space {
  /// The rows `vectors` (each `dim` values) of `train.embeddings` with their `labels`, stored under `labels_key`.
  ///
  /// # Errors
  ///
  /// [`LensError::NotApplicable`] when the labels do not label these embeddings or the rows do not count alike.
  ///
  /// # Examples
  ///
  /// See [`Space`].
  pub fn new(labels_key: Key, labels: Labels, vectors: Vec<f32>, dim: usize) -> Result<Self, LensError> {
    if dim == 0 || vectors.len() != labels.len() * dim {
      return Err(LensError::NotApplicable(format!(
        "{} values of width {dim} for {} labelled rows",
        vectors.len(),
        labels.len()
      )));
    }

    Ok(Self {
      embeddings: labels.head.embeddings,
      labels_key,
      labels,
      dim,
      vectors,
    })
  }

  /// The same space with its labels stored under `labels_key`.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_lens::space::Space;
  /// # fn demo(space: Space) {
  /// let space = space.with_labels_key(the_store::Key::from_bytes([9; 32]));
  /// assert_eq!(space.labels_key, the_store::Key::from_bytes([9; 32]));
  /// # }
  /// ```
  #[must_use]
  pub fn with_labels_key(self, labels_key: Key) -> Self {
    Self { labels_key, ..self }
  }

  /// The rows of `role` (every row for `None`), at most [`MAX_SPACE_ROWS`] of them, in row order.
  ///
  /// # Examples
  ///
  /// See [`Space`].
  #[must_use]
  pub fn rows_of(&self, role: Option<&str>) -> Vec<usize> {
    draw_sorted(self.labels.rows_of(role), MAX_SPACE_ROWS, DRAW_SEED)
  }

  /// The values of `rows`, row-major, in f64.
  ///
  /// # Panics
  ///
  /// When a row is past the rows.
  ///
  /// # Examples
  ///
  /// See [`Space`].
  #[must_use]
  pub fn gather(&self, rows: &[usize]) -> Vec<f64> {
    rows
      .par_iter()
      .flat_map_iter(|&row| {
        self.vectors[row * self.dim..(row + 1) * self.dim]
          .iter()
          .map(|&value| f64::from(value))
      })
      .collect()
  }
}
