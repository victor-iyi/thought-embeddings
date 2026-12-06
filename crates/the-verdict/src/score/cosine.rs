//! [`Cosine`] scores over L2-normalised rows, and [`Normalised`]: a vector set normalised once and shared by every
//! fold of a sweep.

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;

use super::{Embeddings, NORM_EPSILON, ScoreSource, gemm_abt};
use crate::{EmbeddingSide, Gallery, VerdictError};

/// A vector set normalised once ([`NORM_EPSILON`]), with its digest and which rows are finite, cheap to clone.
///
/// A sweep over folds scores one archive many times. Each fold's universe is the same normalised matrix, so
/// [`Cosine::from_normalised`] shares it rather than gathering and normalising it again; only the fold's own
/// queries are copied.
///
/// # Examples
///
/// ```
/// use the_verdict::{Embeddings, Normalised};
///
/// let vectors = Normalised::new(Embeddings::new(vec![3.0, 4.0, 0.0, 2.0], 2)?);
///
/// assert_eq!(vectors.len(), 2);
/// assert!((vectors.vectors().row(0)[0] - 0.6).abs() < 1e-9);
/// assert_eq!(vectors.digest().len(), 64);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Normalised {
  /// The shared state.
  inner: Arc<Prepared>,
}

/// What [`Normalised`] holds.
#[derive(Debug)]
struct Prepared {
  /// The rows, each divided by its norm plus [`NORM_EPSILON`].
  vectors: Embeddings,
  /// Whether each row held only finite values before it was normalised.
  finite: Vec<bool>,
  /// The digest of the values as given, before normalising.
  digest: String,
}

impl Normalised {
  /// Normalises `vectors` in place and records their digest and which rows are finite.
  #[must_use]
  pub fn new(vectors: Embeddings) -> Self {
    let digest = vectors.digest();
    let finite = vectors
      .data
      .par_chunks_exact(vectors.dim)
      .map(|row| row.iter().all(|value| value.is_finite()))
      .collect();

    Self {
      inner: Arc::new(Prepared {
        vectors: vectors.normalise(NORM_EPSILON),
        finite,
        digest,
      }),
    }
  }

  /// The normalised rows.
  #[must_use]
  pub fn vectors(&self) -> &Embeddings {
    &self.inner.vectors
  }

  /// The number of rows.
  #[must_use]
  pub fn len(&self) -> usize {
    self.inner.vectors.len()
  }

  /// Whether there are no rows.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.inner.vectors.is_empty()
  }

  /// A digest of the values as they were given, before normalising: the identity of the archive's vectors.
  #[must_use]
  pub fn digest(&self) -> &str {
    &self.inner.digest
  }
}

/// A gallery's universe as a cosine holds it: its own matrix, or the whole of a shared one.
#[derive(Clone, Debug)]
enum Universe {
  /// Gathered and normalised for this gallery.
  Owned(Embeddings),
  /// The shared matrix itself: the gallery's universe is every row of it, in order.
  Shared(Normalised),
}

impl Universe {
  /// The values, row-major.
  fn as_slice(&self) -> &[f64] {
    match self {
      Self::Owned(vectors) => vectors.as_slice(),
      Self::Shared(vectors) => vectors.vectors().as_slice(),
    }
  }

  /// The number of rows.
  fn len(&self) -> usize {
    match self {
      Self::Owned(vectors) => vectors.len(),
      Self::Shared(vectors) => vectors.len(),
    }
  }
}

/// Cosine similarity on L2-normalised rows ([`NORM_EPSILON`]), in f64: a block of queries times the universe as one
/// dense product.
///
/// # Examples
///
/// ```
/// use the_verdict::{Cosine, Embeddings, Gallery, GallerySpec, ReadingColumns, Readings, ScoreSource};
///
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 1, 1],
///   task: vec![0; 3],
///   stimulus: vec![1, 1, 2],
///   length: vec![0; 3],
///   recording: None,
/// })?;
/// let embeddings = Embeddings::new(vec![1.0, 0.0, 2.0, 0.0, 0.0, 1.0], 2)?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
///
/// let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
/// let mut scores = vec![0.0; gallery.universe_len()];
/// cosine.fill(0..1, &mut scores);
///
/// assert!((scores[1] - 1.0).abs() < 1e-9, "same direction");
/// assert!(scores[2].abs() < 1e-12, "orthogonal");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Cosine {
  /// The gallery's queries, normalised, in query order.
  queries: Embeddings,
  /// The gallery's universe, normalised, in universe order.
  universe: Universe,
}

impl Cosine {
  /// Cosine scores for `gallery`: query vectors are rows of `query_vectors` at the gallery's query rows, universe
  /// vectors are rows of `universe_vectors` at its universe rows (the same reading embeddings for a reader gallery,
  /// the text embeddings for a text gallery).
  ///
  /// A row holding NaN or infinity is refused: it would score NaN against every candidate and rank last, a silent
  /// miss. [`Gallery::without_non_finite`] drops such rows and counts them in the basis. Only the gallery's rows are
  /// copied, and each is normalised in place, so the vectors are held once here.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a row is out of range or the two widths differ; [`VerdictError::NonFinite`] when
  /// a query's or a candidate's vector is not finite.
  pub fn new(
    gallery: &Gallery,
    query_vectors: &Embeddings,
    universe_vectors: &Embeddings,
  ) -> Result<Self, VerdictError> {
    check_widths(query_vectors.dim(), universe_vectors.dim())?;

    refuse_non_finite(EmbeddingSide::Query, query_vectors, gallery.query_rows())?;
    refuse_non_finite(EmbeddingSide::Candidate, universe_vectors, gallery.universe_rows())?;

    let queries = query_vectors.gather(gallery.query_rows().iter().map(|&row| row as usize))?;
    let universe = universe_vectors.gather(gallery.universe_rows().iter().map(|&row| row as usize))?;

    Ok(Self {
      queries: queries.normalise(NORM_EPSILON),
      universe: Universe::Owned(universe.normalise(NORM_EPSILON)),
    })
  }

  /// Cosine scores for `gallery` from vectors normalised once: the same scores as [`Cosine::new`] on the same
  /// vectors, without gathering or normalising the universe again.
  ///
  /// A gallery whose universe is every row of `universe_vectors`, in order (a reader gallery over all readings),
  /// shares the matrix; any other universe is gathered from it. Only the queries are copied.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a row is out of range or the two widths differ; [`VerdictError::NonFinite`] when
  /// a query's or a candidate's vector was not finite.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{Cosine, Embeddings, Gallery, GallerySpec, Normalised, ReadingColumns, Readings, ScoreSource};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 1, 1],
  ///   task: vec![0; 3],
  ///   stimulus: vec![1, 1, 2],
  ///   length: vec![0; 3],
  ///   recording: None,
  /// })?;
  /// let embeddings = Embeddings::new(vec![1.0, 0.0, 2.0, 0.0, 0.0, 1.0], 2)?;
  /// let shared = Normalised::new(embeddings.clone());
  ///
  /// // Each fold shares the normalised matrix; only its queries are copied.
  /// for held_out in 0..2 {
  ///   let gallery =
  ///     Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(held_out), &readings.all_rows())?;
  ///   let fresh = Cosine::new(&gallery, &embeddings, &embeddings)?;
  ///   let reused = Cosine::from_normalised(&gallery, &shared, &shared)?;
  ///
  ///   let (mut a, mut b) = (vec![0.0; gallery.universe_len()], vec![0.0; gallery.universe_len()]);
  ///   fresh.fill(0..1, &mut a);
  ///   reused.fill(0..1, &mut b);
  ///   assert_eq!(a, b);
  /// }
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn from_normalised(
    gallery: &Gallery,
    query_vectors: &Normalised,
    universe_vectors: &Normalised,
  ) -> Result<Self, VerdictError> {
    check_widths(query_vectors.vectors().dim(), universe_vectors.vectors().dim())?;

    refuse_flagged(EmbeddingSide::Query, &query_vectors.inner.finite, gallery.query_rows())?;
    refuse_flagged(
      EmbeddingSide::Candidate,
      &universe_vectors.inner.finite,
      gallery.universe_rows(),
    )?;

    let queries = query_vectors
      .vectors()
      .gather(gallery.query_rows().iter().map(|&row| row as usize))?;

    let rows = gallery.universe_rows();
    let whole = rows.len() == universe_vectors.len() && rows.iter().enumerate().all(|(at, &row)| row as usize == at);
    let universe = if whole {
      Universe::Shared(universe_vectors.clone())
    } else {
      Universe::Owned(
        universe_vectors
          .vectors()
          .gather(rows.iter().map(|&row| row as usize))?,
      )
    };

    Ok(Self { queries, universe })
  }

  /// Cosine scores between already gathered vectors: `queries` in the gallery's query order and `universe` in its
  /// universe order, normalised here in place.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when the two widths differ; [`VerdictError::NonFinite`] when a vector is not finite.
  pub fn from_rows(queries: Embeddings, universe: Embeddings) -> Result<Self, VerdictError> {
    check_widths(queries.dim(), universe.dim())?;

    for (side, vectors) in [(EmbeddingSide::Query, &queries), (EmbeddingSide::Candidate, &universe)] {
      let bad = vectors.non_finite_rows();

      if let Some(&first) = bad.first() {
        return Err(VerdictError::NonFinite {
          side,
          count: bad.len(),
          first: u32::try_from(first).unwrap_or(u32::MAX),
        });
      }
    }

    Ok(Self {
      queries: queries.normalise(NORM_EPSILON),
      universe: Universe::Owned(universe.normalise(NORM_EPSILON)),
    })
  }
}

/// Refuses two matrices of different widths.
fn check_widths(queries: usize, universe: usize) -> Result<(), VerdictError> {
  if queries == universe {
    Ok(())
  } else {
    Err(VerdictError::Shape(format!(
      "queries have {queries} dimensions, the universe {universe}"
    )))
  }
}

/// Refuses `rows` of `vectors` when any holds NaN or infinity, naming the side, the count and the first row.
fn refuse_non_finite(side: EmbeddingSide, vectors: &Embeddings, rows: &[u32]) -> Result<(), VerdictError> {
  let finite = vectors.finite_rows(rows)?;

  refuse_unless_all(side, &finite, rows)
}

/// Refuses `rows` when `finite` (one flag per row of a vector set) marks any of them not finite.
fn refuse_flagged(side: EmbeddingSide, finite: &[bool], rows: &[u32]) -> Result<(), VerdictError> {
  if let Some(&row) = rows.iter().find(|&&row| row as usize >= finite.len()) {
    return Err(VerdictError::Shape(format!(
      "row {row} is past the {} embeddings",
      finite.len()
    )));
  }

  let flags: Vec<bool> = rows.iter().map(|&row| finite[row as usize]).collect();

  refuse_unless_all(side, &flags, rows)
}

/// Refuses when any flag (aligned with `rows`) is false.
fn refuse_unless_all(side: EmbeddingSide, flags: &[bool], rows: &[u32]) -> Result<(), VerdictError> {
  let count = flags.iter().filter(|&&keep| !keep).count();

  match flags.iter().position(|&keep| !keep) {
    Some(index) => Err(VerdictError::NonFinite {
      side,
      count,
      first: rows[index],
    }),
    None => Ok(()),
  }
}

impl ScoreSource for Cosine {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    let dim = self.queries.dim();
    let block = &self.queries.as_slice()[queries.start * dim..queries.end * dim];

    gemm_abt(block, self.universe.as_slice(), dim, out);
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}
