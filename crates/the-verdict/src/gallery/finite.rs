//! [`Gallery::without_non_finite`]: the explicit opt-in that drops entries whose embedding is not finite, counted.

use super::{Gallery, Side};
use crate::{Embeddings, VerdictError};

impl Gallery {
  /// This gallery without the queries whose row of `query_vectors` holds NaN or infinity, nor the universe entries
  /// whose row of `universe_vectors` does; both counts are kept and print in every metric's basis.
  ///
  /// Scoring refuses non-finite rows by default ([`VerdictError::NonFinite`] from [`Cosine::new`]); this is the
  /// opt-in to score without them. The key covers what is left, so it changes when anything was dropped.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] when a gallery row is past its vectors.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{Embeddings, Gallery, GallerySpec, ReadingColumns, Readings};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 0, 1, 1],
  ///   task: vec![0; 4],
  ///   stimulus: vec![1, 2, 1, 2],
  ///   length: vec![0; 4],
  ///   recording: None,
  /// })?;
  /// let embeddings = Embeddings::new(vec![f64::NAN, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0], 2)?;
  /// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
  ///
  /// let kept = gallery.without_non_finite(&embeddings, &embeddings)?;
  ///
  /// assert_eq!(kept.query_count(), 1);
  /// assert_eq!((kept.non_finite_queries(), kept.non_finite_candidates()), (1, 1));
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  ///
  /// [`Cosine::new`]: crate::Cosine::new
  pub fn without_non_finite(
    &self,
    query_vectors: &Embeddings,
    universe_vectors: &Embeddings,
  ) -> Result<Self, VerdictError> {
    let (queries, dropped_queries) = finite_side(&self.queries, query_vectors)?;
    let (universe, dropped_candidates) = finite_side(&self.universe, universe_vectors)?;

    let mut gallery = Self::finish(self.spec, queries, universe, self.unlabelled);
    gallery.non_finite_queries = self.non_finite_queries + dropped_queries;
    gallery.non_finite_candidates = self.non_finite_candidates + dropped_candidates;
    gallery.outside = self.outside;

    // Re-keyed with the facts, as the gallery it came from was.
    if let Some(words) = &self.words {
      gallery = gallery.with_words(words.clone());
    }

    Ok(gallery)
  }
}

/// The entries of `side` whose vector is finite, and how many were dropped.
fn finite_side(side: &Side, vectors: &Embeddings) -> Result<(Side, usize), VerdictError> {
  let finite = vectors.finite_rows(&side.rows)?;
  let mut kept = Side::default();

  for (index, _) in finite.iter().enumerate().filter(|&(_, &keep)| keep) {
    kept.push(
      side.rows[index],
      side.subject[index],
      side.stimulus[index],
      side.length[index],
      side.place[index],
    );
  }

  let dropped = side.rows.len() - kept.rows.len();

  Ok((kept, dropped))
}
