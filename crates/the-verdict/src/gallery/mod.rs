//! [`Gallery`]: the queries of a scoring and, for each, the candidates it is ranked against.

mod finite;
mod spec;

#[cfg(test)]
mod tests;

pub use spec::{BandMismatch, GalleryKind, GalleryName, GallerySpec, Positives, UnknownGallery};

use the_store::{Hex, Key};

use crate::{Readings, VerdictError};

/// The subject recorded for a text candidate, which no reader matches.
const NO_SUBJECT: u32 = u32::MAX;

/// The first 12 hex characters of a gallery key, as a basis prints it; no allocation.
pub(crate) fn short_key(key: &Key) -> Hex<6> {
  let mut head = [0; 6];
  head.copy_from_slice(&key.as_bytes()[..6]);

  Hex::from_bytes(head)
}

/// The derive-key context of gallery keys; a change to what a key covers changes it.
const KEY_CONTEXT: &str = "thought-embeddings the-verdict gallery v1";

/// One side of a gallery (its queries, or its candidate universe) in columns.
#[derive(Clone, Debug, Default, PartialEq)]
struct Side {
  /// Reading rows (queries, reader candidates) or text indexes (text candidates).
  rows: Vec<u32>,
  /// Subjects, [`NO_SUBJECT`] for texts.
  subject: Vec<u32>,
  /// Stimulus content ids.
  stimulus: Vec<u64>,
  /// Word counts in the gallery's unit, NaN when unknown.
  length: Vec<f64>,
}

impl Side {
  /// Appends one entry.
  fn push(&mut self, row: u32, subject: u32, stimulus: u64, length: f64) {
    self.rows.push(row);
    self.subject.push(subject);
    self.stimulus.push(stimulus);
    self.length.push(length);
  }

  /// Feeds every column into a key.
  fn hash(&self, hasher: &mut blake3::Hasher) {
    hasher.update(&(self.rows.len() as u64).to_le_bytes());

    for index in 0..self.rows.len() {
      hasher.update(&self.rows[index].to_le_bytes());
      hasher.update(&self.subject[index].to_le_bytes());
      hasher.update(&self.stimulus[index].to_le_bytes());
      hasher.update(&self.length[index].to_bits().to_le_bytes());
    }
  }
}

/// The queries of one scoring and the universe their candidates come from, built from a [`GallerySpec`].
///
/// A query's candidates are computed when it is ranked ([`Gallery::candidates`]), so a gallery holds two columns'
/// worth of rows, never a query-by-candidate table. Query rows without a stimulus are dropped and counted
/// ([`Gallery::unlabelled`]). The key is a digest of the spec and of every row, subject, stimulus and length it
/// ranks, so two galleries with one key rank the same queries against the same candidates.
///
/// # Examples
///
/// ```
/// use the_verdict::{Gallery, GallerySpec, ReadingColumns, Readings};
///
/// // Two subjects read the same two texts.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![1, 2, 1, 2],
///   length: vec![3, 5, 3, 5],
///   recording: None,
/// })?;
///
/// // Subject A is held out: its readings are ranked against B's.
/// let held_out = readings.rows_of(0);
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &held_out, &readings.all_rows())?;
/// let mut candidates = Vec::new();
/// gallery.candidates(0, &mut candidates);
///
/// assert_eq!(gallery.query_count(), 2);
/// assert_eq!(candidates.len(), 2, "only B's readings");
/// assert_eq!(gallery.key().to_hex().len(), 64);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Gallery {
  /// What the gallery is.
  spec: GallerySpec,
  /// The digest of everything it ranks.
  key: Key,
  /// The labelled queries.
  queries: Side,
  /// Every candidate any query could have.
  universe: Side,
  /// Query rows offered without a stimulus.
  unlabelled: usize,
  /// Query rows dropped because their embedding held NaN or infinity.
  non_finite_queries: usize,
  /// Universe entries dropped because their embedding held NaN or infinity.
  non_finite_candidates: usize,
}

impl Gallery {
  /// A reader gallery ([`GallerySpec::CrossReader`] or its length band): `queries` ranked against the readings of
  /// `gallery` (rows of `readings`) by other subjects.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Gallery`] for a text spec or a row past `readings`.
  pub fn cross_reader(
    spec: GallerySpec,
    readings: &Readings,
    queries: &[usize],
    gallery: &[usize],
  ) -> Result<Self, VerdictError> {
    if spec.is_text() {
      return Err(VerdictError::Gallery(format!(
        "`{spec}` ranks texts; build it with `Gallery::text`"
      )));
    }

    let (query_side, unlabelled) = query_side(readings, queries, |row| reading_length(readings, row))?;
    let mut universe = Side::default();

    for &row in gallery {
      let index = checked_row(readings, row)?;
      universe.push(
        index,
        readings.subject(row),
        readings.stimulus(row),
        reading_length(readings, row),
      );
    }

    Ok(Self::finish(spec, query_side, universe, unlabelled))
  }

  /// A text gallery ([`GallerySpec::Text`] or its length band): `queries` ranked against `texts`, one candidate
  /// per text, whose gallery lengths are `text_lengths` (NaN when unknown; see [`Gallery::text_lengths`]).
  ///
  /// A query's length is its stimulus's gallery length, or its own word count when its stimulus is not a text of
  /// the gallery, so both sides of a band are in one unit.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Gallery`] for a reader spec, a row past `readings`, a text id of 0 or repeated, or
  /// `text_lengths` not matching `texts`.
  pub fn text(
    spec: GallerySpec,
    readings: &Readings,
    queries: &[usize],
    texts: &[u64],
    text_lengths: &[f64],
  ) -> Result<Self, VerdictError> {
    if !spec.is_text() {
      return Err(VerdictError::Gallery(format!(
        "`{spec}` ranks readings; build it with `Gallery::cross_reader`"
      )));
    }

    if texts.len() != text_lengths.len() {
      return Err(VerdictError::Gallery(format!(
        "{} texts but {} text lengths",
        texts.len(),
        text_lengths.len()
      )));
    }

    let mut lookup = std::collections::HashMap::with_capacity(texts.len());
    let mut universe = Side::default();

    for (index, (&text, &length)) in texts.iter().zip(text_lengths).enumerate() {
      if text == 0 || lookup.insert(text, length).is_some() {
        return Err(VerdictError::Gallery(format!(
          "text {index} has id {text}: ids must be non-zero and distinct"
        )));
      }

      let index = u32::try_from(index).map_err(|_| VerdictError::Gallery("more than u32::MAX texts".into()))?;
      universe.push(index, NO_SUBJECT, text, length);
    }

    let (query_side, unlabelled) = query_side(readings, queries, |row| {
      lookup
        .get(&readings.stimulus(row))
        .copied()
        .filter(|length| length.is_finite())
        .unwrap_or_else(|| reading_length(readings, row))
    })?;

    Ok(Self::finish(spec, query_side, universe, unlabelled))
  }

  /// The gallery length of each of `texts`: the median word count of its readings ([`Readings::stimulus_lengths`]),
  /// NaN when none has a known count.
  #[must_use]
  pub fn text_lengths(readings: &Readings, texts: &[u64]) -> Vec<f64> {
    let medians = readings.stimulus_lengths();

    texts
      .iter()
      .map(|text| medians.get(text).copied().unwrap_or(f64::NAN))
      .collect()
  }

  /// Keys the gallery and wraps it.
  fn finish(spec: GallerySpec, queries: Side, universe: Side, unlabelled: usize) -> Self {
    let mut hasher = blake3::Hasher::new_derive_key(KEY_CONTEXT);
    let spec_json = serde_json::to_vec(&spec).unwrap_or_default();

    hasher.update(&(spec_json.len() as u64).to_le_bytes());
    hasher.update(&spec_json);
    queries.hash(&mut hasher);
    universe.hash(&mut hasher);

    Self {
      spec,
      key: Key::from(hasher.finalize()),
      queries,
      universe,
      unlabelled,
      non_finite_queries: 0,
      non_finite_candidates: 0,
    }
  }

  /// The spec it was built from.
  #[must_use]
  pub fn spec(&self) -> GallerySpec {
    self.spec
  }

  /// The digest of everything it ranks; it writes as 64 lowercase hex characters.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// The number of labelled queries.
  #[must_use]
  pub fn query_count(&self) -> usize {
    self.queries.rows.len()
  }

  /// The reading row of each labelled query.
  #[must_use]
  pub fn query_rows(&self) -> &[u32] {
    &self.queries.rows
  }

  /// The stimulus of query `query`.
  ///
  /// # Panics
  ///
  /// When `query` is not below [`Gallery::query_count`].
  #[must_use]
  pub fn query_stimulus(&self, query: usize) -> u64 {
    self.queries.stimulus[query]
  }

  /// The length of query `query` in the gallery's unit, `None` when unknown.
  ///
  /// # Panics
  ///
  /// When `query` is not below [`Gallery::query_count`].
  #[must_use]
  pub fn query_length(&self, query: usize) -> Option<f64> {
    Some(self.queries.length[query]).filter(|length| length.is_finite())
  }

  /// The number of candidates any query could have: gallery readings, or texts.
  #[must_use]
  pub fn universe_len(&self) -> usize {
    self.universe.rows.len()
  }

  /// The reading row (reader galleries) or text index (text galleries) of each universe entry.
  #[must_use]
  pub fn universe_rows(&self) -> &[u32] {
    &self.universe.rows
  }

  /// The stimulus of universe entry `candidate`.
  ///
  /// # Panics
  ///
  /// When `candidate` is not below [`Gallery::universe_len`].
  #[must_use]
  pub fn universe_stimulus(&self, candidate: usize) -> u64 {
    self.universe.stimulus[candidate]
  }

  /// The length of universe entry `candidate` in the gallery's unit, `None` when unknown.
  ///
  /// # Panics
  ///
  /// When `candidate` is not below [`Gallery::universe_len`].
  #[must_use]
  pub fn universe_length(&self, candidate: usize) -> Option<f64> {
    Some(self.universe.length[candidate]).filter(|length| length.is_finite())
  }

  /// Query rows offered without a stimulus, dropped from the gallery.
  #[must_use]
  pub fn unlabelled(&self) -> usize {
    self.unlabelled
  }

  /// Query rows dropped by [`Gallery::without_non_finite`].
  #[must_use]
  pub fn non_finite_queries(&self) -> usize {
    self.non_finite_queries
  }

  /// Universe entries dropped by [`Gallery::without_non_finite`].
  #[must_use]
  pub fn non_finite_candidates(&self) -> usize {
    self.non_finite_candidates
  }

  /// The subject of universe entry `candidate`, `u32::MAX` for a text.
  ///
  /// # Panics
  ///
  /// When `candidate` is not below [`Gallery::universe_len`].
  #[must_use]
  pub fn universe_subject(&self, candidate: usize) -> u32 {
    self.universe.subject[candidate]
  }

  /// The distinct subjects of the queries (the held-out subjects), sorted.
  #[must_use]
  pub fn query_subjects(&self) -> Vec<u32> {
    let mut subjects = self.queries.subject.clone();
    subjects.sort_unstable();
    subjects.dedup();

    subjects
  }

  /// Fills `out` with the universe indexes of query `query`'s candidates, in universe order.
  ///
  /// # Panics
  ///
  /// When `query` is not below [`Gallery::query_count`].
  pub fn candidates(&self, query: usize, out: &mut Vec<u32>) {
    out.clear();

    let subject = self.queries.subject[query];
    let length = self.queries.length[query];
    let band = self.spec.band();
    let universe = &self.universe;

    // Construction caps the universe at u32::MAX entries.
    let size = u32::try_from(universe.rows.len()).unwrap_or(u32::MAX);

    for candidate in 0..size {
      let index = candidate as usize;
      let other_reader = universe.subject[index] != subject;
      let in_band = band.is_none_or(|tol| within(length, universe.length[index], tol));

      if other_reader && in_band {
        out.push(candidate);
      }
    }
  }

  /// Whether universe entry `candidate` is a positive of query `query`.
  ///
  /// # Panics
  ///
  /// When either index is out of range.
  #[must_use]
  pub fn is_positive(&self, query: usize, candidate: usize) -> bool {
    self.universe.stimulus[candidate] == self.queries.stimulus[query]
  }
}

/// Whether two lengths are both known and at most `tol` apart.
pub(crate) fn within(a: f64, b: f64, tol: u32) -> bool {
  (a - b).abs() <= f64::from(tol)
}

/// A reading's own word count as a gallery length, NaN when unknown.
fn reading_length(readings: &Readings, row: usize) -> f64 {
  readings.length(row).map_or(f64::NAN, f64::from)
}

/// `row` as a u32, refused when it is past `readings`.
fn checked_row(readings: &Readings, row: usize) -> Result<u32, VerdictError> {
  if row >= readings.len() {
    return Err(VerdictError::Gallery(format!(
      "row {row} is past the {} readings",
      readings.len()
    )));
  }

  // `Readings::new` caps the reading count at u32::MAX.
  u32::try_from(row).map_err(|_| VerdictError::Gallery(format!("row {row} does not fit a u32")))
}

/// The labelled queries of `rows`, with lengths from `length`, and the count of rows without a stimulus.
fn query_side(
  readings: &Readings,
  rows: &[usize],
  length: impl Fn(usize) -> f64,
) -> Result<(Side, usize), VerdictError> {
  let mut side = Side::default();
  let mut unlabelled = 0;

  for &row in rows {
    let index = checked_row(readings, row)?;

    if readings.stimulus(row) == 0 {
      unlabelled += 1;
      continue;
    }

    side.push(index, readings.subject(row), readings.stimulus(row), length(row));
  }

  Ok((side, unlabelled))
}
