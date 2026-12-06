//! [`Balanced`]: top-K accuracy averaged per stimulus rather than per query, so a frequent word counts once.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::Ranking;
use crate::stats::as_f64;
use crate::{Gallery, VerdictError};

/// Top-K accuracy with every query stimulus weighted equally: the mean, over the stimuli of the scored queries, of
/// the mean hit of that stimulus's queries, beside the same mean of their chance levels.
///
/// The unbalanced value ([`Ranking::hits`]) weights a stimulus by how often it was read, so a scorer that always
/// ranks the most frequent words first clears chance on it without reading any brain. The balanced value weighs each
/// word once, which removes that reward but not every brain-free one: when some candidate words are never queried
/// (a vocabulary word absent from the test sentences), a ranking that ignores the query can place queried words first
/// and reach up to [`best_constant`](Self::best_constant), above chance. So the frequency floor stays beside it.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Balanced, Frequencies, Gallery, GallerySpec, KS, Precomputed, ReadingColumns, Readings, rank};
///
/// // Word 1 is read three times, word 2 once; the scorer always ranks word 1 first.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0; 4],
///   task: vec![0; 4],
///   stimulus: vec![1, 1, 1, 2],
///   length: vec![1; 4],
///   recording: None,
/// })?;
/// let frequencies = Frequencies::of(&readings, &readings.all_rows());
/// let rows = readings.all_rows();
/// let gallery = Gallery::vocab(GallerySpec::Vocab { top: 2 }, &readings, &rows, &[1, 2], &frequencies)?;
/// let scores = Precomputed::new(vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 2)?;
/// let ranking = rank(&gallery, &scores, &KS, &Cancel::new())?;
///
/// let balanced = Balanced::of(&ranking, &gallery, 1)?;
///
/// assert_eq!(ranking.hits(1).map(|hits| hits.iter().sum::<f64>() / 4.0), Some(0.75), "unbalanced: 3 of 4");
/// assert_eq!((balanced.value, balanced.chance), (0.5, 0.5), "balanced: one word of two");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Balanced {
  /// The cut-off.
  pub k: u32,
  /// The balanced top-K accuracy.
  pub value: f64,
  /// Its chance level, balanced the same way.
  pub chance: f64,
  /// The distinct stimuli of the scored queries: the denominator.
  pub stimuli: usize,
  /// The scored queries averaged within them.
  pub queries: usize,
  /// The most a ranking that ignores the query reaches: `min(k, stimuli) / stimuli`, the queried words ranked first
  /// for every query. Above `chance` whenever fewer words are queried than are candidates.
  #[serde(default = "unknown", deserialize_with = "crate::metric::nan_f64")]
  pub best_constant: f64,
}

/// NaN, for a field a card written before it existed lacks.
const fn unknown() -> f64 {
  f64::NAN
}

impl Balanced {
  /// The balanced top-`k` accuracy of `ranking`, a ranking of `gallery`.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Gallery`] when `k` was not ranked, when `ranking` holds a query index past `gallery`'s queries,
  /// or when no query was scored.
  pub fn of(ranking: &Ranking, gallery: &Gallery, k: u32) -> Result<Self, VerdictError> {
    let missing = || VerdictError::Gallery(format!("top-{k} was not ranked"));
    let hits = ranking.hits(k).ok_or_else(missing)?;
    let chance = ranking.chance_hits(k).ok_or_else(missing)?;

    // By stimulus id, so the sums run in one order whatever the query order.
    let mut per_stimulus: BTreeMap<u64, (f64, f64, usize)> = BTreeMap::new();

    for (index, &query) in ranking.queries.iter().enumerate() {
      let query = usize::try_from(query).unwrap_or(usize::MAX);

      if query >= gallery.query_count() {
        return Err(VerdictError::Gallery(format!(
          "query {query} is past the gallery's {} queries",
          gallery.query_count()
        )));
      }

      let entry = per_stimulus.entry(gallery.query_stimulus(query)).or_default();
      entry.0 += hits[index];
      entry.1 += chance[index];
      entry.2 += 1;
    }

    if per_stimulus.is_empty() {
      return Err(VerdictError::Gallery("no query was scored".into()));
    }

    let stimuli = per_stimulus.len();
    let best = (k as usize).min(stimuli);
    let (mut value, mut level) = (0.0, 0.0);

    for &(hit, expected, count) in per_stimulus.values() {
      let count = as_f64(count);

      value += hit / count;
      level += expected / count;
    }

    Ok(Self {
      k,
      value: value / as_f64(stimuli),
      chance: level / as_f64(stimuli),
      stimuli,
      queries: ranking.scored(),
      best_constant: as_f64(best) / as_f64(stimuli),
    })
  }

  /// Each scored query's word (its stimulus in `gallery`) and its weight in the balanced mean, `1 / n` for a word of
  /// `n` scored queries: what a bootstrap of the balanced value resamples and weighs.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Gallery`] when `ranking` holds a query index past `gallery`'s queries.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::Cancel;
  /// use the_verdict::{Balanced, Frequencies, Gallery, GallerySpec, KS, Precomputed, ReadingColumns, Readings, rank};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0; 3],
  ///   task: vec![0; 3],
  ///   stimulus: vec![1, 1, 2],
  ///   length: vec![1; 3],
  ///   recording: None,
  /// })?;
  /// let rows = readings.all_rows();
  /// let frequencies = Frequencies::of(&readings, &rows);
  /// let gallery = Gallery::vocab(GallerySpec::Vocab { top: 2 }, &readings, &rows, &[1, 2], &frequencies)?;
  /// let ranking = rank(&gallery, &Precomputed::new(vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 2)?, &KS, &Cancel::new())?;
  ///
  /// let (words, weights) = Balanced::weights(&ranking, &gallery)?;
  ///
  /// assert_eq!(words, [1, 1, 2]);
  /// assert_eq!(weights, [0.5, 0.5, 1.0]);
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn weights(ranking: &Ranking, gallery: &Gallery) -> Result<(Vec<u64>, Vec<f64>), VerdictError> {
    let words = ranking
      .queries
      .iter()
      .map(|&query| {
        let query = usize::try_from(query).unwrap_or(usize::MAX);

        if query >= gallery.query_count() {
          return Err(VerdictError::Gallery(format!(
            "query {query} is past the gallery's {} queries",
            gallery.query_count()
          )));
        }

        Ok(gallery.query_stimulus(query))
      })
      .collect::<Result<Vec<u64>, VerdictError>>()?;

    let mut counts: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();

    for &word in &words {
      *counts.entry(word).or_default() += 1;
    }

    let weights = words.iter().map(|word| 1.0 / as_f64(counts[word])).collect();

    Ok((words, weights))
  }
}
