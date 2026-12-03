//! A vocabulary gallery ([`GallerySpec::Vocab`]): the `top` most frequent words of the training text as the
//! candidates, and the [`Frequencies`] it is cut by.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use the_store::Key;

use super::side::{checked_row, place};
use super::{Gallery, GallerySpec, KEY_CONTEXT, NO_SUBJECT, Side};
use crate::readings::UNKNOWN_PLACE;
use crate::{Readings, VerdictError};

/// How often each stimulus (a word's content id) occurs among some readings: the training text's frequencies.
///
/// # Examples
///
/// ```
/// use the_verdict::{Frequencies, ReadingColumns, Readings};
///
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0; 5],
///   task: vec![0; 5],
///   stimulus: vec![7, 9, 7, 0, 3],
///   length: vec![0; 5],
///   recording: None,
/// })?;
///
/// // Counted over the first four readings only: the training rows.
/// let frequencies = Frequencies::of(&readings, &[0, 1, 2, 3]);
///
/// assert_eq!((frequencies.count(7), frequencies.count(9), frequencies.count(3)), (2, 1, 0));
/// assert_eq!(frequencies.top(2, &[3, 7, 9]), [7, 9], "most frequent first, a tie by content id");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Frequencies {
  /// Each counted content id's count.
  counts: HashMap<u64, u64>,
}

impl Frequencies {
  /// The count of each stimulus among `rows` of `readings`; a reading without a stimulus counts for none. Rows past
  /// the readings are skipped.
  #[must_use]
  pub fn of(readings: &Readings, rows: &[usize]) -> Self {
    let mut counts = HashMap::new();

    for &row in rows.iter().filter(|&&row| row < readings.len()) {
      let stimulus = readings.stimulus(row);

      if stimulus != 0 {
        *counts.entry(stimulus).or_insert(0) += 1;
      }
    }

    Self { counts }
  }

  /// Counts given directly, one `(content id, count)` per stimulus; a repeated id adds up.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::Frequencies;
  ///
  /// let frequencies = Frequencies::from_counts([(4, 2), (5, 1), (4, 1)]);
  /// assert_eq!(frequencies.count(4), 3);
  /// ```
  #[must_use]
  pub fn from_counts(counts: impl IntoIterator<Item = (u64, u64)>) -> Self {
    let mut summed = HashMap::new();

    for (id, count) in counts {
      *summed.entry(id).or_insert(0) += count;
    }

    Self { counts: summed }
  }

  /// How often `stimulus` occurs; 0 when never.
  #[must_use]
  pub fn count(&self, stimulus: u64) -> u64 {
    self.counts.get(&stimulus).copied().unwrap_or(0)
  }

  /// The `top` most frequent of `among` that occur at all, most frequent first, a tie broken by the smaller content
  /// id, so the cut is the same however `among` is ordered.
  #[must_use]
  pub fn top(&self, top: usize, among: &[u64]) -> Vec<u64> {
    let mut ranked: Vec<(u64, u64)> = among
      .iter()
      .map(|&id| (self.count(id), id))
      .filter(|&(count, id)| count > 0 && id != 0)
      .collect();

    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.dedup_by_key(|entry| entry.1);
    ranked.truncate(top);

    ranked.into_iter().map(|(_, id)| id).collect()
  }

  /// Every counted content id and its count, by rising id: what a digest of the counts reads.
  #[must_use]
  pub fn sorted(&self) -> Vec<(u64, u64)> {
    let mut sorted: Vec<(u64, u64)> = self.counts.iter().map(|(&id, &count)| (id, count)).collect();
    sorted.sort_unstable();

    sorted
  }
}

impl Gallery {
  /// A vocabulary gallery ([`GallerySpec::Vocab`]): `queries` ranked against the `top` most frequent of `texts` by
  /// `frequencies` (the training text's), one candidate per word.
  ///
  /// A query whose word is outside the vocabulary has no positive among the candidates: it is dropped and counted
  /// ([`Gallery::outside_vocabulary`]), so its share of the test readings is reported, never scored zero. A
  /// candidate's index ([`Gallery::universe_rows`]) is its row in `texts`, so `texts`' vectors score it. Lengths
  /// are unknown on both sides: a word-count length says nothing of one word.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Gallery`] for a spec other than [`GallerySpec::Vocab`], a `top` below two, a row past
  /// `readings`, or a text id of 0 or repeated.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{Frequencies, Gallery, GallerySpec, ReadingColumns, Readings};
  ///
  /// // Words 1 and 2 were read three times and twice in training, word 3 once; the test reads 1, 3 and 2.
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0; 9],
  ///   task: vec![0; 9],
  ///   stimulus: vec![1, 1, 1, 2, 2, 3, 1, 3, 2],
  ///   length: vec![0; 9],
  ///   recording: None,
  /// })?;
  /// let frequencies = Frequencies::of(&readings, &[0, 1, 2, 3, 4, 5]);
  /// let gallery = Gallery::vocab(GallerySpec::Vocab { top: 2 }, &readings, &[6, 7, 8], &[1, 2, 3], &frequencies)?;
  ///
  /// assert_eq!(gallery.universe_rows(), [0, 1], "words 1 and 2: rows of the texts given");
  /// assert_eq!((gallery.query_count(), gallery.outside_vocabulary()), (2, 1), "word 3 is outside");
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn vocab(
    spec: GallerySpec,
    readings: &Readings,
    queries: &[usize],
    texts: &[u64],
    frequencies: &Frequencies,
  ) -> Result<Self, VerdictError> {
    let GallerySpec::Vocab { top } = spec else {
      return Err(VerdictError::Gallery(format!(
        "`{spec}` is not a vocabulary; build it with `Gallery::text` or `Gallery::cross_reader`"
      )));
    };

    if top < 2 {
      return Err(VerdictError::Gallery(format!(
        "a vocabulary of {top} words: a query needs at least two candidates"
      )));
    }

    let mut rows = HashMap::with_capacity(texts.len());

    for (index, &text) in texts.iter().enumerate() {
      if text == 0 || rows.insert(text, index).is_some() {
        return Err(VerdictError::Gallery(format!(
          "text {index} has id {text}: ids must be non-zero and distinct"
        )));
      }
    }

    let words = frequencies.top(usize::try_from(top).unwrap_or(usize::MAX), texts);
    let mut kept: Vec<usize> = words.iter().filter_map(|word| rows.get(word).copied()).collect();

    // In the order of `texts`, as every text gallery's universe is.
    kept.sort_unstable();

    let mut universe = Side::default();

    for index in kept {
      let row = u32::try_from(index).map_err(|_| VerdictError::Gallery("more than u32::MAX texts".into()))?;
      universe.push(row, NO_SUBJECT, texts[index], f64::NAN, UNKNOWN_PLACE);
    }

    let vocabulary: HashSet<u64> = universe.stimulus.iter().copied().collect();
    let mut side = Side::default();
    let (mut unlabelled, mut outside) = (0, 0);

    for &row in queries {
      let index = checked_row(readings, row)?;
      let stimulus = readings.stimulus(row);

      if stimulus == 0 {
        unlabelled += 1;
      } else if vocabulary.contains(&stimulus) {
        side.push(index, readings.subject(row), stimulus, f64::NAN, place(readings, row));
      } else {
        outside += 1;
      }
    }

    let mut gallery = Self::finish(spec, side, universe, unlabelled);
    gallery.outside = outside;

    Ok(gallery)
  }

  /// Query rows dropped because their word is outside a vocabulary gallery's words ([`Gallery::vocab`]); 0 for every
  /// other gallery.
  #[must_use]
  pub fn outside_vocabulary(&self) -> usize {
    self.outside
  }
}

/// What the word floors read of each word: its training frequency and its length in characters.
///
/// # Examples
///
/// ```
/// use the_verdict::{Frequencies, WordFacts};
///
/// let facts = WordFacts::new(Frequencies::from_counts([(1, 4)]), [(1, "the"), (2, "naïve")]);
///
/// assert_eq!((facts.frequency(1), facts.frequency(2)), (4, 0));
/// assert_eq!((facts.characters(2), facts.characters(3)), (Some(5), None), "characters, not bytes");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WordFacts {
  /// The training text's frequencies.
  frequencies: Frequencies,
  /// Each word's length in characters (Unicode scalar values).
  characters: HashMap<u64, u32>,
}

impl WordFacts {
  /// The facts of `words` (content id and text) under `frequencies`; a repeated id keeps its last text.
  #[must_use]
  pub fn new<'a>(frequencies: Frequencies, words: impl IntoIterator<Item = (u64, &'a str)>) -> Self {
    let characters = words
      .into_iter()
      .map(|(id, text)| (id, u32::try_from(text.chars().count()).unwrap_or(u32::MAX)))
      .collect();

    Self {
      frequencies,
      characters,
    }
  }

  /// How often `word` occurs in the training text; 0 when never.
  #[must_use]
  pub fn frequency(&self, word: u64) -> u64 {
    self.frequencies.count(word)
  }

  /// The length of `word` in characters, `None` when its text was not given.
  #[must_use]
  pub fn characters(&self, word: u64) -> Option<u32> {
    self.characters.get(&word).copied()
  }

  /// The frequencies the facts were built with.
  #[must_use]
  pub fn frequencies(&self) -> &Frequencies {
    &self.frequencies
  }

  /// Feeds every count and length to `hasher`, by rising id, so equal facts digest alike.
  fn hash(&self, hasher: &mut blake3::Hasher) {
    let counts = self.frequencies.sorted();
    let mut characters: Vec<(u64, u32)> = self.characters.iter().map(|(&id, &n)| (id, n)).collect();
    characters.sort_unstable();

    hasher.update(&(counts.len() as u64).to_le_bytes());

    for (id, count) in counts {
      hasher.update(&id.to_le_bytes());
      hasher.update(&count.to_le_bytes());
    }

    hasher.update(&(characters.len() as u64).to_le_bytes());

    for (id, n) in characters {
      hasher.update(&id.to_le_bytes());
      hasher.update(&n.to_le_bytes());
    }
  }
}

impl Gallery {
  /// The same gallery carrying `words`, for the frequency and character floors; its key then digests them too, so a
  /// floor ranked under other facts is never taken for this one.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::sync::Arc;
  ///
  /// use the_verdict::{Frequencies, Gallery, GallerySpec, ReadingColumns, Readings, WordFacts};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0; 2],
  ///   task: vec![0; 2],
  ///   stimulus: vec![1, 2],
  ///   length: vec![1; 2],
  ///   recording: None,
  /// })?;
  /// let lengths = Gallery::text_lengths(&readings, &[1, 2]);
  /// let gallery = Gallery::text(GallerySpec::Text, &readings, &readings.all_rows(), &[1, 2], &lengths)?;
  /// let facts = Arc::new(WordFacts::new(Frequencies::of(&readings, &[0]), [(1, "a"), (2, "bc")]));
  /// let worded = gallery.clone().with_words(facts);
  ///
  /// assert!(gallery.words().is_none());
  /// assert_eq!(worded.words().map(|facts| facts.frequency(1)), Some(1));
  /// assert_ne!(worded.key(), gallery.key());
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  #[must_use]
  pub fn with_words(mut self, words: Arc<WordFacts>) -> Self {
    let mut hasher = blake3::Hasher::new_derive_key(KEY_CONTEXT);

    hasher.update(self.key.as_bytes());
    words.hash(&mut hasher);
    self.key = Key::from(hasher.finalize());
    self.words = Some(words);

    self
  }

  /// The word facts [`Gallery::with_words`] attached, if any.
  #[must_use]
  pub fn words(&self) -> Option<&WordFacts> {
    self.words.as_deref()
  }
}
