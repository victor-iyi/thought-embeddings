//! A synthetic cohort the unit tests of the floors, rankings and artifacts share: readers of the same texts, with
//! vectors, lengths and piece counts.

use super::{FloorInputs, PieceCounts};
use crate::stats::as_f64;
use crate::{Embeddings, Gallery, GallerySpec, Normalised, Ranking, ReadingColumns, Readings};

/// A cohort of `subjects` readers of the same `texts` texts: each reading's vector points at its text's direction,
/// with a small offset per subject; lengths run 3 to 7 words; every text has piece counts.
pub(crate) struct Cohort {
  /// The readings, subject by subject.
  pub(crate) readings: Readings,
  /// One vector per reading.
  pub(crate) vectors: Normalised,
  /// Piece counts per text.
  pub(crate) pieces: PieceCounts,
}

impl Cohort {
  /// Four subjects reading twelve texts, vectors of width 6.
  pub(crate) fn small() -> Self {
    Self::of(4, 12)
  }

  /// `subjects` readers of `texts` texts.
  pub(crate) fn of(subjects: usize, texts: usize) -> Self {
    const WIDTH: usize = 6;

    let n = subjects * texts;
    let readings = Readings::new(ReadingColumns {
      subjects: (0..subjects).map(|subject| format!("S{subject}")).collect(),
      tasks: vec!["read".into()],
      subject: (0..n).map(|row| u32::try_from(row / texts).unwrap_or(0)).collect(),
      task: vec![0; n],
      stimulus: (0..n).map(|row| (row % texts) as u64 + 1).collect(),
      length: (0..n)
        .map(|row| 3 + u32::try_from(row % texts % 5).unwrap_or(0))
        .collect(),
      recording: None,
    })
    .unwrap_or_else(|error| panic!("{error}"));

    let mut values = vec![0.0; n * WIDTH];

    for (row, vector) in values.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
      let (subject, text) = (row / texts, row % texts);

      vector[text % WIDTH] = 1.0;
      vector[(text + subject + 1) % WIDTH] += 0.3 + as_f64(subject) * 0.1;
    }

    let mut pieces = PieceCounts::default();

    for text in 0..texts {
      let count = u16::try_from(text % 3 + 1).unwrap_or(1);

      pieces.insert(text as u64 + 1, &[count, 1, u16::from(text % 2 == 0)]);
    }

    let vectors = Normalised::new(Embeddings::new(values, WIDTH).unwrap_or_else(|error| panic!("{error}")));

    Self {
      readings,
      vectors,
      pieces,
    }
  }

  /// Subject 0's readings: the queries of one fold.
  pub(crate) fn queries(&self) -> Vec<usize> {
    self.readings.rows_of(0)
  }

  /// The fold's gallery of spec `spec` against every reading.
  pub(crate) fn gallery(&self, spec: GallerySpec) -> Gallery {
    Gallery::cross_reader(spec, &self.readings, &self.queries(), &self.readings.all_rows())
      .unwrap_or_else(|error| panic!("{error}"))
  }

  /// The floor inputs: the piece counts, no features.
  pub(crate) fn inputs(&self) -> FloorInputs<'_> {
    FloorInputs {
      pieces: Some(&self.pieces),
      features: Vec::new(),
    }
  }
}

/// Every f64 of a ranking as bits, field by field, so two rankings compare exactly (NaN included).
pub(crate) fn ranking_bits(ranking: &Ranking) -> Vec<Vec<u64>> {
  let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<u64>>();
  let mut all = vec![
    bits(&ranking.rank),
    bits(&ranking.reciprocal),
    bits(&ranking.rank_percentile),
    bits(&ranking.chance.reciprocal),
    bits(&ranking.chance.rank_percentile),
  ];

  all.extend(ranking.hit_at.iter().map(|hits| bits(hits)));
  all.extend(ranking.chance.hit_at.iter().map(|hits| bits(hits)));

  all
}

/// Runs `work` on a rayon pool of `threads` threads.
pub(crate) fn on_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap_or_else(|error| panic!("a pool of {threads} threads: {error}"))
    .install(work)
}
