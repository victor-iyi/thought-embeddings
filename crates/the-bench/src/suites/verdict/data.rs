//! The readings and embeddings the suite scores: a ZuCo-sized cohort made up, with a planted signal.
//!
//! Every subject reads every text once, so a query's positives are the other subjects' readings of its text. Each
//! text has a direction and each reading adds noise to it, so retrieval is well above chance and a check can tell a
//! scorer that works from one that returns something. The `train` suite's validation scoring reads the same cohort.

use the::verdict::{Embeddings, PieceCounts, ReadingColumns, Readings, Stream};

use crate::error::BenchError;

/// How large the cohort is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
  /// Subjects, each reading every text.
  pub(crate) subjects: u32,
  /// Distinct texts.
  pub(crate) texts: u64,
  /// The width of an embedding.
  pub(crate) dim: usize,
}

impl Shape {
  /// ZuCo's order of magnitude: twelve readers of 700 sentences, with the width of a small sentence encoder.
  pub(super) const FULL: Self = Self {
    subjects: 12,
    texts: 700,
    dim: 384,
  };

  /// A cohort small enough to prove the benchmarks run.
  pub(super) const QUICK: Self = Self {
    subjects: 3,
    texts: 24,
    dim: 8,
  };

  /// The readings: subjects times texts.
  pub(super) fn readings(self) -> usize {
    self.subjects as usize * usize::try_from(self.texts).unwrap_or(usize::MAX)
  }

  /// The queries of one held-out subject: one per text.
  pub(super) fn fold_queries(self) -> usize {
    usize::try_from(self.texts).unwrap_or(usize::MAX)
  }

  /// A line for the note under the table: what was scored.
  pub(super) fn note(self) -> String {
    format!(
      "verdict suite: {} readings of {} texts by {} subjects, {}-dimensional embeddings; a fold holds one subject out ({} queries)",
      self.readings(),
      self.texts,
      self.subjects,
      self.dim,
      self.fold_queries()
    )
  }
}

/// A word count for text `text`: four to twenty, spread so a band of one or two keeps some texts and drops others.
fn words(text: u64) -> u32 {
  4 + u32::try_from((text * 7) % 17).unwrap_or(0)
}

/// What the suite scores: readings, an embedding for each, and the sub-word pieces of each text.
#[derive(Debug)]
pub(crate) struct Cohort {
  /// The readings, subject by subject.
  pub(crate) readings: Readings,
  /// One embedding per reading.
  pub(crate) embeddings: Embeddings,
  /// Piece counts per text, for the signature floor.
  pub(crate) pieces: PieceCounts,
  /// The direction of each text, in text order: what every reading of it is noise around.
  #[cfg_attr(
    not(feature = "fixtures"),
    expect(
      dead_code,
      reason = "only the `train` suite, built with the fixtures, reads the text directions"
    )
  )]
  pub(crate) directions: Embeddings,
}

impl Cohort {
  /// Makes the cohort of `shape`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Verdict`] if the columns disagree, which they cannot by construction.
  pub(crate) fn make(shape: Shape) -> Result<Self, BenchError> {
    let mut columns = ReadingColumns {
      subjects: (0..shape.subjects).map(|subject| format!("S{subject:02}")).collect(),
      tasks: vec!["read".to_owned()],
      ..ReadingColumns::default()
    };

    let mut pieces = PieceCounts::default();
    let mut directions = Vec::with_capacity(shape.fold_queries() * shape.dim);

    for text in 1..=shape.texts {
      let counts: Vec<u16> = (0..words(text))
        .map(|word| 1 + u16::try_from((text + u64::from(word)) % 3).unwrap_or(0))
        .collect();
      let mut direction = Stream::new(11, text);

      pieces.insert(text, &counts);
      directions.extend((0..shape.dim).map(|_| direction.unit() - 0.5));
    }

    // One noise stream across every reading in order, so a reading's noise depends on where it sits in the cohort.
    let mut values = Vec::with_capacity(shape.readings() * shape.dim);
    let mut noise = Stream::new(3, 0);
    let mut positions = Vec::with_capacity(shape.readings());

    for subject in 0..shape.subjects {
      for (text, direction) in (1..=shape.texts).zip(directions.chunks_exact(shape.dim)) {
        columns.subject.push(subject);
        columns.task.push(0);
        columns.stimulus.push(text);
        columns.length.push(words(text));

        // Every subject reads the texts in one order, as a fixed-order dataset does.
        positions.push(u32::try_from(text - 1).unwrap_or(u32::MAX));

        values.extend(direction.iter().map(|x| x + 0.8 * (noise.unit() - 0.5)));
      }
    }

    Ok(Self {
      readings: Readings::new(columns)?.with_positions(positions)?,
      embeddings: Embeddings::new(values, shape.dim)?,
      pieces,
      directions: Embeddings::new(directions, shape.dim)?,
    })
  }

  /// The readings of the held-out subject: the queries of a fold.
  pub(super) fn fold_queries(&self) -> Vec<usize> {
    self.readings.rows_of(0)
  }
}
