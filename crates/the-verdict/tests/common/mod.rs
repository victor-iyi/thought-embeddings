//! Synthetic cohorts for the integration tests: a trial cohort (class labels as stimuli, no lengths) and a reading
//! cohort (sentences with word counts), with embeddings that carry a planted signal; a dataset folded once
//! and a text case.

#![allow(
  dead_code,
  reason = "a module compiled into several test binaries, where `expect` cannot hold for all"
)]

pub mod fold;
pub mod text;

use the_verdict::{Embeddings, ReadingColumns, Readings, Stream, VerdictError};

/// A cohort: its readings and one embedding per reading.
pub struct Cohort {
  /// The readings.
  pub readings: Readings,
  /// One embedding per reading.
  pub embeddings: Embeddings,
}

/// Runs `work` on a rayon pool of exactly `threads` threads.
pub fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap_or_else(|error| panic!("a pool of {threads}: {error}"))
    .install(work)
}

/// Asserts two floats agree within `tolerance`.
pub fn close(found: f64, want: f64, tolerance: f64, what: &str) {
  assert!((found - want).abs() <= tolerance, "{what}: {found} against {want}");
}

/// One embedding per (subject, stimulus) row: the stimulus's direction plus uniform noise of width `noise`.
fn embed(stimuli: &[u64], dim: usize, noise: f64, seed: u64) -> Result<Embeddings, VerdictError> {
  let mut values = Vec::with_capacity(stimuli.len() * dim);
  let mut jitter = Stream::new(seed, 1);

  for &stimulus in stimuli {
    let mut direction = Stream::new(seed, stimulus + 1_000);

    values.extend((0..dim).map(|_| (direction.unit() - 0.5) + noise * (jitter.unit() - 0.5)));
  }

  Embeddings::new(values, dim)
}

/// A KaraOne-shaped trial cohort: `subjects` subjects each imagine `classes` classes `trials` times; the class label
/// (1-based) is the stimulus, there are no word counts and no gaze.
pub fn trial_cohort(subjects: u32, classes: u64, trials: u32, noise: f64) -> Result<Cohort, VerdictError> {
  let mut columns = ReadingColumns {
    subjects: (0..subjects).map(|subject| format!("P{subject:02}")).collect(),
    tasks: vec!["imagine".into()],
    ..ReadingColumns::default()
  };

  for subject in 0..subjects {
    for _ in 0..trials {
      for class in 1..=classes {
        columns.subject.push(subject);
        columns.task.push(0);
        columns.stimulus.push(class);
        columns.length.push(0);
      }
    }
  }

  let embeddings = embed(&columns.stimulus, 8, noise, 17)?;

  Ok(Cohort {
    readings: Readings::new(columns)?,
    embeddings,
  })
}

/// A ZuCo-shaped reading cohort: `subjects` subjects read `sentences` sentences of 4 to 8 words; the last subject's
/// segmentation adds two words to sentence 0, so a tight length band loses its positives.
pub fn reading_cohort(subjects: u32, sentences: u64, noise: f64) -> Result<Cohort, VerdictError> {
  let mut columns = ReadingColumns {
    subjects: (0..subjects).map(|subject| format!("Z{subject:02}")).collect(),
    tasks: vec!["NR".into(), "SR".into()],
    ..ReadingColumns::default()
  };

  for subject in 0..subjects {
    for sentence in 0..sentences {
      let words = 4 + u32::try_from(sentence % 5).unwrap_or(0);
      let longer = subject + 1 == subjects && sentence == 0;

      columns.subject.push(subject);
      columns.task.push(u32::from(sentence % 2 == 1));
      columns.stimulus.push(1_000 + sentence);
      columns.length.push(if longer { words + 2 } else { words });
    }
  }

  let embeddings = embed(&columns.stimulus, 16, noise, 29)?;

  Ok(Cohort {
    readings: Readings::new(columns)?,
    embeddings,
  })
}
