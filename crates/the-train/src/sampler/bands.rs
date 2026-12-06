//! [`LengthBandsSampler`]: batches of one task and a narrow run of sentence lengths, each stimulus's readers in groups.

use std::collections::BTreeSet;
use std::sync::Arc;

use rayon::prelude::*;

use super::{EpochPlan, JITTER, Memo, READERS, Reading, Sampler, invalid, key, readings, shuffled};
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// One stimulus of one task and its training readers.
#[derive(Clone, Debug)]
struct Stimulus {
  /// The task.
  task: u32,
  /// The stimulus row.
  row: u32,
  /// Its word count, 0 when unknown.
  words: u32,
  /// Its readers as (subject, unit), sorted.
  readers: Vec<(u32, u32)>,
}

/// Batches of one task and a narrow run of lengths: each stimulus's readers are cut into groups of at most `readers`,
/// and a batch holds whole groups of stimuli of about the same length.
///
/// ```text
/// for each task, for each stimulus s with training readers R_s:
///   order R_s by draw(seed, SAMPLER, epoch, s, subject); cut into groups of at most P   group g of s
/// for round g = 0, 1, 2, ...:                          round g holds group g of every stimulus that has one
///   for each task:
///     order that round's groups by words(s) + jitter * u(seed, epoch, s),  u in [-0.5, 0.5)
///     fill batches with whole groups, in that order, up to `batch` readings
/// shuffle the batch order with draw(seed, SAMPLER, epoch)
/// ```
///
/// Every training reading with a text appears once an epoch, a stimulus at most once a batch, and a batch is one task.
/// A dataset without word counts (trials) has one length class: the same code gives task-pure, stimulus-grouped
/// batches.
#[derive(Debug)]
pub struct LengthBandsSampler {
  /// The stimuli, sorted by (task, stimulus).
  stimuli: Vec<Stimulus>,
  /// The tasks, rising.
  tasks: Vec<u32>,
  /// Readings per batch.
  batch: u32,
  /// Readers of one stimulus a batch may hold.
  readers: u32,
  /// How far, in words, the band edges move from epoch to epoch.
  jitter: f64,
  /// The run's seed.
  seed: u64,
  /// The last epoch planned.
  memo: Memo,
}

impl LengthBandsSampler {
  /// The sampler over the training readings of `frame`.
  ///
  /// # Errors
  ///
  /// [`SamplerError::Invalid`](super::SamplerError::Invalid) for a batch of 0, readers of 0 or above the batch, or a
  /// jitter that is negative or not finite; [`SamplerError::Empty`](super::SamplerError::Empty) when no training
  /// reading has a text.
  pub fn new(frame: &TrainFrame, batch: u32, readers: u32, jitter: f64, seed: u64) -> Result<Self, TrainError> {
    if batch == 0 || readers == 0 || readers > batch {
      return Err(invalid(format!(
        "readers ({readers}) must be at least 1 and at most the batch ({batch})"
      )));
    }

    if !jitter.is_finite() || jitter < 0.0 {
      return Err(invalid(format!("jitter ({jitter}) must be a finite number at least 0")));
    }

    let readings = readings(frame)?;
    let tasks: Vec<u32> = readings
      .iter()
      .map(|reading| reading.task)
      .collect::<BTreeSet<_>>()
      .into_iter()
      .collect();

    Ok(Self {
      stimuli: stimuli(&readings),
      tasks,
      batch,
      readers,
      jitter,
      seed,
      memo: Memo::default(),
    })
  }

  /// Epoch `epoch`'s plan, built.
  fn build(&self, epoch: u64) -> EpochPlan {
    let readers = self.readers as usize;

    // Each stimulus's readers in their epoch order, cut into groups; in stimulus order on any number of threads.
    let groups: Vec<Vec<Vec<u32>>> = self
      .stimuli
      .par_iter()
      .map(|stimulus| {
        let mut order: Vec<(u64, u32)> = stimulus
          .readers
          .iter()
          .map(|&(subject, unit)| {
            let draw = key(
              self.seed,
              &[epoch, READERS, u64::from(stimulus.row), u64::from(subject)],
            );

            (draw, unit)
          })
          .collect();
        order.sort_unstable();

        order
          .chunks(readers)
          .map(|group| group.iter().map(|&(_, unit)| unit).collect())
          .collect()
      })
      .collect();

    let shifts: Vec<f64> = self
      .stimuli
      .par_iter()
      .map(|stimulus| self.jitter * unit_interval(key(self.seed, &[epoch, JITTER, u64::from(stimulus.row)])))
      .collect();

    let rounds = groups.iter().map(Vec::len).max().unwrap_or(0);
    let mut batches = Vec::new();

    // Sequential: each round's batches follow the last round's, and the work is a sort of a few hundred groups.
    for round in 0..rounds {
      for &task in &self.tasks {
        let mut order: Vec<(f64, u32, usize)> = self
          .stimuli
          .iter()
          .enumerate()
          .filter(|(at, stimulus)| stimulus.task == task && groups[*at].len() > round)
          .map(|(at, stimulus)| (f64::from(stimulus.words) + shifts[at], stimulus.row, at))
          .collect();
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        fill(
          order.iter().map(|&(_, _, at)| groups[at][round].as_slice()),
          self.batch as usize,
          &mut batches,
        );
      }
    }

    EpochPlan::new(epoch, &shuffled(self.seed, epoch, batches))
  }
}

impl Sampler for LengthBandsSampler {
  fn plan(&self, epoch: u64) -> Arc<EpochPlan> {
    self.memo.get(epoch, || self.build(epoch))
  }

  fn batch_size(&self) -> u32 {
    self.batch
  }
}

/// The stimuli of `readings` (sorted by task and stimulus), each with its readers.
fn stimuli(readings: &[Reading]) -> Vec<Stimulus> {
  readings
    .chunk_by(|a, b| (a.task, a.stimulus) == (b.task, b.stimulus))
    .map(|readers| Stimulus {
      task: readers[0].task,
      row: readers[0].stimulus,
      words: readers[0].words,
      readers: readers.iter().map(|reading| (reading.subject, reading.unit)).collect(),
    })
    .collect()
}

/// Appends to `batches` the batches `groups` fill, in order: whole groups, each batch up to `size` readings.
fn fill<'a>(groups: impl Iterator<Item = &'a [u32]>, size: usize, batches: &mut Vec<Vec<u32>>) {
  let mut current: Vec<u32> = Vec::with_capacity(size);

  for group in groups {
    if !current.is_empty() && current.len() + group.len() > size {
      batches.push(std::mem::replace(&mut current, Vec::with_capacity(size)));
    }

    current.extend_from_slice(group);
  }

  if !current.is_empty() {
    batches.push(current);
  }
}

/// A draw mapped to `[-0.5, 0.5)`: its top 53 bits as a fraction, less one half.
fn unit_interval(draw: u64) -> f64 {
  // 2^-53: the top 53 bits of a draw are an f64's whole mantissa, so the fraction is exact.
  const STEP: f64 = 1.0 / 9_007_199_254_740_992.0;

  #[expect(clippy::cast_precision_loss, reason = "a 53-bit integer is exact in an f64")]
  let fraction = (draw >> 11) as f64 * STEP;

  fraction - 0.5
}
