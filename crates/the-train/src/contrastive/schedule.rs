//! Where a batch sits in a run: its epoch and its index there, the update it belongs to, and the places the recipe
//! says to evaluate. Integers only, planned once from the sampler.

use crate::sampler::Sampler;

/// A run's batches over its epochs, and how they make updates and evaluations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Schedule {
  /// Batches read by the end of each epoch: `ends[e]` is the sum of the first `e + 1` epochs' lengths.
  pub ends: Vec<u64>,
  /// Batches per update.
  pub accumulate: u64,
  /// Updates in the run: whole updates only; a last batch that does not complete one is not read.
  pub total: u64,
  /// Epochs between two evaluations.
  pub every: u64,
}

impl Schedule {
  /// The schedule of `epochs` epochs of `sampler`'s plans, `accumulate` batches an update, evaluated every `every`
  /// epochs.
  pub(crate) fn new(sampler: &dyn Sampler, epochs: u64, accumulate: u64, every: u64) -> Self {
    let ends: Vec<u64> = (0..epochs)
      .scan(0_u64, |read, epoch| {
        *read += sampler.epoch_len(epoch);

        Some(*read)
      })
      .collect();
    let accumulate = accumulate.max(1);
    let total = ends.last().copied().unwrap_or(0) / accumulate;

    Self {
      ends,
      accumulate,
      total,
      every: every.max(1),
    }
  }

  /// The epoch batch `step` (counted from 0 over every epoch) is in; the last epoch for a step past the end.
  pub(crate) fn epoch_of(&self, step: u64) -> u64 {
    let epoch = self.ends.partition_point(|&end| end <= step);

    (epoch.min(self.ends.len().saturating_sub(1))) as u64
  }

  /// Batch `step` as (epoch, index in the epoch): where a feed starts to read it.
  pub(crate) fn position(&self, step: u64) -> (u64, u64) {
    let epoch = self.ends.partition_point(|&end| end <= step);
    let before = epoch.checked_sub(1).map_or(0, |last| self.ends[last]);

    (epoch as u64, step - before)
  }

  /// Epochs whole once `step` batches are read.
  fn whole(&self, step: u64) -> u64 {
    self.ends.partition_point(|&end| end <= step) as u64
  }

  /// Whether the update that took the batch count from `before` to `after` ends where the recipe evaluates: it
  /// finished an epoch whose count is a multiple of `every`, or it is the last update.
  pub(crate) fn evaluates(&self, before: u64, after: u64) -> bool {
    let finished = (self.whole(before) + 1..=self.whole(after)).any(|epochs| epochs.is_multiple_of(self.every));

    finished || after / self.accumulate == self.total
  }
}

#[cfg(test)]
mod tests {
  use super::Schedule;

  /// Three epochs of 3, 2 and 4 batches, one batch an update, evaluated every second epoch.
  fn schedule() -> Schedule {
    Schedule {
      ends: vec![3, 5, 9],
      accumulate: 1,
      total: 9,
      every: 2,
    }
  }

  #[test]
  fn a_batch_is_placed_in_its_epoch() {
    let schedule = schedule();

    assert_eq!(schedule.position(0), (0, 0));
    assert_eq!(schedule.position(3), (1, 0));
    assert_eq!(schedule.position(8), (2, 3));
    assert_eq!(schedule.epoch_of(9), 2, "past the end is the last epoch");
  }

  #[test]
  fn evaluations_fall_at_every_second_epoch_and_at_the_last_update() {
    let schedule = schedule();
    let at: Vec<u64> = (1..=9).filter(|&after| schedule.evaluates(after - 1, after)).collect();

    assert_eq!(at, [5, 9]);
  }
}
