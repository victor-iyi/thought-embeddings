//! [`UniformSampler`]: batches of one task, drawn without regard to length.

use std::sync::Arc;

use rayon::prelude::*;

use super::{EpochPlan, Memo, Sampler, UNIFORM, invalid, key, readings, shuffled};
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// Batches of one task drawn without regard to length: each task's training readings in an epoch's order, cut into
/// batches of `batch`, the batches shuffled.
#[derive(Debug)]
pub struct UniformSampler {
  /// Each task's training units, rising.
  tasks: Vec<Vec<u32>>,
  /// Readings per batch.
  batch: u32,
  /// The run's seed.
  seed: u64,
  /// The last epoch planned.
  memo: Memo,
}

impl UniformSampler {
  /// The sampler over the training readings of `frame`.
  ///
  /// # Errors
  ///
  /// [`SamplerError::Invalid`](super::SamplerError::Invalid) for a batch of 0;
  /// [`SamplerError::Empty`](super::SamplerError::Empty) when no training reading has a text.
  pub fn new(frame: &TrainFrame, batch: u32, seed: u64) -> Result<Self, TrainError> {
    if batch == 0 {
      return Err(invalid("a batch must hold at least one reading".to_owned()));
    }

    let readings = readings(frame)?;
    let mut tasks: Vec<Vec<u32>> = readings
      .chunk_by(|a, b| a.task == b.task)
      .map(|task| task.iter().map(|reading| reading.unit).collect())
      .collect();

    for units in &mut tasks {
      units.sort_unstable();
    }

    Ok(Self {
      tasks,
      batch,
      seed,
      memo: Memo::default(),
    })
  }

  /// Epoch `epoch`'s plan, built.
  fn build(&self, epoch: u64) -> EpochPlan {
    let batches: Vec<Vec<u32>> = self
      .tasks
      .par_iter()
      .flat_map_iter(|units| {
        let mut order: Vec<(u64, u32)> = units
          .iter()
          .map(|&unit| (key(self.seed, &[epoch, UNIFORM, u64::from(unit)]), unit))
          .collect();
        order.sort_unstable();

        order
          .chunks(self.batch as usize)
          .map(|batch| batch.iter().map(|&(_, unit)| unit).collect::<Vec<u32>>())
          .collect::<Vec<_>>()
      })
      .collect();

    EpochPlan::new(epoch, &shuffled(self.seed, epoch, batches))
  }
}

impl Sampler for UniformSampler {
  fn plan(&self, epoch: u64) -> Arc<EpochPlan> {
    self.memo.get(epoch, || self.build(epoch))
  }

  fn batch_size(&self) -> u32 {
    self.batch
  }
}
