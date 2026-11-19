//! Readings through the model with dropout off, a batch at a time, back on the host: what validation and the
//! held-out evaluation score.

use burn::tensor::Tensor;
use the_compute::Compute;
use the_nn::batch::{DeviceBatch, FitOp};
use the_nn::model::{Mode, Model};
use the_store::Cancel;

use super::ContrastiveError;
use crate::error::TrainError;
use crate::feed::legacy::LegacyHost;
use crate::feed::{Feed, FeedError, Ladder, StepPlan};

/// How a batch reaches the model: the encoder's packed tiles, or the Python-equivalent arm's fixed windows.
pub(crate) struct Layout<'a> {
  /// The arm's window and its buffers; `None` for the encoder.
  pub legacy: Option<&'a mut (usize, LegacyHost)>,
  /// The tile shapes, which also round the arm's word axis.
  pub ladder: &'a Ladder,
  /// The run's seed.
  pub seed: u64,
  /// The device.
  pub compute: &'a Compute,
}

/// The sentence vectors `[B, d_e]` of one step in `mode`: `batch` itself for the encoder, the step's fixed windows for
/// the Python-equivalent arm, which lays them out from the plan alone and reads no batch.
///
/// # Errors
///
/// [`FeedError::Batch`] for the encoder with no batch; the errors of the arm's layout.
pub(crate) fn encode(
  model: &Model,
  feed: &Feed,
  (batch, plan): (Option<&DeviceBatch>, &StepPlan),
  fit: &FitOp,
  layout: &mut Layout<'_>,
  mode: Mode,
) -> Result<Tensor<2>, TrainError> {
  match layout.legacy.as_deref_mut() {
    None => {
      let batch = batch.ok_or_else(|| FeedError::Batch("the encoder reads a packed step, not a plan".to_owned()))?;

      Ok(model.encode(batch, fit, mode))
    }
    Some((window, host)) => {
      host.build(feed.source(), plan, *window, layout.ladder)?;
      let fixed = host.upload(plan, layout.seed, layout.compute);

      Ok(model.encode(&fixed, fit, mode))
    }
  }
}

/// The vectors of `units`, `rows` readings a batch, dropout off, as `units.len()` rows of f32 in that order.
///
/// # Errors
///
/// [`TrainError::Cancelled`] when `cancel` fires between two batches; the feed's errors for a unit it does not hold;
/// [`ContrastiveError::Read`] when a vector cannot be read back.
pub(crate) fn embed_units(
  model: &Model,
  feed: &mut Feed,
  fit: &FitOp,
  layout: &mut Layout<'_>,
  units: &[u32],
  rows: usize,
  cancel: &Cancel,
) -> Result<Vec<f32>, TrainError> {
  let rows = rows.max(1);
  let mut values = Vec::new();
  let mut parts = Vec::with_capacity(READ_EVERY);
  let mut pending = 0;

  // In order on the one device thread: each batch queues device work and its rows follow the units' order. Rows stay
  // on the device and are read back `READ_EVERY` batches at a time, so a batch rarely waits for the one before it and
  // the device holds a bounded share of the output.
  for chunk in units.chunks(rows) {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    // The arm lays its fixed windows out itself: its readings are planned, never packed into tiles or uploaded.
    let (batch, plan) = if layout.legacy.is_some() {
      (None, feed.plan_of(chunk)?)
    } else {
      let (batch, plan) = feed.batch_of(chunk)?;

      (Some(batch), plan)
    };
    let z = encode(model, feed, (batch.as_ref(), &plan), fit, layout, Mode::Evaluate)?;
    let [padded, dim] = z.dims();

    parts.push(if padded == chunk.len() {
      z
    } else {
      z.slice([0..chunk.len(), 0..dim])
    });
    pending += chunk.len();
    feed.recycle(plan);

    if parts.len() == READ_EVERY {
      read_into(&mut values, &mut parts, pending, units.len())?;
      pending = 0;
    }
  }

  read_into(&mut values, &mut parts, pending, units.len())?;

  Ok(values)
}

/// Batches whose rows are read back to the host together.
const READ_EVERY: usize = 16;

/// Reads `parts` (`rows` rows in all) into `values`, reserved for `total` rows once the width is known.
///
/// # Errors
///
/// [`ContrastiveError::Read`] when the rows cannot be read back.
fn read_into(values: &mut Vec<f32>, parts: &mut Vec<Tensor<2>>, rows: usize, total: usize) -> Result<(), TrainError> {
  if parts.is_empty() {
    return Ok(());
  }

  let read = read_rows(Tensor::cat(std::mem::take(parts), 0), rows)?;

  if values.is_empty() {
    values.reserve_exact((read.len() / rows.max(1)) * total);
  }

  values.extend(read);

  Ok(())
}

/// The first `rows` rows of `z` on the host.
///
/// # Errors
///
/// [`ContrastiveError::Read`] when the tensor cannot be read back.
pub(crate) fn read_rows(z: Tensor<2>, rows: usize) -> Result<Vec<f32>, TrainError> {
  let [_, dim] = z.dims();
  let mut values = z
    .into_data()
    .convert::<f32>()
    .try_into_vec::<f32>()
    .map_err(|error| ContrastiveError::Read(format!("{error:?}")))?;

  values.truncate(rows * dim);

  Ok(values)
}
