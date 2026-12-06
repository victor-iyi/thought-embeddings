//! The sums a fit folds, epoch by epoch and chunk by chunk, in f64, and the parameters computed from them: a z-score's
//! means and scales, an alignment's shrunk inverse square root.

use rayon::prelude::*;

use super::Transform;
use super::eigen::inverse_sqrt;
use super::gram::add_upper;
use crate::error::ViewError;
use crate::frame::Frame;
use crate::table::code;

// Chunks and batches are counted in epochs, not threads, so the order sums are folded in, and with it every bit of
// the result, is the same on any machine.
/// Epochs summed into one partial before partials are folded.
const CHUNK_EPOCHS: usize = 32;

/// Chunks computed side by side before they are folded in order.
const BATCH_CHUNKS: usize = 64;

/// One chunk of one group's epochs.
#[derive(Debug, Clone, Copy)]
struct Chunk<'a> {
  /// The group.
  group: usize,
  /// Its epochs, as rows of the epochs table.
  rows: &'a [u32],
}

/// What a chunk, or a whole group, has summed so far.
#[derive(Debug, Clone)]
pub(super) struct Partial {
  /// Epochs that gave at least one valid row.
  pub(super) epochs: u64,
  /// Valid rows.
  pub(super) rows: u64,
  /// Invalid rows.
  pub(super) skipped: u64,
  /// Z-score: each channel's count of values seen; alignment: each channel pair's count of epochs where both are good.
  pub(super) count: Vec<u64>,
  /// Z-score: each channel's mean; alignment: unused.
  pub(super) mean: Vec<f64>,
  /// Z-score: each channel's sum of squared deviations; alignment: the sum of epoch covariances, `channels^2`.
  pub(super) second: Vec<f64>,
}

impl Partial {
  /// Nothing summed, for `channels` channels of `transform`.
  pub(super) fn empty(transform: Transform, channels: usize) -> Self {
    let second = match transform {
      Transform::ZScore => channels,
      Transform::Euclidean { .. } => channels * channels,
    };

    Self {
      epochs: 0,
      rows: 0,
      skipped: 0,
      count: vec![0; second],
      mean: vec![0.0; channels],
      second: vec![0.0; second],
    }
  }

  /// Adds `other`, which sums later epochs, to this one: counts and covariances add, moments merge by Chan's rule.
  #[expect(clippy::cast_precision_loss, reason = "counts of samples, far below 2^53")]
  pub(super) fn merge(&mut self, other: &Self, transform: Transform) {
    self.epochs += other.epochs;
    self.rows += other.rows;
    self.skipped += other.skipped;

    match transform {
      Transform::Euclidean { .. } => {
        for (sum, &add) in self.second.iter_mut().zip(&other.second) {
          *sum += add;
        }

        for (count, &add) in self.count.iter_mut().zip(&other.count) {
          *count += add;
        }
      }
      Transform::ZScore => {
        for c in 0..self.count.len() {
          let (na, nb) = (self.count[c] as f64, other.count[c] as f64);

          if other.count[c] == 0 {
            continue;
          }

          let n = na + nb;
          let delta = other.mean[c] - self.mean[c];

          self.mean[c] += delta * nb / n;
          self.second[c] += other.second[c] + delta * delta * na * nb / n;
          self.count[c] += other.count[c];
        }
      }
    }
  }
}

// Taking the first partial as it is, rather than merging it into an empty one, keeps a pool of one subject the bits of
// that subject's own partial: Chan's rule from zero scales each mean by `n / n`, which can move its last bit.
/// Adds `next`, which sums later epochs than `total`, to it: `next` as it is when nothing came before, merged by
/// Chan's rule otherwise.
///
/// Shown by the test `transform::tests::a_pooled_fit_merged_from_its_subjects_is_within_the_tolerance_of_one_pass`.
pub(super) fn fold_into(total: &mut Option<Partial>, next: Partial, transform: Transform) {
  match total {
    Some(total) => total.merge(&next, transform),
    None => *total = Some(next),
  }
}

/// Buffers one worker reuses from epoch to epoch.
#[derive(Debug, Default)]
struct Scratch {
  /// The epoch's prepared rows.
  rows: Vec<f32>,
  /// Each row's validity.
  valid: Vec<u8>,
  /// One epoch's per-channel sums, or its covariance.
  sums: Vec<f64>,
  /// One epoch's per-channel means.
  means: Vec<f64>,
}

/// Sums one epoch, prepared in `scratch`, into `partial`.
#[expect(clippy::cast_precision_loss, reason = "counts of samples, far below 2^53")]
fn add_epoch(partial: &mut Partial, scratch: &mut Scratch, good: &[bool], transform: Transform, width: usize) {
  let valid: usize = scratch.valid.iter().map(|&v| usize::from(v)).sum();
  let skipped = scratch.valid.len() - valid;

  partial.skipped += code(skipped).cast_unsigned();

  if valid == 0 {
    return;
  }

  partial.epochs += 1;
  partial.rows += code(valid).cast_unsigned();

  let rows = scratch
    .rows
    .chunks_exact(width)
    .zip(&scratch.valid)
    .filter(|&(_, &v)| v == 1)
    .map(|(row, _)| row);

  match transform {
    Transform::ZScore => {
      // Two passes over the epoch: its means, then its squared deviations; merged into the chunk by Chan's rule, in
      // the scratch the worker reuses, so an epoch allocates nothing.
      let (sums, means) = (&mut scratch.sums, &mut scratch.means);
      sums.clear();
      sums.resize(width, 0.0);

      for row in rows.clone() {
        for (sum, &value) in sums.iter_mut().zip(row) {
          *sum += f64::from(value);
        }
      }

      let n = valid as f64;
      means.clear();
      means.extend(sums.iter().map(|sum| sum / n));
      sums.fill(0.0);

      for row in rows {
        for ((sum, &value), &mean) in sums.iter_mut().zip(row).zip(means.iter()) {
          let deviation = f64::from(value) - mean;
          *sum += deviation * deviation;
        }
      }

      for c in (0..width).filter(|&c| good[c]) {
        let (before, total) = (
          partial.count[c] as f64,
          (partial.count[c] + code(valid).cast_unsigned()) as f64,
        );
        let delta = means[c] - partial.mean[c];

        partial.mean[c] += delta * n / total;
        partial.second[c] += sums[c] + delta * delta * before * n / total;
        partial.count[c] += code(valid).cast_unsigned();
      }
    }
    Transform::Euclidean { .. } => {
      // The upper triangle of the epoch's `X^T X` in f64, divided by the rows' count. Each entry adds its products in
      // row order from zero, exactly as a row-by-row loop would, so the bits do not move.
      let sums = &mut scratch.sums;
      sums.clear();
      sums.resize(width * width, 0.0);

      add_upper(rows, width, sums);

      let n = valid as f64;

      // A pair counts only epochs where both channels are good: a channel bad in some recordings is averaged over
      // the others, not pulled toward zero.
      for i in (0..width).filter(|&i| good[i]) {
        for j in (i..width).filter(|&j| good[j]) {
          partial.second[i * width + j] += sums[i * width + j] / n;
          partial.count[i * width + j] += 1;
        }
      }
    }
  }
}

// A chunk never crosses groups: each group's rows are cut into chunks from its first row, and each group's total is
// `Partial::empty` merged with its own chunks in chunk order, whatever the batch boundaries. So a group summed alone is
// the same bits as that group summed beside others, and a per-subject fit may take each group's total from a sum made
// for that subject alone.
/// Each group's sums over its rows (each group a slice of rows, borrowed), in group order: chunks summed side by side,
/// each group's merged in chunk order.
///
/// # Errors
///
/// As [`Frame::prepare`] fails, and [`ViewError::Cancelled`] once the frame's token fires.
pub(super) fn sum_groups(frame: &Frame, transform: Transform, groups: &[&[u32]]) -> Result<Vec<Partial>, ViewError> {
  let width = frame.channels().len();

  let chunks: Vec<Chunk<'_>> = groups
    .iter()
    .enumerate()
    .flat_map(|(group, rows)| rows.chunks(CHUNK_EPOCHS).map(move |rows| Chunk { group, rows }))
    .collect();

  let mut totals: Vec<Partial> = groups.iter().map(|_| Partial::empty(transform, width)).collect();

  for batch in chunks.chunks(BATCH_CHUNKS) {
    frame.cancel().check()?;

    let partials = batch
      .par_iter()
      .map_init(Scratch::default, |scratch, chunk| -> Result<Partial, ViewError> {
        let mut partial = Partial::empty(transform, width);

        for &row in chunk.rows {
          frame.cancel().check()?;

          let length = frame.length(row).unwrap_or(0);
          scratch.rows.resize(length * width, 0.0);
          scratch.valid.resize(length, 0);
          frame.prepare(row, &mut scratch.rows, &mut scratch.valid)?;

          let good = frame.source(row).map_or(&[][..], |source| source.kept.good());
          add_epoch(&mut partial, scratch, good, transform, width);
        }

        #[cfg(test)]
        prepared::add(frame, chunk.rows.len());

        Ok(partial)
      })
      .collect::<Result<Vec<_>, _>>()?;

    for (chunk, partial) in batch.iter().zip(&partials) {
      totals[chunk.group].merge(partial, transform);
    }
  }

  Ok(totals)
}

/// One group's shift and its scales or matrix, from what it summed.
#[expect(
  clippy::cast_precision_loss,
  reason = "counts of samples and channels, far below 2^53"
)]
pub(super) fn parameters(total: &Partial, transform: Transform, width: usize) -> (Vec<f64>, Vec<f64>) {
  match transform {
    Transform::ZScore => {
      let scale = (0..width)
        .map(|c| {
          let variance = if total.count[c] == 0 {
            0.0
          } else {
            total.second[c] / total.count[c] as f64
          };

          if variance > 0.0 { 1.0 / variance.sqrt() } else { 0.0 }
        })
        .collect();

      (total.mean.clone(), scale)
    }
    Transform::Euclidean { shrinkage } => {
      let mut mean = vec![0.0; width * width];

      for i in 0..width {
        for j in i..width {
          let epochs = total.count[i * width + j];
          let value = if epochs == 0 {
            0.0
          } else {
            total.second[i * width + j] / epochs as f64
          };
          (mean[i * width + j], mean[j * width + i]) = (value, value);
        }
      }

      // A channel no epoch saw has a zero row and column: it stays zero, so the inverse root gives it no weight, and
      // stays out of the mean eigenvalue, which it would pull down.
      let seen: Vec<bool> = (0..width).map(|i| total.count[i * width + i] > 0).collect();
      let channels = seen.iter().filter(|&&seen| seen).count().max(1) as f64;
      let trace = (0..width)
        .filter(|&i| seen[i])
        .map(|i| mean[i * width + i])
        .sum::<f64>()
        / channels;

      for i in 0..width {
        for j in 0..width {
          let target = if i == j && seen[i] { trace } else { 0.0 };
          mean[i * width + j] = (1.0 - shrinkage) * mean[i * width + j] + shrinkage * target;
        }
      }

      (vec![0.0; width], inverse_sqrt(&mean, width))
    }
  }
}

// Tests share the process, so each count is kept under the root of the store the frame writes to.
/// Test only: how many epochs fits have prepared, per store root.
#[cfg(test)]
pub(super) mod prepared {
  use std::collections::BTreeMap;
  use std::path::{Path, PathBuf};
  use std::sync::{Mutex, PoisonError};

  use crate::frame::Frame;

  /// Epochs prepared, by store root.
  static PREPARED: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

  /// Counts `epochs` prepared in `frame`.
  pub(in crate::transform) fn add(frame: &Frame, epochs: usize) {
    let mut counts = PREPARED.lock().unwrap_or_else(PoisonError::into_inner);

    *counts.entry(frame.store().root().to_path_buf()).or_default() += epochs as u64;
  }

  /// Epochs prepared so far by fits in the store at `root`.
  pub(in crate::transform) fn count(root: &Path) -> u64 {
    let counts = PREPARED.lock().unwrap_or_else(PoisonError::into_inner);

    counts.get(root).copied().unwrap_or(0)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn shrinkage_pulls_toward_the_mean_eigenvalue_of_the_channels_with_data_and_leaves_the_others_zero() {
    // Two channels with variances 1 and 3 and no covariance, and a third no epoch had data on.
    let width = 3;
    let mut total = Partial::empty(Transform::Euclidean { shrinkage: 0.5 }, width);

    total.second[0] = 1.0;
    total.second[4] = 3.0;
    total.count[0] = 1;
    total.count[4] = 1;
    total.count[1] = 1;
    total.count[3] = 1;

    let (_, root) = parameters(&total, Transform::Euclidean { shrinkage: 0.5 }, width);

    // Shrunk halfway toward 2, the mean of 1 and 3 (not toward 4 / 3, the mean over all three channels): 1.5 and 2.5.
    let expected = [1.0 / 1.5_f64.sqrt(), 1.0 / 2.5_f64.sqrt()];

    assert!((root[0] - expected[0]).abs() < 1e-12, "{root:?}");
    assert!((root[4] - expected[1]).abs() < 1e-12, "{root:?}");
    assert!(
      root[2 * width..]
        .iter()
        .chain([&root[2], &root[5]])
        .all(|&value| value == 0.0),
      "the channel without data gets no weight: {root:?}"
    );
  }
}
