//! The host side of a step: its packed tiles and masks, made in one ring slot and moved into the device batch.

use rayon::prelude::*;
use the_store::Cancel;
use the_view::Batch;

use super::device::roles_allowed;
use super::masks::{HostMaskBuffers, MaskSites};
use super::plan::StepPlan;
use super::{FeedError, to_usize};
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// One tile's samples and validity, zero padded: `[W, T, C]` f32 and `[W, T]` flags.
///
/// The upload moves both into the device batch without a copy, so they are made afresh, on the worker, each step:
/// the tensor needs that memory anyway, and a buffer kept here would only add a copy on the device thread.
#[derive(Clone, Debug, Default)]
pub(crate) struct HostTile {
  /// `[W, T, C]` samples, the fit not applied.
  pub(crate) samples: Vec<f32>,
  /// `[W, T]`: true where a sample is a recorded one.
  pub(crate) valid: Vec<bool>,
}

/// Sets `buffer` to `len` copies of `zero`: in place when it has the room, else as a fresh allocation.
///
/// A buffer moved into a device batch comes back empty; `vec!` of a zero value then asks the allocator for zeroed
/// memory, which skips the pass a `resize` would make over the largest buffer of the step.
pub(crate) fn zeroed<T: Clone>(buffer: &mut Vec<T>, len: usize, zero: T) {
  if buffer.capacity() >= len {
    buffer.clear();
    buffer.resize(len, zero);
  } else {
    *buffer = vec![zero; len];
  }
}

/// One ring slot: a step's tiles and masks as host bytes, and the packing buffer they are made from.
#[derive(Debug, Default)]
pub(crate) struct HostStep {
  /// The slot's place in the ring, so the feed can tell its slots apart.
  pub(crate) id: usize,
  /// The tiles packed for the stream feed; unused by the resident one.
  pub(crate) tiles: Vec<HostTile>,
  /// The host dropout masks.
  pub(crate) masks: HostMaskBuffers,
  /// The packing buffer.
  batch: Batch,
}

impl HostStep {
  /// An empty slot at place `id` of the ring.
  pub(crate) fn new(id: usize) -> Self {
    Self { id, ..Self::default() }
  }

  /// Bytes the slot's buffers hold: its tile and mask lists, and whatever tile or mask bytes it still holds (none
  /// once a step was uploaded: they moved into the device batch). The packing buffer's are not readable.
  pub(crate) fn capacity(&self) -> usize {
    self.tiles.capacity() * size_of::<HostTile>()
      + self
        .tiles
        .iter()
        .map(|tile| tile.samples.capacity() * size_of::<f32>() + tile.valid.capacity())
        .sum::<usize>()
      + self.masks.capacity()
  }

  /// Packs the tiles of `plan` from `frame` without the fit, each window after the stem's lead and zero padded;
  /// `cancel` is polled before each tile. Runs on the current rayon pool.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires; [`FeedError::Role`] for a packed epoch outside the training and
  /// validation roles; [`FeedError::Batch`] when a packed epoch's length is not its plan's; the errors of
  /// [`Frame::pack`](the_view::Frame::pack).
  pub(crate) fn pack(&mut self, frame: &TrainFrame, plan: &StepPlan, cancel: &Cancel) -> Result<(), TrainError> {
    let channels = frame.channels().len();

    if self.tiles.len() < plan.tiles.len() {
      self.tiles.resize_with(plan.tiles.len(), HostTile::default);
    }

    for (tile, buffers) in plan.tiles.iter().zip(&mut self.tiles) {
      cancel.check().map_err(|_| TrainError::Cancelled)?;

      let real = tile.epochs.iter().take_while(|&&row| row != the_view::UNSET).count();
      let (length, lead) = (tile.shape.samples(), tile.shape.lead());

      frame.frame().pack(&tile.epochs[..real], None, &mut self.batch)?;

      if !roles_allowed(frame, &self.batch) {
        return Err(FeedError::Role.into());
      }

      zeroed(&mut buffers.samples, tile.windows() * length * channels, 0.0);
      zeroed(&mut buffers.valid, tile.windows() * length, false);

      let batch = &self.batch;
      let offsets = batch.offsets();

      buffers
        .samples
        .par_chunks_mut(length * channels)
        .zip(buffers.valid.par_chunks_mut(length))
        .take(real)
        .enumerate()
        .try_for_each(|(at, (samples, valid))| {
          let (first, end) = (to_usize(offsets[at]), to_usize(offsets[at + 1]));

          if end - first != tile.len[at] as usize || lead + end - first > length {
            return Err(FeedError::Batch(format!(
              "epoch {} packed {} rows where its plan holds {} in {length} samples",
              tile.epochs[at],
              end - first,
              tile.len[at]
            )));
          }

          samples[lead * channels..(lead + end - first) * channels].copy_from_slice(batch.epoch(at));
          for (flag, &packed) in valid[lead..lead + end - first]
            .iter_mut()
            .zip(&batch.valid()[first..end])
          {
            *flag = packed != 0;
          }

          Ok(())
        })?;
    }

    Ok(())
  }

  /// Builds the host masks of `plan` at `sites` under `seed`, on the current rayon pool.
  pub(crate) fn masks(&mut self, sites: Option<&MaskSites>, plan: &StepPlan, seed: u64) {
    self.masks.build(sites, plan, seed);
  }
}
