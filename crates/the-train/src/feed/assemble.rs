//! A step's [`DeviceBatch`] made on the device thread from its side table, its samples and its masks, and the host
//! checks and conversions the layouts share.

use burn::tensor::{Bool, Device, Tensor, TensorData};
use rayon::prelude::*;
use the_compute::Compute;
use the_nn::batch::{DeviceBatch, Tile};
use the_nn::dropout::{HostMasks, MaskSource};
use the_view::Batch;

use super::FeedUploads;
use super::device::Arena;
use super::host::HostTile;
use super::masks::HostMaskBuffers;
use super::plan::StepPlan;
use super::side::DeviceSide;
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// Where a step's samples come from on the device.
#[derive(Debug)]
pub(crate) enum Samples<'a> {
  /// Packed on the host into the step's tiles, whose buffers move into the batch.
  Stream(&'a mut [HostTile]),
  /// Gathered from the arena.
  Resident(&'a Arena),
}

/// Makes `plan`'s [`DeviceBatch`] on the device of `compute`: its integer tables cut from `side` (the step's side
/// table, at this batch's tables), its samples from `samples`, its masks from `masks` (`None`: the device builds them
/// from the keys).
///
/// Host buffers are moved into the tensors, never copied here: this runs on the device thread, which the worker
/// exists to keep free of packing and allocation.
///
/// # Errors
///
/// The errors of [`DeviceSide::ints`] and of [`HostMasks::upload`].
pub(crate) fn assemble(
  plan: &StepPlan,
  mut samples: Samples<'_>,
  masks: Option<&mut HostMaskBuffers>,
  side: &mut DeviceSide,
  (seed, channels): (u64, usize),
  compute: &Compute,
  uploads: &mut FeedUploads,
) -> Result<DeviceBatch, TrainError> {
  let device = compute.device();
  let mut tiles = Vec::with_capacity(plan.tiles.len());

  for (index, tile) in plan.tiles.iter().enumerate() {
    let (windows, length) = (tile.windows(), tile.shape.samples());
    let (x, valid) = match &mut samples {
      Samples::Stream(host) => {
        side.skip();
        side.skip();

        let buffers = &mut host[index];
        let x = Tensor::from_data(
          TensorData::new(std::mem::take(&mut buffers.samples), [windows, length, channels]),
          device,
        );
        let valid = Tensor::from_data(
          TensorData::new(std::mem::take(&mut buffers.valid), [windows, length]),
          device,
        );
        uploads.samples += 2;

        (x, valid)
      }
      Samples::Resident(arena) => {
        let start = side.ints([windows])?;
        let len = side.ints([windows])?;

        arena.gather(tile, (start, len), device)
      }
    };

    tiles.push(Tile {
      samples: x,
      valid,
      class: side.ints([windows])?,
      keys: side.ints([windows])?,
      tokens: tile.shape.tokens as usize,
      windows,
    });
  }

  let (rows, slots) = (plan.rows(), plan.slots as usize);
  let place = side.ints([rows * slots])?;
  let word_mask = side.flags([rows, slots])?;
  let keys = side.ints([rows])?;

  let source = match masks {
    Some(buffers) => {
      let mut host = HostMasks::new();

      for mask in buffers.masks_mut() {
        host.upload(
          mask.group,
          mask.site,
          std::mem::take(&mut mask.bytes),
          [mask.rows, mask.per_row],
          device,
        )?;
        uploads.masks += 1;
      }

      MaskSource::Host(host)
    }
    None => MaskSource::Device,
  };

  Ok(DeviceBatch {
    tiles,
    place,
    word_mask,
    keys,
    rows,
    words: slots,
    update: plan.update,
    seed,
    masks: source,
  })
}

/// `flags` (one byte each, non-zero true) as a boolean tensor of `shape` on `device`.
pub(crate) fn bools<const D: usize>(flags: &[u8], shape: [usize; D], device: &Device) -> Tensor<D, Bool> {
  let values: Vec<bool> = flags.iter().map(|&flag| flag != 0).collect();

  Tensor::from_data(TensorData::new(values, shape), device)
}

/// Whether every packed epoch of `batch` has a role `frame` packs: training or validation, unless the frame is the
/// one a held-out evaluation built.
pub(crate) fn roles_allowed(frame: &TrainFrame, batch: &Batch) -> bool {
  batch.roles().par_iter().all(|&role| frame.packs(role))
}
