//! The feed's upload as it was before the side table, each table on its own: the reference the side table's
//! tensors are held equal to.

use burn::tensor::{Device, Int, Tensor, TensorData};
use the_compute::Compute;
use the_nn::batch::{DeviceBatch, Tile};
use the_nn::dropout::{HostMasks, MaskSource, upload_keys};

use crate::error::TrainError;
use crate::feed::assemble::Samples;
use crate::feed::masks::HostMaskBuffers;
use crate::feed::plan::StepPlan;

/// Uploads `plan` as a [`DeviceBatch`] the way the feed did before its side table, each table on its own: the
/// reference the side table's tensors are held equal to. On the device of `compute`: its samples from `samples`, its masks from
/// `masks` (`None`: the device builds them from the keys).
///
/// Host buffers are moved into the tensors, never copied here: this runs on the device thread, which the worker
/// exists to keep free of packing and allocation.
///
/// # Errors
///
/// The errors of [`HostMasks::upload`].
pub(super) fn upload(
  plan: &StepPlan,
  mut samples: Samples<'_>,
  masks: Option<&mut HostMaskBuffers>,
  (seed, channels): (u64, usize),
  compute: &Compute,
) -> Result<DeviceBatch, TrainError> {
  let device = compute.device();
  let mut tiles = Vec::with_capacity(plan.tiles.len());

  for (index, tile) in plan.tiles.iter().enumerate() {
    let (windows, length) = (tile.windows(), tile.shape.samples());
    let (x, valid) = match &mut samples {
      Samples::Stream(host) => {
        let buffers = &mut host[index];
        let x = Tensor::from_data(
          TensorData::new(std::mem::take(&mut buffers.samples), [windows, length, channels]),
          device,
        );
        let valid = Tensor::from_data(
          TensorData::new(std::mem::take(&mut buffers.valid), [windows, length]),
          device,
        );

        (x, valid)
      }
      Samples::Resident(arena) => arena.gather(tile, (ints(&tile.start, device), ints(&tile.len, device)), device),
    };

    tiles.push(Tile {
      samples: x,
      valid,
      class: Tensor::from_data(
        TensorData::new(
          tile.class.iter().map(|&class| i32::from(class)).collect::<Vec<i32>>(),
          [windows],
        ),
        device,
      ),
      keys: upload_keys(&tile.keys, device),
      tokens: tile.shape.tokens as usize,
      windows,
    });
  }

  let (rows, slots) = (plan.rows(), plan.slots as usize);

  // Sequential: `B * L` flags are far too few to pay for a dispatch, and this is the device thread.
  let word_mask: Vec<bool> = plan
    .words
    .iter()
    .flat_map(|&words| (0..slots).map(move |slot| slot < usize::from(words)))
    .collect();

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
      }

      MaskSource::Host(host)
    }
    None => MaskSource::Device,
  };

  Ok(DeviceBatch {
    tiles,
    place: ints(&plan.place, device),
    word_mask: Tensor::from_data(TensorData::new(word_mask, [rows, slots]), device),
    keys: upload_keys(&plan.units, device),
    rows,
    words: slots,
    update: plan.update,
    seed,
    masks: source,
  })
}

/// `values` as an integer tensor on `device`, each kept bit for bit as a 32-bit integer.
fn ints(values: &[u32], device: &Device) -> Tensor<1, Int> {
  upload_keys(values, device)
}
