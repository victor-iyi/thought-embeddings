//! The device side of the feed: the resident [`Arena`], and a step's upload into a [`DeviceBatch`].

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use rayon::prelude::*;
use the_compute::Compute;
use the_compute::ops::rows_index;
use the_nn::batch::{DeviceBatch, Tile};
use the_nn::dropout::{HostMasks, MaskSource, upload_keys};
use the_store::{Cancel, Key};
use the_view::{Batch, UNSET};

use super::FeedError;
use super::host::HostTile;
use super::masks::HostMaskBuffers;
use super::plan::{StepPlan, TilePlan};
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// Rows of epochs packed at once while the arena is built: a bound on the packing buffer.
const ARENA_CHUNK_ROWS: usize = 1 << 18;

/// Every training and validation sample of a frame on the device, once: `samples [R + 1, C]` and `valid [R + 1]`,
/// the last row zero, the target of every padding sample.
///
/// A step then sends integers only (each window's first row and length), and the device gathers its tiles. Once
/// built it is only read, so runs of one fold may share it behind an `Arc`.
#[derive(Clone, Debug)]
pub struct Arena {
  /// `[R + 1, C]` f32, the fit not applied.
  samples: Tensor<2>,
  /// `[R + 1]`: 1 for a recorded row, 0 for a gap and for the zero row.
  valid: Tensor<1, Int>,
  /// Rows, `R`, the zero row not counted.
  rows: usize,
  /// Channels, `C`.
  channels: usize,
  /// What it was built from, and where.
  identity: ArenaId,
}

/// What makes two arenas the same: everything [`Arena::build`] reads, and the device it uploads to.
///
/// The fit is not part of it, since the arena holds samples before any fit; the precision is not either, since the
/// arena is f32 whatever the run computes in. Two folds differ in their frame (its id carries the fold) and in the
/// epochs they pack, so they never share an arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaId {
  /// What the arena is built from.
  plan: ArenaPlan,
  /// The device the arena lives on.
  device: Device,
}

/// An [`ArenaId`] before it has a device: computed once per source, then placed on a device for each lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArenaPlan {
  /// The folded frame's id: the dataset, the view, the signal and the fold the samples are read from.
  frame: Key,
  /// The roles whose epochs the frame packs, by role code.
  roles: [bool; 4],
  /// BLAKE3 of the packed epochs and their lengths, in arena order, and of the kept channels' names.
  layout: Key,
  /// Rows, the zero row not counted.
  rows: usize,
  /// Channels.
  channels: usize,
}

impl ArenaPlan {
  /// The plan of the arena of `frame`, whose layout holds `rows` rows.
  pub(crate) fn of(frame: &TrainFrame, rows: usize) -> Self {
    let mut hasher = blake3::Hasher::new_derive_key("thought-embeddings 2026-11 resident arena layout");

    for &row in frame.epochs() {
      hasher.update(&row.to_le_bytes());
      hasher.update(&frame.length(row).to_le_bytes());
    }

    for channel in frame.channels() {
      hasher.update(&(channel.len() as u64).to_le_bytes());
      hasher.update(channel.as_bytes());
    }

    let mut roles = [false; 4];

    for (code, packs) in (0_u8..).zip(roles.iter_mut()) {
      *packs = frame.packs(code);
    }

    Self {
      frame: frame.id(),
      roles,
      layout: Key::from(hasher.finalize()),
      rows,
      channels: frame.channels().len(),
    }
  }

  /// Rows, the zero row not counted.
  pub(crate) const fn rows(&self) -> usize {
    self.rows
  }

  /// Channels.
  pub(crate) const fn channels(&self) -> usize {
    self.channels
  }

  /// The identity of this arena on the device of `compute`.
  pub(crate) fn on(&self, compute: &Compute) -> ArenaId {
    ArenaId {
      plan: self.clone(),
      device: compute.device().clone(),
    }
  }
}

impl ArenaId {
  /// The identity of the arena of `frame` on the device of `compute`.
  ///
  /// # Errors
  ///
  /// [`FeedError::Arena`] for more rows than a `u32` numbers.
  pub fn of(frame: &TrainFrame, compute: &Compute) -> Result<Self, TrainError> {
    let (_, rows) = arena_layout(frame)?;

    Ok(ArenaPlan::of(frame, rows).on(compute))
  }

  /// Rows, the zero row not counted.
  #[must_use]
  pub const fn rows(&self) -> usize {
    self.plan.rows
  }

  /// Channels.
  #[must_use]
  pub const fn channels(&self) -> usize {
    self.plan.channels
  }

  /// The device.
  #[must_use]
  pub const fn device(&self) -> &Device {
    &self.device
  }
}

/// Each epoch row's first row in the arena (indexed by row, [`UNSET`] for a row it lacks) and the arena's rows: the
/// training and validation epochs of `frame` end to end, in rising row order.
///
/// # Errors
///
/// [`FeedError::Arena`] when the rows pass what a `u32` numbers.
pub(crate) fn arena_layout(frame: &TrainFrame) -> Result<(Vec<u32>, usize), TrainError> {
  let mut start = vec![UNSET; frame.frame().lengths().len()];
  let mut rows = 0_u64;

  for &row in frame.epochs() {
    start[row as usize] = u32::try_from(rows).map_err(|_| FeedError::Arena(format!("{rows} rows")))?;
    rows += u64::from(frame.length(row));
  }

  // The zero row is row `rows`, so it too must be a u32.
  let rows = u32::try_from(rows).map_err(|_| FeedError::Arena(format!("{rows} rows")))?;

  Ok((start, rows as usize))
}

/// Bytes an arena of `rows` rows of `channels` channels takes on the device: f32 samples and a 32-bit valid flag a
/// row, the zero row included.
#[must_use]
pub fn arena_bytes(rows: usize, channels: usize) -> u64 {
  (rows as u64 + 1) * (channels as u64 * 4 + 4)
}

impl Arena {
  /// Packs every training and validation epoch of `frame` without the fit, in chunks, and uploads them as one
  /// tensor on the device of `compute`. Packing runs on the current rayon pool.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires between two chunks; the errors of
  /// [`Frame::pack`](the_view::Frame::pack); [`FeedError::Arena`] for more rows than a `u32` numbers.
  pub fn build(frame: &TrainFrame, compute: &Compute, cancel: &Cancel) -> Result<Self, TrainError> {
    Self::build_as(frame, ArenaId::of(frame, compute)?, compute, cancel)
  }

  /// [`build`](Self::build) for a caller that holds the arena's identity already, `identity` being the one
  /// [`ArenaId::of`] gives for `frame` on the device of `compute`.
  ///
  /// # Errors
  ///
  /// As [`build`](Self::build).
  pub(crate) fn build_as(
    frame: &TrainFrame,
    identity: ArenaId,
    compute: &Compute,
    cancel: &Cancel,
  ) -> Result<Self, TrainError> {
    let (rows, channels) = (identity.rows(), identity.channels());
    let mut samples: Vec<f32> = Vec::with_capacity((rows + 1) * channels);
    let mut valid: Vec<i32> = Vec::with_capacity(rows + 1);
    let mut batch = Batch::default();
    let mut epochs = frame.epochs();

    while !epochs.is_empty() {
      cancel.check().map_err(|_| TrainError::Cancelled)?;

      // A chunk is at least one epoch, and at most the bound once it holds one.
      let mut taken = 0;
      let mut chunk_rows = 0;

      while taken < epochs.len()
        && (taken == 0 || chunk_rows + frame.length(epochs[taken]) as usize <= ARENA_CHUNK_ROWS)
      {
        chunk_rows += frame.length(epochs[taken]) as usize;
        taken += 1;
      }

      frame.frame().pack(&epochs[..taken], None, &mut batch)?;
      samples.extend_from_slice(batch.samples());
      valid.extend(batch.valid().iter().map(|&flag| i32::from(flag)));
      epochs = &epochs[taken..];
    }

    samples.resize((rows + 1) * channels, 0.0);
    valid.resize(rows + 1, 0);

    let device = compute.device();

    Ok(Self {
      samples: Tensor::from_data(TensorData::new(samples, [rows + 1, channels]), device),
      valid: Tensor::from_data(TensorData::new(valid, [rows + 1]), device),
      rows,
      channels,
      identity,
    })
  }

  /// What the arena was built from, and where.
  #[must_use]
  pub const fn identity(&self) -> &ArenaId {
    &self.identity
  }

  /// Rows, the zero row not counted.
  #[must_use]
  pub const fn rows(&self) -> usize {
    self.rows
  }

  /// Bytes the arena takes on the device.
  #[must_use]
  pub fn bytes(&self) -> u64 {
    arena_bytes(self.rows, self.channels)
  }

  /// Tile `tile` gathered from the arena: `samples [W, T, C]` and `valid [W, T]`, `T` the shape's samples.
  ///
  /// The index is `where(0 <= t < len, start + t, R)` with `t = column - lead`, built from two short tensors and a
  /// broadcast, never from one `arange` as long as the output.
  fn gather(&self, tile: &TilePlan, device: &Device) -> (Tensor<3>, Tensor<2, Bool>) {
    let windows = tile.windows();
    let (samples, lead) = (tile.shape.samples(), tile.shape.lead());
    let pad = i64::try_from(self.rows).unwrap_or(i64::MAX);

    let start = ints(&tile.start, device);
    let len = ints(&tile.len, device);
    let (inner, _) = rows_index(start, len, samples - lead, 0, pad);
    let lead = Tensor::<2, Int>::full([windows, lead], pad, device);
    let index = Tensor::cat(vec![lead, inner], 1).reshape([windows * samples]);

    let x = self
      .samples
      .clone()
      .select(0, index.clone())
      .reshape([windows, samples, self.channels]);
    let valid = self
      .valid
      .clone()
      .select(0, index)
      .reshape([windows, samples])
      .equal_elem(1);

    (x, valid)
  }
}

/// Where a step's samples come from on the device.
#[derive(Debug)]
pub(crate) enum Samples<'a> {
  /// Packed on the host into the step's tiles, whose buffers move into the batch.
  Stream(&'a mut [HostTile]),
  /// Gathered from the arena.
  Resident(&'a Arena),
}

/// Uploads `plan` as a [`DeviceBatch`] on the device of `compute`: its samples from `samples`, its masks from
/// `masks` (`None`: the device builds them from the keys).
///
/// Host buffers are moved into the tensors, never copied here: this runs on the device thread, which the worker
/// exists to keep free of packing and allocation.
///
/// # Errors
///
/// The errors of [`HostMasks::upload`].
pub(crate) fn upload(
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
      Samples::Resident(arena) => arena.gather(tile, device),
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
