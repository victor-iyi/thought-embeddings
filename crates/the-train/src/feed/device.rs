//! The device side of the feed: the resident [`Arena`], and a step's [`DeviceBatch`] made from its side table and
//! samples.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use rayon::prelude::*;
use the_compute::Compute;
use the_compute::ops::rows_index;
use the_nn::batch::{DeviceBatch, Tile};
use the_nn::dropout::{HostMasks, MaskSource};
use the_store::{Cancel, Key};
use the_view::{Batch, UNSET};

use super::host::HostTile;
use super::masks::HostMaskBuffers;
use super::plan::{StepPlan, TilePlan};
use super::side::DeviceSide;
use super::thread::StepThread;
use super::{FeedError, FeedUploads};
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

/// An arena's samples and validity packed on the host, not yet on the device: [`pack`](Self::pack) may run on a
/// pool, while [`upload`](Self::upload) runs on the thread that owns the device stream.
///
/// # Examples
///
/// The test `an_arena_uploaded_on_a_pool_job_is_caught` in `feed::tests::thread` packs one on a pool and uploads it
/// on the owner; [`Arena::build`] does both on the calling thread.
#[derive(Debug)]
pub(crate) struct PackedArena {
  /// `[R + 1, C]` f32, the fit not applied, the zero row last.
  samples: Vec<f32>,
  /// `[R + 1]`: 1 for a recorded row, 0 for a gap and for the zero row.
  valid: Vec<i32>,
  /// What the arena is built from, and where it goes.
  identity: ArenaId,
}

impl PackedArena {
  /// Packs every training and validation epoch of `frame` without the fit, in chunks, `identity` being the one
  /// [`ArenaId::of`] gives for `frame`. Runs on the current rayon pool; nothing reaches the device.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires between two chunks; the errors of
  /// [`Frame::pack`](the_view::Frame::pack).
  ///
  /// # Examples
  ///
  /// [`Arena::build`] runs it; the test `an_arena_uploaded_on_a_pool_job_is_caught` in `feed::tests::thread` runs it
  /// on a pool.
  pub(crate) fn pack(frame: &TrainFrame, identity: ArenaId, cancel: &Cancel) -> Result<Self, TrainError> {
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

    Ok(Self {
      samples,
      valid,
      identity,
    })
  }

  /// The arena on the device of `compute`, its host buffers moved into the tensors without a copy, on `on`: the
  /// thread that owns the device stream the arena is first read on.
  ///
  /// # Panics
  ///
  /// In debug builds, when the calling thread is not `on`.
  ///
  /// # Examples
  ///
  /// [`Arena::build`] runs it on the calling thread; the test `an_arena_uploaded_on_a_pool_job_is_caught` in
  /// `feed::tests::thread` shows the panic for an upload on a pool's job.
  pub(crate) fn upload(self, compute: &Compute, on: StepThread) -> Arena {
    on.check("PackedArena::upload");

    let Self {
      samples,
      valid,
      identity,
    } = self;
    let (rows, channels) = (identity.rows(), identity.channels());
    let device = compute.device();

    Arena {
      samples: Tensor::from_data(TensorData::new(samples, [rows + 1, channels]), device),
      valid: Tensor::from_data(TensorData::new(valid, [rows + 1]), device),
      rows,
      channels,
      identity,
    }
  }
}

impl Arena {
  /// Packs every training and validation epoch of `frame` without the fit, in chunks, and uploads them as one
  /// tensor on the device of `compute`, on the calling thread. Packing runs on the current rayon pool.
  ///
  /// The upload is made once, on the calling thread, which must be a step thread: never a feed's worker or a job of
  /// its pool. A shared arena is uploaded by the run that first leases it, on that run's thread, and then read by any
  /// run on the same device from its own thread; the backend orders those reads after the upload.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires between two chunks; the errors of
  /// [`Frame::pack`](the_view::Frame::pack); [`FeedError::Arena`] for more rows than a `u32` numbers.
  ///
  /// # Panics
  ///
  /// In debug builds, when called on a feed's worker or a job of its pool.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_store::Cancel;
  /// use the_train::feed::Arena;
  /// use the_train::guard::TrainFrame;
  /// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let sentence = || serde_json::from_value(serde_json::json!("sentence"));
  /// let view = View::open(&store, "readers")?;
  /// let epochs = view.epochs(&Epoch::new(sentence()?, "eeg"))?;
  /// let masks = view.masks(&epochs, sentence()?)?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, sentence()?))?;
  /// let frame = TrainFrame::new(view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?, &splits)?;
  ///
  /// // Built on this thread, a step thread: uploaded here once, then read by any run on the same device.
  /// let arena = Arena::build(&frame, &the_train::testing::test_compute()?, &Cancel::new())?;
  ///
  /// assert!(arena.rows() > 0, "every training and validation row is on the device");
  /// # Ok(())
  /// # }
  /// ```
  pub fn build(frame: &TrainFrame, compute: &Compute, cancel: &Cancel) -> Result<Self, TrainError> {
    Self::build_as(frame, ArenaId::of(frame, compute)?, compute, cancel)
  }

  /// [`build`](Self::build) for a caller that holds the arena's identity already, `identity` being the one
  /// [`ArenaId::of`] gives for `frame` on the device of `compute`: [`PackedArena::pack`], then
  /// [`PackedArena::upload`], both on the calling thread.
  ///
  /// # Errors
  ///
  /// As [`build`](Self::build).
  ///
  /// # Examples
  ///
  /// [`build`](Self::build) runs it, and so does a shared arena's first lease; the test
  /// `a_shared_arena_is_read_on_another_thread_as_on_its_own` in `feed::tests::thread` leases one.
  pub(crate) fn build_as(
    frame: &TrainFrame,
    identity: ArenaId,
    compute: &Compute,
    cancel: &Cancel,
  ) -> Result<Self, TrainError> {
    Ok(PackedArena::pack(frame, identity, cancel)?.upload(compute, StepThread::current()))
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

  /// Tile `tile` gathered from the arena, each window's first row and length given on the device: `samples
  /// [W, T, C]` and `valid [W, T]`, `T` the shape's samples.
  ///
  /// The index is `where(0 <= t < len, start + t, R)` with `t = column - lead`, built from two short tensors and a
  /// broadcast, never from one `arange` as long as the output.
  pub(super) fn gather(
    &self,
    tile: &TilePlan,
    (start, len): (Tensor<1, Int>, Tensor<1, Int>),
    device: &Device,
  ) -> (Tensor<3>, Tensor<2, Bool>) {
    let windows = tile.windows();
    let (samples, lead) = (tile.shape.samples(), tile.shape.lead());
    let pad = i64::try_from(self.rows).unwrap_or(i64::MAX);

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
