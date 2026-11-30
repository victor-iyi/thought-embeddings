//! The host side of a step: its packed tiles and masks, made in one ring slot and moved into the device batch.

use rayon::prelude::*;
use the_store::Cancel;
use the_view::Batch;

use super::device::roles_allowed;
use super::masks::{HostMaskBuffers, MaskSites};
use super::plan::StepPlan;
use super::side::SideTable;
use super::windowed::WindowedHost;
use super::{FeedError, to_usize};
use crate::error::TrainError;
use crate::guard::TrainFrame;
use crate::objective::MaskTables;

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

/// One chunk of a step `GradCache` cuts: its plan, and its tiles packed for the stream feed.
#[derive(Debug, Default)]
pub(crate) struct HostChunk {
  /// The chunk's plan: its readings padded to the chunk, at the step's position.
  pub(crate) plan: StepPlan,
  /// Its tiles; unused by the resident feed.
  pub(crate) tiles: Vec<HostTile>,
}

/// One ring slot: a step's tiles, masks and side table as host bytes, its chunks under `GradCache`, and the packing
/// buffer they are made from.
#[derive(Debug, Default)]
pub(crate) struct HostStep {
  /// The slot's place in the ring, so the feed can tell its slots apart.
  pub(crate) id: usize,
  /// The tiles packed for the stream feed; unused by the resident one.
  pub(crate) tiles: Vec<HostTile>,
  /// The host dropout masks.
  pub(crate) masks: HostMaskBuffers,
  /// Every integer table of the step: its loss masks', then its batch's or each chunk's.
  pub(crate) side: SideTable,
  /// The host half of the step's loss masks, when the feed builds them.
  pub(crate) loss: Option<MaskTables>,
  /// The chunks made so far; the first `used` are this step's.
  pub(crate) chunks: Vec<HostChunk>,
  /// Chunks in use this step; 0 when the step is not cut.
  pub(crate) used: usize,
  /// The windowed model's fixed windows of the step, when the feed lays them out.
  pub(crate) windowed: WindowedHost,
  /// The packing buffer.
  batch: Batch,
}

impl HostStep {
  /// An empty slot at place `id` of the ring.
  pub(crate) fn new(id: usize) -> Self {
    Self { id, ..Self::default() }
  }

  /// Bytes the slot's buffers hold: its tile and mask lists, its side table, its chunks' plans and tile lists, its
  /// windowed layout's buffers, and whatever tile, window or mask bytes it still holds (none once a step was
  /// uploaded: they moved into the device batch). The packing buffers' are not readable.
  pub(crate) fn capacity(&self) -> usize {
    tiles_capacity(self.tiles.capacity(), &self.tiles)
      + self.windowed.capacity()
      + self.masks.capacity()
      + self.side.capacity()
      + self.chunks.capacity() * size_of::<HostChunk>()
      + self
        .chunks
        .iter()
        .map(|chunk| chunk.plan.capacity() + tiles_capacity(chunk.tiles.capacity(), &chunk.tiles))
        .sum::<usize>()
  }

  /// Chunk `index` of the step, made when the slot has none there yet.
  pub(crate) fn chunk(&mut self, index: usize) -> &mut HostChunk {
    if self.chunks.len() <= index {
      self.chunks.resize_with(index + 1, HostChunk::default);
    }

    &mut self.chunks[index]
  }

  /// Packs the tiles of `plan` from `frame` into the slot's tiles; see [`pack_tiles`].
  ///
  /// # Errors
  ///
  /// As [`pack_tiles`].
  pub(crate) fn pack(&mut self, frame: &TrainFrame, plan: &StepPlan, cancel: &Cancel) -> Result<(), TrainError> {
    pack_tiles(frame, plan, cancel, &mut self.tiles, &mut self.batch)
  }

  /// Packs the tiles of chunk `index`'s plan from `frame` into that chunk's tiles; see [`pack_tiles`].
  ///
  /// # Errors
  ///
  /// As [`pack_tiles`].
  pub(crate) fn pack_chunk(&mut self, index: usize, frame: &TrainFrame, cancel: &Cancel) -> Result<(), TrainError> {
    let Self { chunks, batch, .. } = self;
    let chunk = &mut chunks[index];

    pack_tiles(frame, &chunk.plan, cancel, &mut chunk.tiles, batch)
  }

  /// Builds the host masks of `plan` at `sites` under `seed`, on the current rayon pool.
  pub(crate) fn masks(&mut self, sites: Option<&MaskSites>, plan: &StepPlan, seed: u64) {
    self.masks.build(sites, plan, seed);
  }
}

/// Packs the tiles of `plan` from `frame` into `tiles` through the packing buffer `batch`, without the fit, each window
/// after the stem's lead and zero padded; `cancel` is polled before each tile. Runs on the current rayon pool.
///
/// # Errors
///
/// [`TrainError::Cancelled`] when `cancel` fires; [`FeedError::Role`] for a packed epoch outside the training and
/// validation roles; [`FeedError::Batch`] when a packed epoch's length is not its plan's; the errors of
/// [`Frame::pack`](the_view::Frame::pack).
fn pack_tiles(
  frame: &TrainFrame,
  plan: &StepPlan,
  cancel: &Cancel,
  tiles: &mut Vec<HostTile>,
  batch: &mut Batch,
) -> Result<(), TrainError> {
  let channels = frame.channels().len();

  if tiles.len() < plan.tiles.len() {
    tiles.resize_with(plan.tiles.len(), HostTile::default);
  }

  for (tile, buffers) in plan.tiles.iter().zip(tiles.iter_mut()) {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let real = tile.epochs.iter().take_while(|&&row| row != the_view::UNSET).count();
    let (length, lead) = (tile.shape.samples(), tile.shape.lead());

    frame.frame().pack(&tile.epochs[..real], None, batch)?;

    if !roles_allowed(frame, batch) {
      return Err(FeedError::Role.into());
    }

    zeroed(&mut buffers.samples, tile.windows() * length * channels, 0.0);
    zeroed(&mut buffers.valid, tile.windows() * length, false);

    let batch = &*batch;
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

/// Bytes a tile list of `capacity` tiles holds, the buffers of its `tiles` included.
fn tiles_capacity(capacity: usize, tiles: &[HostTile]) -> usize {
  capacity * size_of::<HostTile>()
    + tiles
      .iter()
      .map(|tile| tile.samples.capacity() * size_of::<f32>() + tile.valid.capacity())
      .sum::<usize>()
}
