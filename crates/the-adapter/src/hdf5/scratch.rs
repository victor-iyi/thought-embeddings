//! Working buffers and state the reader keeps from one read to the next, so a parse allocates them once.

use std::collections::HashSet;

use super::dataset::ChunkEntry;

// Stored chunks are read in file order, then inflated together; a dataset whose chunks claim more is inflated in
// several batches, so a forged B-tree of huge chunks holds no more than this (plus one chunk) at once.
/// The most stored chunk bytes held at once for inflating.
pub(super) const RAW_BATCH: usize = 32 << 20;

// 256 KiB of entries: room for a dataset of a few thousand chunks, kept so the next dataset allocates nothing; a
// longer list (a forged B-tree may list millions) is given back.
/// The most chunk entries kept allocated between two reads.
pub(super) const KEPT_LEAVES: usize = 1 << 12;

/// Buffers and state one read uses and the next reuses.
///
/// A read reuses only the room of these lists, never what an earlier read left in them, and each list a forged file
/// could grow is cut back to a bound before the next read.
#[derive(Default)]
pub(super) struct Scratch {
  /// The (absolute offset, length) of each block of the object header being read.
  pub(super) header_blocks: Vec<(u64, u64)>,
  /// The B-tree nodes the current traversal has visited.
  pub(super) seen: HashSet<u64>,
  /// The B-tree nodes the current traversal has still to visit, each with its depth; the next one is last.
  pub(super) nodes: Vec<(u64, usize)>,
  /// The symbol nodes of the group being listed, in name order.
  pub(super) symbol_nodes: Vec<u64>,
  /// The (name offset in the local heap, object address) of each member of the group being listed.
  pub(super) symbols: Vec<(usize, u64)>,
  /// The chunks of the dataset being read, in B-tree order.
  pub(super) leaves: Vec<ChunkEntry>,
  /// What reading those chunks needs.
  pub(super) chunks: Chunks,
}

/// Buffers for reading the chunks of one dataset, kept apart from the rest so they can be lent out beside the reader.
#[derive(Default)]
pub(super) struct Chunks {
  /// One bit per cell of the dataset's chunk grid: set once a chunk claims the cell.
  pub(super) claimed: Vec<u64>,
  /// Stored bytes of the chunks waiting to be inflated together; at most [`RAW_BATCH`] plus one chunk.
  pub(super) raw: Vec<u8>,
  /// The chunks waiting in `raw`.
  pub(super) pending: Vec<Pending>,
  /// The chunks waiting in `raw` to be decoded whole and copied into place (chunks narrower than a row).
  pub(super) tiles: Vec<Tile>,
  /// The decoded chunks of `tiles`, one stride each.
  pub(super) decoded: Vec<u8>,
  /// One stored chunk that is placed by copying.
  pub(super) chunk_raw: Vec<u8>,
  /// One decoded chunk that is placed by copying.
  pub(super) chunk: Vec<u8>,
  /// The inflated, still shuffled, bytes of one chunk.
  pub(super) shuffled: Vec<u8>,
}

impl Chunks {
  /// Empties the buffers a dataset's chunks went through, keeping at most one batch's capacity in each.
  ///
  /// The batch's list of chunks keeps room for [`KEPT_LEAVES`] of them, and the grid's bitmap a bit for each.
  ///
  /// The chunks of one dataset, however large a forged file says they are, are not held for the life of the file.
  pub(super) fn release(&mut self) {
    // A dataset of many tiny chunks queues them all in one batch: as many entries as the B-tree's leaves, whose own
    // list is cut back to `KEPT_LEAVES` after each read.
    self.pending.clear();
    self.pending.shrink_to(KEPT_LEAVES);
    self.tiles.clear();
    self.tiles.shrink_to(KEPT_LEAVES);
    self.claimed.clear();
    self.claimed.shrink_to(KEPT_LEAVES.div_ceil(64));

    for buffer in [
      &mut self.raw,
      &mut self.decoded,
      &mut self.chunk_raw,
      &mut self.chunk,
      &mut self.shuffled,
    ] {
      buffer.clear();
      buffer.shrink_to(RAW_BATCH);
    }
  }
}

/// A stored chunk waiting to be inflated into its rows of the dataset.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pending {
  /// Where its rows start in the dataset's bytes.
  pub(super) dst: usize,
  /// How many of its bytes lie inside the dataset: all of them, or fewer for a chunk at the dataset's last rows.
  pub(super) rows: usize,
  /// Where its stored bytes start in [`Chunks::raw`].
  pub(super) raw: usize,
  /// How many stored bytes it has.
  pub(super) len: usize,
  /// Its absolute file offset, for errors.
  pub(super) at: u64,
}

/// A stored chunk waiting to be inflated whole, then copied into place.
#[derive(Debug, Clone, Copy)]
pub(super) struct Tile {
  /// Which of the dataset's chunks it is, by position in the B-tree's list.
  pub(super) leaf: usize,
  /// Where its stored bytes start in [`Chunks::raw`].
  pub(super) raw: usize,
  /// How many stored bytes it has.
  pub(super) len: usize,
  /// Its absolute file offset, for errors.
  pub(super) at: u64,
  /// The element size to unshuffle with once inflated, if its filters shuffle.
  pub(super) shuffle: Option<usize>,
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn released_buffers_are_empty_and_hold_at_most_one_batch_each() {
    let mut chunks = Chunks::default();
    let large = RAW_BATCH + (1 << 20);

    // A chunk larger than a batch went through every buffer; a small one was queued.
    for buffer in [
      &mut chunks.raw,
      &mut chunks.chunk_raw,
      &mut chunks.chunk,
      &mut chunks.shuffled,
    ] {
      buffer.resize(large, 0);
    }

    // A dataset of many tiny chunks queued them all, and claimed a cell of the grid for each.
    let many = 4 * KEPT_LEAVES;

    let tiny = Pending {
      dst: 0,
      rows: 1,
      raw: 0,
      len: 1,
      at: 0,
    };

    chunks.pending.resize(many, tiny);
    chunks.claimed.resize(many.div_ceil(64), 0);

    chunks.release();

    for buffer in [&chunks.raw, &chunks.chunk_raw, &chunks.chunk, &chunks.shuffled] {
      assert_eq!(buffer.len(), 0);
      assert!(buffer.capacity() <= RAW_BATCH, "{} bytes kept", buffer.capacity());
    }

    assert_eq!((chunks.pending.len(), chunks.claimed.len()), (0, 0));
    assert!(
      chunks.pending.capacity() <= KEPT_LEAVES,
      "{} entries kept",
      chunks.pending.capacity()
    );
    assert!(chunks.claimed.capacity() <= KEPT_LEAVES.div_ceil(64));

    // What fits a batch is kept for the next dataset.
    chunks.raw.resize(RAW_BATCH / 2, 0);
    chunks.release();

    assert!(chunks.raw.capacity() >= RAW_BATCH / 2);
  }
}
