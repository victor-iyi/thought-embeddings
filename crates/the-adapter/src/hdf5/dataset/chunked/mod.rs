//! Chunked datasets.
//!
//! Walking the chunk B-tree, checking the chunks tile the dataset, then reading each chunk into its place.

use std::io::{Read, Seek};

use super::MAX_DATASET_BYTES;
use super::inflate::inflate_batch;
use super::unfilter::{Pipeline, check_ratio, decode_chunk, decode_tiles, pipeline, stride};
use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::file::{Hdf5File, absolute};
use crate::hdf5::io::{Reader, to_usize};
use crate::hdf5::message::Shape;
use crate::hdf5::object::Dataset;
use crate::hdf5::scratch::{Chunks, Pending, RAW_BATCH, Tile};

/// One chunk of a dataset, as its B-tree lists it.
pub(in crate::hdf5) struct ChunkEntry {
  /// The chunk's stored size in bytes.
  pub(super) bytes: u64,
  /// Which filters were skipped for it (bit `i` for filter `i`).
  mask: u32,
  /// Its first element's coordinates, slowest dimension first.
  offsets: Shape,
  /// Its address (relative).
  address: u64,
}

/// How a dataset is cut into chunks.
struct Grid<'a> {
  /// The dataset's shape, slowest dimension first; no dimension is 0.
  shape: &'a [u64],
  /// Every chunk's shape; no dimension is 0.
  chunk: &'a [u64],
  /// Bytes per element.
  esize: u64,
  /// Bytes a whole chunk holds once its filters are undone.
  chunk_bytes: u64,
  /// Whether a chunk spans every dimension but the first.
  ///
  /// It is then a run of whole rows, one contiguous range of the dataset's bytes.
  rows: bool,
  /// Bytes in one row: one step along the first dimension.
  row_bytes: u64,
}

impl<R: Read + Seek> Hdf5File<R> {
  /// Appends to `out`, in the tree's order, the chunks under the chunk B-tree node at `root`.
  ///
  /// The dataset has `rank` dimensions, which sets the length of each key.
  pub(super) fn chunk_leaves(&mut self, root: u64, rank: usize, out: &mut Vec<ChunkEntry>) -> Result<()> {
    // A chunk key: its stored size, its filter mask, then one 8-byte offset per dimension and the element-size entry.
    let key_len = 8 + 8 * (rank as u64 + 1);

    self.btree_leaves(root, 1, key_len, |mut key, address| {
      out.push(ChunkEntry {
        bytes: u64::from(key.u32()?),
        mask: key.u32()?,
        offsets: Shape::try_from_fn(rank, || key.uint(8))?,
        address,
      });

      Ok(())
    })
  }

  /// Assembles a chunked dataset from its chunks `leaves` into `out`.
  ///
  /// The chunks must tile the dataset: this is checked before any of them is read. They are then read in the order
  /// the B-tree lists them. A chunk that is a run of whole rows of the dataset and needs only inflating is inflated
  /// straight into its rows, several chunks at once on the current rayon pool. A deflated chunk narrower than a row
  /// (shuffled or not) is inflated whole, several at once, then copied into place. Any other chunk is decoded alone.
  pub(super) fn read_chunked(
    &mut self,
    dataset: &Dataset,
    leaves: &[ChunkEntry],
    chunk: &Shape,
    esize: u64,
    out: &mut [u8],
  ) -> Result<()> {
    let at = dataset.at;
    let shape = &dataset.space.shape;

    if chunk.len() != shape.len() || chunk.contains(&0) || shape.is_empty() {
      return Err(Hdf5Error::malformed(
        at,
        format!("chunk shape {chunk:?} for a dataset of shape {shape:?}"),
      ));
    }

    // A dataset with no elements has nothing to place.
    if out.is_empty() {
      return Ok(());
    }

    let chunk_bytes = chunk.iter().try_fold(esize, |n, &d| n.checked_mul(d));

    let chunk_bytes = chunk_bytes
      .filter(|&b| b <= MAX_DATASET_BYTES)
      .ok_or_else(|| Hdf5Error::malformed(at, "chunk shape overflows"))?;

    let grid = Grid {
      shape,
      chunk,
      esize,
      chunk_bytes,
      rows: chunk[1..] == shape[1..],
      row_bytes: shape[1..].iter().try_fold(esize, |n, &d| n.checked_mul(d)).unwrap_or(0),
    };

    let Self {
      reader, scratch, base, ..
    } = self;

    let chunks = &mut scratch.chunks;

    check_grid(leaves, &grid, *base, &mut chunks.claimed, at)?;

    let placed = place_chunks(reader, *base, chunks, dataset, leaves, &grid, out);

    chunks.release();

    placed
  }
}

/// Reads and decodes every chunk of `leaves`, which tile the dataset, into `out`.
fn place_chunks<R: Read + Seek>(
  reader: &mut Reader<R>,
  base: u64,
  chunks: &mut Chunks,
  dataset: &Dataset,
  leaves: &[ChunkEntry],
  grid: &Grid<'_>,
  out: &mut [u8],
) -> Result<()> {
  let at = dataset.at;
  let chunk_bytes = to_usize(grid.chunk_bytes);

  for (index, leaf) in leaves.iter().enumerate() {
    let from = absolute(base, leaf.address, at)?;

    // The stored chunk lies inside the file, so a forged size is refused before a buffer of that size is made.
    reader.check(from, leaf.bytes)?;

    let pipeline = pipeline(&dataset.filters, leaf.mask);

    if grid.rows && matches!(pipeline, Pipeline::Plain | Pipeline::Deflate) {
      // The chunk's rows inside the dataset: all of them, or the first few of a chunk that runs past the last row.
      let dst = to_usize(leaf.offsets[0].saturating_mul(grid.row_bytes));
      let rows = chunk_bytes.min(out.len().saturating_sub(dst));

      if pipeline == Pipeline::Plain {
        if leaf.bytes != grid.chunk_bytes {
          return Err(Hdf5Error::malformed(
            from,
            format!("chunk holds {} bytes, expected {chunk_bytes}", leaf.bytes),
          ));
        }

        let into = out
          .get_mut(dst..dst + rows)
          .ok_or_else(|| Hdf5Error::malformed(from, "a chunk past the dataset's end"))?;

        reader.read_into(from, into)?;

        continue;
      }

      let len = to_usize(leaf.bytes);

      if !chunks.pending.is_empty() && chunks.raw.len().saturating_add(len) > RAW_BATCH {
        inflate_batch(chunks, chunk_bytes, out)?;
      }

      let start = chunks.raw.len();
      chunks.raw.resize(start + len, 0);
      reader.read_into(from, &mut chunks.raw[start..])?;

      chunks.pending.push(Pending {
        dst,
        rows,
        raw: start,
        len,
        at: from,
      });

      continue;
    }

    if matches!(pipeline, Pipeline::Deflate | Pipeline::DeflateShuffle(_)) {
      let len = to_usize(leaf.bytes);

      // Refused before anything of that size is made, as a chunk decoded alone would be.
      check_ratio(len, grid.chunk_bytes, from)?;

      // A batch holds at most one batch of stored bytes, and as many decoded (twice over, to unshuffle from).
      let decoded = (chunks.tiles.len() + 1).saturating_mul(chunk_bytes).saturating_mul(2);

      if !chunks.tiles.is_empty() && (chunks.raw.len().saturating_add(len) > RAW_BATCH || decoded > RAW_BATCH) {
        flush_tiles(chunks, leaves, grid, out)?;
      }

      let start = chunks.raw.len();
      chunks.raw.resize(start + len, 0);
      reader.read_into(from, &mut chunks.raw[start..])?;

      chunks.tiles.push(Tile {
        leaf: index,
        raw: start,
        len,
        at: from,
        shuffle: match pipeline {
          Pipeline::DeflateShuffle(size) => Some(size),
          _ => None,
        },
      });

      continue;
    }

    chunks.chunk_raw.clear();
    chunks.chunk_raw.resize(to_usize(leaf.bytes), 0);
    reader.read_into(from, &mut chunks.chunk_raw)?;

    let data = decode_chunk(chunks, pipeline, &dataset.filters, leaf.mask, grid.chunk_bytes, from)?;
    place_chunk(out, data, grid.shape, grid.chunk, &leaf.offsets, grid.esize);
  }

  if !chunks.pending.is_empty() {
    inflate_batch(chunks, chunk_bytes, out)?;
  }

  if !chunks.tiles.is_empty() {
    flush_tiles(chunks, leaves, grid, out)?;
  }

  Ok(())
}

/// Decodes the chunks queued in `chunks.tiles` together, copies each into its place in `out`, and empties the queue.
fn flush_tiles(chunks: &mut Chunks, leaves: &[ChunkEntry], grid: &Grid<'_>, out: &mut [u8]) -> Result<()> {
  let chunk_bytes = to_usize(grid.chunk_bytes);
  let stride = stride(chunks, chunk_bytes);

  let decoded = decode_tiles(chunks, chunk_bytes);

  // One after another: each copy is a few memcpy runs, far cheaper than the inflating, and the chunks share `out`.
  if decoded.is_ok() {
    for (tile, data) in chunks.tiles.iter().zip(chunks.decoded.chunks(stride.max(1))) {
      place_chunk(
        out,
        &data[..chunk_bytes],
        grid.shape,
        grid.chunk,
        &leaves[tile.leaf].offsets,
        grid.esize,
      );
    }
  }

  chunks.raw.clear();
  chunks.tiles.clear();

  decoded
}

/// Checks the chunks `leaves` tile the dataset of `grid`.
///
/// Each chunk must lie on the chunk grid and inside the dataset. No two may share a cell of the grid, and every cell
/// needs one. `claimed` is scratch: one bit per cell.
///
/// # Errors
///
/// [`Hdf5Error::Unsupported`] if a cell has no chunk (its elements were never written, so they read as the fill
/// value), [`Hdf5Error::Malformed`] if a chunk lies off the grid or outside the dataset, or two share a cell.
fn check_grid(leaves: &[ChunkEntry], grid: &Grid<'_>, base: u64, claimed: &mut Vec<u64>, at: u64) -> Result<()> {
  let cells_along = |d: usize| grid.shape[d].div_ceil(grid.chunk[d]);
  let cells = (0..grid.shape.len()).try_fold(1_u64, |n, d| n.checked_mul(cells_along(d)));

  // Fewer chunks than cells leave a cell empty. More cannot all pass the loop below, so the bitmap never needs more
  // bits than there are chunks.
  if cells.is_none_or(|cells| (leaves.len() as u64) < cells) {
    return Err(Hdf5Error::unsupported(
      at,
      "chunks that leave part of the dataset unwritten (a fill value)",
    ));
  }

  claimed.clear();
  claimed.resize(leaves.len().div_ceil(64), 0);

  for leaf in leaves {
    check_offsets(&leaf.offsets, grid.shape, grid.chunk, absolute(base, leaf.address, at)?)?;

    // The cell's number: its position along each dimension, the first dimension counting most.
    let cell = (0..grid.shape.len()).fold(0_u64, |cell, d| cell * cells_along(d) + leaf.offsets[d] / grid.chunk[d]);

    let (word, bit) = (to_usize(cell / 64), 1_u64 << (cell % 64));

    // A chunk written twice would hide a missing one.
    match claimed.get_mut(word) {
      Some(word) if *word & bit == 0 => *word |= bit,
      _ => return Err(Hdf5Error::malformed(at, format!("two chunks at {:?}", leaf.offsets))),
    }
  }

  Ok(())
}

/// Checks a chunk at `offsets` lies inside a dataset of `shape`, on its grid of `chunk`-shaped chunks.
///
/// HDF5 puts every chunk on that grid, so two distinct chunks never overlap.
fn check_offsets(offsets: &[u64], shape: &[u64], chunk: &[u64], at: u64) -> Result<()> {
  if offsets.len() != shape.len() || offsets.iter().zip(shape).any(|(&o, &s)| o >= s) {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk at {offsets:?} outside a dataset of shape {shape:?}"),
    ));
  }

  if offsets.iter().zip(chunk).any(|(&o, &c)| !o.is_multiple_of(c)) {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk at {offsets:?} off the grid of {chunk:?} chunks"),
    ));
  }

  Ok(())
}

/// Copies one decoded chunk into its place in the dataset, clipping at the dataset's edges.
///
/// The chunk is `chunk`-shaped and sits at `offsets`; `out` is the whole `shape`-shaped dataset. The caller has
/// checked the chunk lies inside the dataset ([`check_offsets`]) and that `data` holds a whole chunk.
fn place_chunk(out: &mut [u8], data: &[u8], shape: &[u64], chunk: &[u64], offsets: &[u64], esize: u64) {
  let rank = shape.len();
  let extent = |d: usize| chunk[d].min(shape[d] - offsets[d]);
  let run = extent(rank - 1);
  let mut index = Shape::from_slice(&offsets[..rank - 1]);

  index.fill(0);

  loop {
    // Linear positions of this run's first element in the chunk and in the dataset.
    let (mut src, mut dst) = (0, 0);

    for d in 0..rank - 1 {
      src = src * chunk[d] + index[d];
      dst = dst * shape[d] + offsets[d] + index[d];
    }

    src *= chunk[rank - 1];
    dst = dst * shape[rank - 1] + offsets[rank - 1];

    let (s, t, n) = (to_usize(src * esize), to_usize(dst * esize), to_usize(run * esize));
    out[t..t + n].copy_from_slice(&data[s..s + n]);

    // Advance the index over every dimension but the last, fastest last.
    let mut d = rank - 1;

    loop {
      if d == 0 {
        return;
      }

      d -= 1;
      index[d] += 1;

      if index[d] < extent(d) {
        break;
      }

      index[d] = 0;
    }
  }
}

#[cfg(test)]
mod tests;
