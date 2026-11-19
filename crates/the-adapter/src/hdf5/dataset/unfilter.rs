//! Undoing one chunk's filter pipeline: deflate, the byte shuffle, or both.

use std::io::Read;

use rayon::prelude::*;

use super::DEFLATE_MAX_RATIO;
use super::inflate::{inflate, on_threads, per_task};
use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::to_usize;
use crate::hdf5::message::Filter;
use crate::hdf5::scratch::{Chunks, Tile};

/// What undoing one chunk's filters takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pipeline {
  /// Nothing: the stored bytes are the data.
  Plain,
  /// Inflating.
  Deflate,
  /// Unshuffling elements of this many bytes.
  Shuffle(usize),
  /// Inflating, then unshuffling elements of this many bytes.
  DeflateShuffle(usize),
  /// Any other combination, undone filter by filter.
  Other,
}

/// What undoing `filters` takes for a chunk whose filter mask is `mask` (bit `i` skips filter `i`).
pub(super) fn pipeline(filters: &[Filter], mask: u32) -> Pipeline {
  let mut active = filters
    .iter()
    .enumerate()
    .rev()
    .filter(|&(index, _)| !masked(mask, index))
    .map(|(_, &filter)| filter)
    // A shuffle of one-byte elements changes nothing.
    .filter(|filter| !matches!(filter, Filter::Shuffle(size) if *size <= 1));

  match (active.next(), active.next(), active.next()) {
    (None, ..) => Pipeline::Plain,
    (Some(Filter::Deflate), None, _) => Pipeline::Deflate,
    (Some(Filter::Shuffle(size)), None, _) => Pipeline::Shuffle(size),
    (Some(Filter::Deflate), Some(Filter::Shuffle(size)), None) => Pipeline::DeflateShuffle(size),
    _ => Pipeline::Other,
  }
}

/// Whether `mask` skips filter `index` (a mask has 32 bits; a later filter is never skipped).
fn masked(mask: u32, index: usize) -> bool {
  u32::try_from(index)
    .ok()
    .and_then(|i| 1_u32.checked_shl(i))
    .is_some_and(|bit| mask & bit != 0)
}

/// Decodes the stored chunk in `chunks.chunk_raw` (read at `at`) through `pipeline`.
///
/// For [`Pipeline::Other`] it undoes `filters` under `mask` instead. The result must be `want` bytes; it is borrowed
/// from `chunks`.
pub(super) fn decode_chunk<'a>(
  chunks: &'a mut Chunks,
  pipeline: Pipeline,
  filters: &[Filter],
  mask: u32,
  want: u64,
  at: u64,
) -> Result<&'a [u8]> {
  let Chunks {
    chunk_raw,
    chunk,
    shuffled,
    ..
  } = chunks;

  let wrong_size = |len: usize| Hdf5Error::malformed(at, format!("chunk holds {len} bytes, expected {want}"));
  let want_len = to_usize(want);
  let deflated = matches!(pipeline, Pipeline::Deflate | Pipeline::DeflateShuffle(_));

  if deflated {
    check_ratio(chunk_raw.len(), want, at)?;
  }

  match pipeline {
    Pipeline::Plain | Pipeline::Shuffle(_) if chunk_raw.len() != want_len => Err(wrong_size(chunk_raw.len())),
    Pipeline::Plain => Ok(&chunk_raw[..]),
    Pipeline::Shuffle(size) => {
      unshuffle(chunk_raw, size, chunk);
      Ok(&chunk[..])
    }
    Pipeline::Deflate => {
      chunk.clear();
      chunk.resize(want_len, 0);
      inflate(chunk_raw, chunk, 0, at)?;

      Ok(&chunk[..])
    }
    Pipeline::DeflateShuffle(size) => {
      shuffled.clear();
      shuffled.resize(want_len, 0);
      inflate(chunk_raw, shuffled, 0, at)?;
      unshuffle(shuffled, size, chunk);

      Ok(&chunk[..])
    }
    Pipeline::Other => {
      *chunk = unfilter(std::mem::take(chunk_raw), filters, mask, want, at)?;
      Ok(&chunk[..])
    }
  }
}

/// Refuses a chunk shape forged larger than `stored` bytes can inflate to, before its buffer is made.
///
/// # Errors
///
/// [`Hdf5Error::Malformed`] if `want` exceeds what the deflate format can expand `stored` bytes to.
pub(super) fn check_ratio(stored: usize, want: u64, at: u64) -> Result<()> {
  if want > (stored as u64).saturating_mul(DEFLATE_MAX_RATIO) {
    return Err(Hdf5Error::malformed(
      at,
      format!("{stored} stored bytes cannot inflate to a chunk of {want}"),
    ));
  }

  Ok(())
}

/// The bytes one queued chunk takes in [`Chunks::decoded`]: its own, and room to unshuffle from when any chunk shuffles.
pub(super) fn stride(chunks: &Chunks, chunk_bytes: usize) -> usize {
  if chunks.tiles.iter().any(|tile| tile.shuffle.is_some()) {
    chunk_bytes.saturating_mul(2)
  } else {
    chunk_bytes
  }
}

/// Decodes every queued tile of `chunks` into its stride of [`Chunks::decoded`], then empties the stored bytes.
///
/// Tile `i` is decoded, whole, into the first `chunk_bytes` bytes of stride `i`; a shuffled one is inflated into the
/// second half of its stride first. A batch that decodes to at least as many bytes as [`per_task`] shares out is
/// decoded on the current rayon pool; the bytes are the same either way.
///
/// # Errors
///
/// The error of the failing chunk nearest the dataset's start in the tile list, whichever thread met it.
pub(super) fn decode_tiles(chunks: &mut Chunks, chunk_bytes: usize) -> Result<()> {
  let stride = stride(chunks, chunk_bytes);
  let Chunks {
    raw, tiles, decoded, ..
  } = chunks;

  decoded.clear();
  decoded.resize(tiles.len().saturating_mul(stride), 0);

  let raw: &[u8] = raw;
  let per = per_task(tiles.len(), chunk_bytes);

  let failed = if per < tiles.len() {
    // Each tile owns its stride, so the tasks never touch the same bytes; the leftmost failure is the one reported.
    on_threads(|| {
      decoded
        .par_chunks_mut(stride.max(1))
        .zip(tiles.par_iter())
        .with_min_len(per.max(1))
        .find_map_first(|(slot, tile)| decode_tile(tile, raw, slot, chunk_bytes).err())
    })
  } else {
    decoded
      .chunks_mut(stride.max(1))
      .zip(tiles.iter())
      .find_map(|(slot, tile)| decode_tile(tile, raw, slot, chunk_bytes).err())
  };

  failed.map_or(Ok(()), Err)
}

/// Inflates (and unshuffles) one queued chunk into the first `chunk_bytes` bytes of `slot`.
fn decode_tile(tile: &Tile, raw: &[u8], slot: &mut [u8], chunk_bytes: usize) -> Result<()> {
  let stored = &raw[tile.raw..tile.raw + tile.len];
  let (out, stage) = slot.split_at_mut(chunk_bytes);

  match tile.shuffle {
    None => inflate(stored, out, 0, tile.at),
    Some(size) => {
      inflate(stored, stage, 0, tile.at)?;
      unshuffle_into(stage, size, out);

      Ok(())
    }
  }
}

/// Undoes HDF5's byte shuffle of `size`-byte elements.
///
/// `data` holds every element's first byte, then every second byte, ...; any bytes past the last whole element are
/// copied as they are. The result replaces `out`.
fn unshuffle(data: &[u8], size: usize, out: &mut Vec<u8>) {
  out.clear();
  out.resize(data.len(), 0);

  unshuffle_into(data, size, out);
}

/// [`unshuffle`] into `out`, which is as long as `data`.
fn unshuffle_into(data: &[u8], size: usize, out: &mut [u8]) {
  let n = data.len() / size;

  if n > 0 {
    for (byte, lane) in data[..n * size].chunks_exact(n).enumerate() {
      for (element, &b) in lane.iter().enumerate() {
        out[element * size + byte] = b;
      }
    }
  }

  out[n * size..].copy_from_slice(&data[n * size..]);
}

/// Undoes `filters` (in reverse write order, skipping those `mask` marks) on one chunk read at `at`.
///
/// The result must be `want` bytes. The general path, for pipelines other than MATLAB's (deflate, optionally after a
/// shuffle).
fn unfilter(mut data: Vec<u8>, filters: &[Filter], mask: u32, want: u64, at: u64) -> Result<Vec<u8>> {
  for (index, filter) in filters.iter().enumerate().rev() {
    if masked(mask, index) {
      continue;
    }

    data = match *filter {
      Filter::Deflate => {
        // At most what the stored bytes can inflate to, so a forged chunk shape allocates no more.
        let mut out = Vec::with_capacity(to_usize(
          want.min((data.len() as u64).saturating_mul(DEFLATE_MAX_RATIO)),
        ));

        flate2::bufread::ZlibDecoder::new(&data[..])
          .take(want + 1)
          .read_to_end(&mut out)
          .map_err(|e| Hdf5Error::malformed(at, format!("chunk does not inflate: {e}")))?;

        out
      }
      Filter::Shuffle(size) if size > 1 => {
        let mut out = Vec::new();
        unshuffle(&data, size, &mut out);

        out
      }
      Filter::Shuffle(_) => data,
    };
  }

  if data.len() as u64 != want {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk holds {} bytes, expected {want}", data.len()),
    ));
  }

  Ok(data)
}

#[cfg(test)]
mod tests;
