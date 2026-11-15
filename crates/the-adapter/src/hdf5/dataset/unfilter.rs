//! Undoing one chunk's filter pipeline: deflate, the byte shuffle, or both.

use std::io::Read;

use super::DEFLATE_MAX_RATIO;
use super::inflate::inflate;
use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::to_usize;
use crate::hdf5::message::Filter;
use crate::hdf5::scratch::Chunks;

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

  // A chunk shape forged larger than its stored bytes can inflate to is refused before its buffer is made.
  if deflated && want > (chunk_raw.len() as u64).saturating_mul(DEFLATE_MAX_RATIO) {
    return Err(Hdf5Error::malformed(
      at,
      format!("{} stored bytes cannot inflate to a chunk of {want}", chunk_raw.len()),
    ));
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

/// Undoes HDF5's byte shuffle of `size`-byte elements.
///
/// `data` holds every element's first byte, then every second byte, ...; any bytes past the last whole element are
/// copied as they are. The result replaces `out`.
fn unshuffle(data: &[u8], size: usize, out: &mut Vec<u8>) {
  out.clear();
  out.resize(data.len(), 0);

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
mod tests {
  use super::*;

  #[test]
  fn a_pipeline_is_named_by_the_filters_its_chunk_does_not_skip() {
    let matlab = [Filter::Shuffle(8), Filter::Deflate];
    assert_eq!(pipeline(&matlab, 0), Pipeline::DeflateShuffle(8));
    assert_eq!(pipeline(&matlab, 0b01), Pipeline::Deflate);
    assert_eq!(pipeline(&matlab, 0b10), Pipeline::Shuffle(8));
    assert_eq!(pipeline(&matlab, 0b11), Pipeline::Plain);
    assert_eq!(pipeline(&[Filter::Shuffle(1), Filter::Deflate], 0), Pipeline::Deflate);
    assert_eq!(pipeline(&[Filter::Deflate, Filter::Deflate], 0), Pipeline::Other);
    assert_eq!(pipeline(&[Filter::Deflate, Filter::Shuffle(4)], 0), Pipeline::Other);
    assert!(!masked(u32::MAX, 40), "a mask has no bit for a 41st filter");
  }

  #[test]
  fn a_shuffled_chunk_shorter_than_one_element_is_kept_as_it_is() {
    let mut out = Vec::new();
    unshuffle(&[1, 2, 3], 8, &mut out);

    assert_eq!(out, [1, 2, 3]);

    unshuffle(&[1, 3, 2, 4, 9], 2, &mut out);
    assert_eq!(out, [1, 2, 3, 4, 9]);
  }

  #[test]
  fn shuffled_deflated_data_unfilters_to_its_elements() {
    use std::io::Write as _;

    let values: Vec<u8> = [1_u32, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut shuffled = vec![0; values.len()];

    for (element, bytes) in values.as_chunks::<4>().0.iter().enumerate() {
      for (byte, &b) in bytes.iter().enumerate() {
        shuffled[byte * 3 + element] = b;
      }
    }

    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(&shuffled).unwrap_or_default();

    let packed = encoder.finish().unwrap_or_default();

    let filters = [Filter::Shuffle(4), Filter::Deflate];
    assert_eq!(unfilter(packed.clone(), &filters, 0, 12, 0).ok(), Some(values));

    assert!(
      unfilter(packed, &filters, 0, 16, 0).is_err(),
      "a chunk of the wrong size"
    );
  }

  #[test]
  fn a_chunk_shape_its_stored_bytes_cannot_inflate_to_is_refused_before_its_buffer_is_made() {
    let mut chunks = Chunks::default();
    chunks
      .chunk_raw
      .extend_from_slice(&[0x78, 0x9c, 0, 0, 0, 0, 0, 0, 0, 0]);

    // Ten stored bytes inflate to 10,320 at the very most; a forged chunk shape claims a gigabyte.
    for pipeline in [Pipeline::Deflate, Pipeline::DeflateShuffle(8)] {
      let forged = decode_chunk(&mut chunks, pipeline, &[], 0, 1 << 30, 7).map(<[u8]>::len);

      assert!(
        matches!(&forged, Err(Hdf5Error::Malformed { offset: 7, what }) if what.contains("cannot inflate")),
        "{forged:?}"
      );

      assert_eq!((chunks.chunk.capacity(), chunks.shuffled.capacity()), (0, 0));
    }

    // At the bound the chunk is inflated, and refused for what it is: no zlib stream of that size.
    let within = decode_chunk(&mut chunks, Pipeline::Deflate, &[], 0, 10 * DEFLATE_MAX_RATIO, 7).map(<[u8]>::len);

    assert!(
      matches!(&within, Err(Hdf5Error::Malformed { what, .. }) if !what.contains("cannot inflate")),
      "{within:?}"
    );
  }
}
