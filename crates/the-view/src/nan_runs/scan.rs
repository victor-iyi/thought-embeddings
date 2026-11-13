//! Finding the NaN runs of a part file: its data cut into ranges, each read once, in order, through a small
//! buffer, and the ranges' runs joined where one ends on a boundary and the next starts there.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use the_ir::IrError;
use the_store::{Dtype, Npy};

use crate::error::ViewError;
use crate::table::code;

// Measured: 1 MiB reads keep the scan at the device's rate (8 MiB were no faster), and a thread per core holds 1 MiB.
/// Bytes read from a part file at a time, per thread.
pub(super) const BUFFER_BYTES: usize = 1 << 20;

// A block with no NaN (nearly all of them) is skipped by a branch-free test the compiler vectorises; only a block that
// has one is walked element by element.
/// Elements tested at once before walking a block for runs.
pub(super) const BLOCK: usize = 1024;

// A range is one job: sixteen buffer reads, so the work dwarfs its dispatch, and small enough that one large part
// gives every core ranges of its own. Without ranges a recording stored as one part would be scanned on one core.
/// Bytes of a part's data one job scans; a whole number of elements.
pub(super) const RANGE_BYTES: usize = 16 * BUFFER_BYTES;

// An artifact of its own costs a recording one durable publication, which takes about as long as reading tens of
// megabytes of samples. Under this size the publication costs more than the scan it would save, so a small
// recording's runs go straight into its dataset's table and are found again by reading it again. From this size on
// the scan is the larger cost, and it is kept: an interrupted build, or another dataset, finds it.
/// Bytes of a recording's part files in one stream from which its NaN runs are published as an artifact of their
/// own: four ranges.
pub(super) const OWN_SCAN_BYTES: u64 = 4 * RANGE_BYTES as u64;

/// One range of a part's data: what one job reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Range {
  /// The part, in the stream's part order.
  pub(super) part: usize,
  /// The range's first byte in the part file.
  pub(super) start: u64,
  /// Its length in bytes: a whole number of elements.
  pub(super) bytes: usize,
  /// Its first element's index in the part.
  pub(super) first: i64,
}

/// Whether an f32's bits are a NaN: all exponent bits set and a nonzero fraction.
pub(super) fn is_nan(bits: u32) -> bool {
  bits & 0x7fff_ffff > 0x7f80_0000
}

/// Appends the NaN runs of `values` (elements `offset..`) to `runs`, extending a run left open by the previous call.
///
/// # Arguments
///
/// * `values` - little-endian f32 bytes, a whole number of elements.
/// * `offset` - the first element's index in the part.
/// * `open` - the start of a run reaching the previous call's end, carried to the next.
/// * `runs` - (first, length) runs, in order.
pub(super) fn scan(values: &[u8], offset: i64, open: &mut Option<i64>, runs: &mut Vec<[i64; 2]>) {
  let (words, _) = values.as_chunks::<4>();

  for (b, block) in words.chunks(BLOCK).enumerate() {
    let base = offset + code(b * BLOCK);

    let any = block
      .iter()
      .fold(false, |any, word| any | is_nan(u32::from_le_bytes(*word)));

    if !any {
      if let Some(start) = open.take() {
        runs.push([start, base - start]);
      }

      continue;
    }

    for (i, word) in block.iter().enumerate() {
      let position = base + code(i);

      match (is_nan(u32::from_le_bytes(*word)), *open) {
        (true, None) => *open = Some(position),
        (false, Some(start)) => {
          runs.push([start, position - start]);
          *open = None;
        }
        _ => {}
      }
    }
  }
}

/// The ranges that cover the data of part `part`, stored in file `path`, and the part's element count.
///
/// The ranges are in order, each of `range_bytes` bytes but the last.
///
/// # Arguments
///
/// * `range_bytes` - the bytes one range holds; rounded down to whole elements, at least one.
///
/// # Errors
///
/// [`ViewError::Store`] if the file is not an NPY array, [`ViewError::Ir`] if it does not hold f32 or cannot be
/// read.
pub(super) fn ranges(part: usize, path: &Path, range_bytes: usize) -> Result<(Vec<Range>, u64), ViewError> {
  // Mapping only parses the header (no page of data is touched): the data is the file's last `bytes` bytes.
  let npy = Npy::open(path)?;

  // A part is read as f32 whatever else is true of it, so one holding another type must not reach the scan.
  if npy.dtype() != Dtype::F32 {
    return Err(ViewError::Ir(IrError::invalid(
      path,
      format!("a part of {}, not f32", npy.dtype().descr()),
    )));
  }

  // The header said where the data starts and how long it is: the file is not looked at again for its size.
  let (data, bytes) = (npy.data_start(), npy.data().len());
  drop(npy);

  let step = (range_bytes / 4).max(1) * 4;

  let ranges = (0..bytes)
    .step_by(step)
    .map(|offset| Range {
      part,
      start: data + offset as u64,
      bytes: step.min(bytes - offset),
      first: code(offset / 4),
    })
    .collect();

  Ok((ranges, (bytes / 4) as u64))
}

/// The NaN runs of one range of the part file `path`, as (first element in the part, length).
///
/// The range is read in order through `buffer`, which the caller lends and may lend again. A run that reaches the
/// range's end is closed there; [`Joined`] joins it with one starting at the next range.
///
/// # Errors
///
/// [`ViewError::Ir`] if the file cannot be read.
pub(super) fn range_runs(path: &Path, range: &Range, buffer: &mut Vec<u8>) -> Result<Vec<[i64; 2]>, ViewError> {
  let io = |source| ViewError::Ir(IrError::io(path, source));
  let mut file = File::open(path).map_err(io)?;
  file.seek(SeekFrom::Start(range.start)).map_err(io)?;

  // As large as a read, and no larger than the range: a buffer is zeroed once, when it first grows, for as long as
  // its lender keeps it.
  buffer.resize(range.bytes.min(BUFFER_BYTES).max(buffer.len()), 0);

  let (mut runs, mut open, mut read) = (Vec::new(), None, 0_usize);

  while read < range.bytes {
    let take = (range.bytes - read).min(BUFFER_BYTES);
    file.read_exact(&mut buffer[..take]).map_err(io)?;
    scan(&buffer[..take], range.first + code(read / 4), &mut open, &mut runs);
    read += take;
  }

  if let Some(start) = open {
    runs.push([start, range.first + code(range.bytes / 4) - start]);
  }

  Ok(runs)
}

/// Values of one joined run: owner, part, first element, length.
pub(super) const RUN: usize = 4;

/// Joins runs that arrive in (owner, part, first element) order from consecutive ranges: a run ending on a range's
/// last element and one starting on the next range's first are one run of the part.
///
/// The owner is whatever the caller scans ranges for: a recording's position in its dataset, say.
#[derive(Debug, Default)]
pub(super) struct Joined {
  /// The last run seen, as (owner, part, first, length): it may still grow.
  last: Option<[i64; RUN]>,
}

impl Joined {
  /// Takes the next run of `part` of `owner`, appending to `rows` the run it closes, if any, as (owner, part, first,
  /// length).
  pub(super) fn push(&mut self, owner: usize, part: usize, [first, len]: [i64; 2], rows: &mut Vec<i64>) {
    match &mut self.last {
      Some(last) if last[0] == code(owner) && last[1] == code(part) && last[2] + last[3] == first => last[3] += len,
      _ => {
        self.close(rows);
        self.last = Some([code(owner), code(part), first, len]);
      }
    }
  }

  /// Appends the last run to `rows`, if there is one: no later run can join it.
  pub(super) fn close(&mut self, rows: &mut Vec<i64>) {
    if let Some(last) = self.last.take() {
      rows.extend(last);
    }
  }
}
