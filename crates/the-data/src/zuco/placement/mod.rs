//! Where a segment's samples already are: a bit-exact run of some sentence buffer, its tail, or nowhere.
//!
//! The L2 writer stores a fixation's EEG segment again only when no nearby sentence buffer already holds it;
//! [`place`] is the search that decides.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco::{Placement, place};
//!
//! // Two channels per row; the buffer holds rows (0, 0.5), (1, 1.5), (2, 2.5).
//! let buffer = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
//! assert_eq!(place(&[1.0, 1.5], &[Some(&buffer)], 2), Placement::Slice { buffer: 0, start: 1 });
//! assert_eq!(
//!   place(&[2.0, 2.5, 9.0, 9.5], &[Some(&buffer)], 2),
//!   Placement::PrefixSlice { buffer: 0, start: 2, rows_in: 1 }
//! );
//! assert_eq!(place(&[7.0, 7.5], &[Some(&buffer)], 2), Placement::Own);
//! ```

#[cfg(test)]
mod tests;

/// A sample type [`place`] compares by its bits: `f32` as `u32`, `f64` as `u64`.
pub trait Bits: bytemuck::Pod {
  /// The unsigned integer of the same width.
  type Word: bytemuck::Pod + Eq;
}

impl Bits for f32 {
  type Word = u32;
}

impl Bits for f64 {
  type Word = u64;
}

/// Where a segment's rows were found, relative to the candidate buffers it was searched in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
  /// Rows `start..start + n` of candidate `buffer` equal the whole segment.
  Slice {
    /// Index into the candidate list.
    buffer: usize,
    /// First matching row.
    start: usize,
  },
  /// Rows `start..` of candidate `buffer` (all `rows_in` of them, to its end) equal the segment's first rows.
  ///
  /// The segment starts inside the buffer and runs past its end:
  ///
  /// ```text
  /// buffer   row 0   row 1   row 2
  /// segment                  row 2   new     new
  ///                          rows_in = 1, then two rows of its own
  /// ```
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::{Placement, place};
  ///
  /// // One channel per row. The buffer ends with 2.0; the segment goes on with rows no buffer holds.
  /// let (buffer, segment) = ([0.0_f32, 1.0, 2.0], [2.0_f32, 8.0, 9.0]);
  /// let placement = place(&segment, &[Some(&buffer)], 1);
  /// assert_eq!(placement, Placement::PrefixSlice { buffer: 0, start: 2, rows_in: 1 });
  /// ```
  PrefixSlice {
    /// Index into the candidate list.
    buffer: usize,
    /// First matching row.
    start: usize,
    /// Rows found in the buffer; the segment's remaining rows are its own.
    rows_in: usize,
  },
  /// No candidate holds the segment's first row followed by matching rows.
  Own,
}

/// Searches `candidates` in order for `segment` and returns the first verified match.
///
/// A match is the earliest row of the first buffer whose rows from there equal the segment's, bit for bit, for as
/// long as both last. The segment and the buffers are time-major, with `channels` values per row.
///
/// `candidates` are in order of preference. `None` stands for a buffer that does not exist, and keeps the others'
/// indices stable. A candidate's trailing partial row, if any, is ignored.
///
/// The scan compares one value per row (the first channel) and verifies a hit over every value. So it costs one pass
/// over each candidate, plus one comparison per true match. Comparing bits rather than floats makes NaNs match
/// themselves and keeps `-0.0` apart from `0.0`.
///
/// A segment that cannot be placed at all is [`Placement::Own`] too: an empty one, zero channels, or a length that
/// is not a whole number of rows.
///
/// # Examples
///
/// The next sentence's buffer is searched after the segment's own:
///
/// ```
/// use the_data::zuco::{Placement, place};
///
/// // One channel per row. The own buffer does not hold the segment; the next one does, from its second row.
/// let (own, next) = ([1.0_f32, 2.0], [7.0_f32, 8.0, 9.0]);
/// let placement = place(&[8.0, 9.0], &[Some(&own), Some(&next), None], 1);
/// assert_eq!(placement, Placement::Slice { buffer: 1, start: 1 });
/// ```
#[must_use]
pub fn place<T: Bits>(segment: &[T], candidates: &[Option<&[T]>], channels: usize) -> Placement {
  if channels == 0 || segment.is_empty() || !segment.len().is_multiple_of(channels) {
    return Placement::Own;
  }

  let segment: &[T::Word] = bytemuck::cast_slice(segment);
  let rows = segment.len() / channels;
  let first = segment[0];

  for (index, candidate) in candidates.iter().enumerate() {
    let Some(buffer) = candidate else { continue };

    let buffer: &[T::Word] = bytemuck::cast_slice(buffer);
    let buffer_rows = buffer.len() / channels;

    for start in 0..buffer_rows {
      if buffer[start * channels] != first {
        continue;
      }

      let overlap = rows.min(buffer_rows - start);
      let span = overlap * channels;

      if buffer[start * channels..start * channels + span] != segment[..span] {
        continue;
      }

      return if overlap == rows {
        Placement::Slice { buffer: index, start }
      } else {
        Placement::PrefixSlice {
          buffer: index,
          start,
          rows_in: overlap,
        }
      };
    }
  }

  Placement::Own
}
