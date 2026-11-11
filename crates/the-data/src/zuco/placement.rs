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

/// Searches `candidates` in order for `segment` (both time-major, `channels` values per row) and returns the first
/// verified match: the earliest row of the first buffer whose rows from there equal the segment's, bit for bit, for
/// as long as both last.
///
/// The scan compares one value per row (the first channel) and verifies a hit over every value, so it costs one
/// pass over each candidate plus one comparison per true match. Comparing bits rather than floats makes NaNs
/// match themselves and keeps `-0.0` apart from `0.0`. A candidate's trailing partial row, if any, is ignored.
///
/// # Arguments
///
/// * `segment` - the segment's samples, time-major: `rows * channels` values.
/// * `candidates` - the buffers to search, in order of preference; `None` stands for a buffer that does not exist
///   and keeps the others' indices stable.
/// * `channels` - values per row, in both the segment and the buffers.
///
/// # Returns
///
/// [`Placement::Own`] also for a segment that cannot be placed at all: empty, zero channels, or a length that is not
/// a whole number of rows.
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

#[cfg(test)]
mod tests {
  use super::*;

  // Rows of two channels whose values are distinct, so a match can only be the intended one.
  fn rows(range: std::ops::Range<u16>) -> Vec<f32> {
    range.flat_map(|r| [f32::from(r), f32::from(r) + 0.5]).collect()
  }

  #[test]
  fn a_run_inside_a_buffer_is_a_slice_at_its_first_row() {
    let buffer = rows(0..10);
    let segment = rows(3..7);

    assert_eq!(
      place(&segment, &[Some(&buffer)], 2),
      Placement::Slice { buffer: 0, start: 3 }
    );
  }

  #[test]
  fn a_run_past_the_buffer_end_is_a_prefix_slice() {
    let buffer = rows(0..10);
    let segment = rows(8..13);

    assert_eq!(
      place(&segment, &[Some(&buffer)], 2),
      Placement::PrefixSlice {
        buffer: 0,
        start: 8,
        rows_in: 2
      }
    );
  }

  #[test]
  fn candidates_are_searched_in_order_and_the_first_match_wins() {
    let own = rows(0..5);
    let next = rows(20..30);
    let previous = rows(20..30);
    let segment = rows(22..25);

    assert_eq!(
      place(&segment, &[Some(&own), Some(&next), Some(&previous)], 2),
      Placement::Slice { buffer: 1, start: 2 }
    );

    assert_eq!(
      place(&segment, &[Some(&own), None, Some(&previous)], 2),
      Placement::Slice { buffer: 2, start: 2 }
    );
  }

  #[test]
  fn a_first_channel_hit_that_differs_later_is_not_a_match() {
    let buffer = rows(0..10);
    let mut segment = rows(3..6);
    segment[3] = 99.0;

    assert_eq!(place(&segment, &[Some(&buffer)], 2), Placement::Own);
  }

  #[test]
  fn the_earliest_of_two_identical_runs_is_chosen() {
    let mut buffer = rows(0..4);
    buffer.extend(rows(0..4));

    assert_eq!(
      place(&rows(1..3), &[Some(&buffer)], 2),
      Placement::Slice { buffer: 0, start: 1 }
    );
  }

  #[test]
  fn an_empty_or_ragged_segment_or_zero_channels_is_own_even_when_a_buffer_starts_with_it() {
    let buffer = rows(0..4);
    assert_eq!(place(&[], &[Some(&buffer)], 2), Placement::Own);
    assert_eq!(place(&buffer[..3], &[Some(&buffer)], 2), Placement::Own, "1.5 rows");
    assert_eq!(place(&buffer[..2], &[Some(&buffer)], 0), Placement::Own);

    assert_eq!(
      place(&buffer[..2], &[None, None], 2),
      Placement::Own,
      "no buffer exists"
    );
  }

  #[test]
  fn a_segment_longer_than_the_whole_buffer_is_a_prefix_slice_of_all_its_rows() {
    let buffer = rows(0..3);

    assert_eq!(
      place(&rows(0..5), &[Some(&buffer)], 2),
      Placement::PrefixSlice {
        buffer: 0,
        start: 0,
        rows_in: 3
      }
    );
  }

  #[test]
  fn doubles_are_placed_by_their_bits_as_singles_are() {
    let buffer: Vec<f64> = rows(0..6).into_iter().map(f64::from).collect();
    let segment: Vec<f64> = rows(2..4).into_iter().map(f64::from).collect();

    assert_eq!(
      place(&segment, &[Some(&buffer)], 2),
      Placement::Slice { buffer: 0, start: 2 }
    );

    assert_eq!(
      place(&[f64::NAN, -0.0], &[Some(&[f64::NAN, 0.0][..])], 2),
      Placement::Own
    );
  }

  #[test]
  fn nan_matches_itself_bit_for_bit_and_signed_zeros_differ() {
    let buffer = vec![f32::NAN, 1.0, 0.0, 2.0];

    assert_eq!(
      place(&[f32::NAN, 1.0], &[Some(&buffer)], 2),
      Placement::Slice { buffer: 0, start: 0 }
    );

    assert_eq!(place(&[-0.0, 2.0], &[Some(&buffer)], 2), Placement::Own);
  }
}
