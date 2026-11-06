//! Where a segment's samples already are: a bit-exact run of some sentence buffer, its tail, or nowhere.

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
/// match themselves and keeps `-0.0` apart from `0.0`.
#[must_use]
pub fn place(segment: &[f32], candidates: &[Option<&[f32]>], channels: usize) -> Placement {
  if channels == 0 || segment.is_empty() || !segment.len().is_multiple_of(channels) {
    return Placement::Own;
  }

  let segment: &[u32] = bytemuck::cast_slice(segment);
  let rows = segment.len() / channels;
  let first = segment[0];
  for (index, candidate) in candidates.iter().enumerate() {
    let Some(buffer) = candidate else { continue };
    let buffer: &[u32] = bytemuck::cast_slice(buffer);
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
  fn nan_matches_itself_bit_for_bit_and_signed_zeros_differ() {
    let buffer = vec![f32::NAN, 1.0, 0.0, 2.0];
    assert_eq!(
      place(&[f32::NAN, 1.0], &[Some(&buffer)], 2),
      Placement::Slice { buffer: 0, start: 0 }
    );
    assert_eq!(place(&[-0.0, 2.0], &[Some(&buffer)], 2), Placement::Own);
  }
}
