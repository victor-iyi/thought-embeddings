//! Where a segment's samples already are: a bit-exact run of some sentence buffer, its tail, or nowhere.
//!
//! The L2 writer stores a fixation's EEG segment again only when no nearby sentence buffer already holds it;
//! [`place`] is the search that decides. A writer that searches one buffer for many segments indexes it once
//! ([`RowIndex`]) and searches with [`place_indexed`], which finds the same placements.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco::{Placement, RowIndex, place, place_indexed};
//!
//! // Two channels per row; the buffer holds rows (0, 0.5), (1, 1.5), (2, 2.5).
//! let buffer = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
//! assert_eq!(place(&[1.0, 1.5], &[Some(&buffer)], 2), Placement::Slice { buffer: 0, start: 1 });
//! assert_eq!(
//!   place(&[2.0, 2.5, 9.0, 9.5], &[Some(&buffer)], 2),
//!   Placement::PrefixSlice { buffer: 0, start: 2, rows_in: 1 }
//! );
//! assert_eq!(place(&[7.0, 7.5], &[Some(&buffer)], 2), Placement::Own);
//!
//! // Indexed once, the buffer is searched through its first column and gives the same answers.
//! let index = RowIndex::of(&buffer, 2);
//! assert_eq!(place_indexed(&[1.0, 1.5], &[Some((&buffer[..], &index))], 2), Placement::Slice { buffer: 0, start: 1 });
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

// A buffer is time-major, so its first channel lies one row (hundreds of bytes) apart: a scan down it touches a new
// cache line at every row. Copied out once, the column is contiguous and every later search walks it in order.
/// The first value of every row of one buffer, as bits, in row order: what [`place_indexed`] scans.
///
/// Built once per buffer with [`RowIndex::of`]; it holds one word per row, a small part of the buffer it indexes.
///
/// # Examples
///
/// ```
/// use the_data::zuco::RowIndex;
///
/// // Two channels per row; a trailing partial row is not indexed.
/// let index = RowIndex::of(&[0.0_f32, 0.5, 1.0, 1.5, 2.0], 2);
/// assert_eq!(index.rows(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowIndex<T: Bits> {
  /// Each row's first word, row by row.
  firsts: Vec<T::Word>,
  /// The values per row of the buffer it was built from.
  channels: usize,
}

impl<T: Bits> RowIndex<T> {
  /// Indexes `buffer`, time-major with `channels` values per row; a trailing partial row is left out.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::RowIndex;
  ///
  /// assert_eq!(RowIndex::of(&[1.0_f64, 2.0, 3.0], 1).rows(), 3);
  /// assert_eq!(RowIndex::<f32>::of(&[], 4).rows(), 0);
  /// assert_eq!(RowIndex::of(&[1.0_f32], 0).rows(), 0, "no channels, no rows");
  /// ```
  #[must_use]
  pub fn of(buffer: &[T], channels: usize) -> Self {
    // One strided pass of one load per row: too little work per row to pay for a hand-off to another thread.
    let firsts = if channels == 0 {
      Vec::new()
    } else {
      words(buffer).chunks_exact(channels).map(|row| row[0]).collect()
    };

    Self { firsts, channels }
  }

  /// Rows indexed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::RowIndex;
  ///
  /// assert_eq!(RowIndex::of(&[0.0_f32; 10], 5).rows(), 2);
  /// ```
  #[must_use]
  pub fn rows(&self) -> usize {
    self.firsts.len()
  }

  /// Whether this index was built from a buffer of `buffer`'s length with `channels` values per row.
  fn fits(&self, buffer: &[T], channels: usize) -> bool {
    self.channels == channels && self.firsts.len() == buffer.len() / channels
  }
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
/// themselves and keeps `-0.0` apart from `0.0`. To search one buffer for many segments, index it once and use
/// [`place_indexed`].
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
  let Some(segment) = placeable(segment, channels) else {
    return Placement::Own;
  };

  for (index, candidate) in candidates.iter().enumerate() {
    let Some(buffer) = candidate else { continue };

    let buffer = words(buffer);

    if let Some(placement) = first_match(segment, buffer, channels, index, strided(buffer, channels, segment[0])) {
      return placement;
    }
  }

  Placement::Own
}

/// [`place`], each candidate searched through its [`RowIndex`]: the same placement, found by a scan that walks one
/// contiguous column instead of striding down the buffer.
///
/// A candidate whose index was not built from a buffer of its length and `channels` is searched as [`place`] would,
/// so the answer never depends on the index.
///
/// # Examples
///
/// ```
/// use the_data::zuco::{Placement, RowIndex, place, place_indexed};
///
/// // One channel per row; the own buffer misses, the next holds the segment from its second row.
/// let (own, next) = ([1.0_f32, 2.0], [7.0_f32, 8.0, 9.0]);
/// let (own_index, next_index) = (RowIndex::of(&own, 1), RowIndex::of(&next, 1));
/// let candidates = [Some((&own[..], &own_index)), Some((&next[..], &next_index)), None];
///
/// let placement = place_indexed(&[8.0, 9.0], &candidates, 1);
/// assert_eq!(placement, Placement::Slice { buffer: 1, start: 1 });
/// assert_eq!(placement, place(&[8.0, 9.0], &[Some(&own), Some(&next), None], 1));
/// ```
#[must_use]
pub fn place_indexed<T: Bits>(
  segment: &[T],
  candidates: &[Option<(&[T], &RowIndex<T>)>],
  channels: usize,
) -> Placement {
  let Some(segment) = placeable(segment, channels) else {
    return Placement::Own;
  };

  let first = segment[0];

  for (index, candidate) in candidates.iter().enumerate() {
    let Some((values, rows)) = candidate else { continue };

    let buffer = words(values);

    let found = if rows.fits(values, channels) {
      first_match(segment, buffer, channels, index, indexed(&rows.firsts, first))
    } else {
      first_match(segment, buffer, channels, index, strided(buffer, channels, first))
    };

    if let Some(placement) = found {
      return placement;
    }
  }

  Placement::Own
}

/// `values` as their bits.
fn words<T: Bits>(values: &[T]) -> &[T::Word] {
  bytemuck::cast_slice(values)
}

/// `segment` as bits, if it can be placed: non-empty, and a whole number of rows of `channels` values.
fn placeable<T: Bits>(segment: &[T], channels: usize) -> Option<&[T::Word]> {
  (channels != 0 && !segment.is_empty() && segment.len().is_multiple_of(channels)).then(|| words(segment))
}

/// The rows of `buffer` whose first value is `first`, in ascending order, found by striding down the buffer.
fn strided<W: bytemuck::Pod + Eq>(buffer: &[W], channels: usize, first: W) -> impl Iterator<Item = usize> {
  buffer
    .chunks_exact(channels)
    .enumerate()
    .filter_map(move |(start, row)| (row[0] == first).then_some(start))
}

/// The rows whose entry in `firsts` is `first`, in ascending order, found by walking the column in order.
fn indexed<W: bytemuck::Pod + Eq>(firsts: &[W], first: W) -> impl Iterator<Item = usize> {
  let mut from = 0;

  std::iter::from_fn(move || {
    let at = from + firsts.get(from..)?.iter().position(|&word| word == first)?;
    from = at + 1;

    Some(at)
  })
}

/// The first of `starts` (rows of candidate `index`, ascending) from which `buffer` holds `segment`, as a placement.
///
/// `segment` is a non-empty whole number of rows, and every start is a whole row of `buffer`.
fn first_match<W: bytemuck::Pod + Eq>(
  segment: &[W],
  buffer: &[W],
  channels: usize,
  index: usize,
  mut starts: impl Iterator<Item = usize>,
) -> Option<Placement> {
  let rows = segment.len() / channels;
  let buffer_rows = buffer.len() / channels;

  starts.find_map(|start| {
    let overlap = rows.min(buffer_rows - start);
    let (at, span) = (start * channels, overlap * channels);

    if buffer[at..at + span] != segment[..span] {
      return None;
    }

    Some(if overlap == rows {
      Placement::Slice { buffer: index, start }
    } else {
      Placement::PrefixSlice {
        buffer: index,
        start,
        rows_in: overlap,
      }
    })
  })
}
