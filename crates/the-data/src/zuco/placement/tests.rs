//! Unit tests of `place` on hand-built rows (slices, prefix slices and own segments, the order of the search, and
//! comparison by bits), and property tests against the definition applied row by row and of the indexed search
//! against the plain one.

use proptest::prelude::*;

use super::*;

/// Rows of two channels whose values are distinct, so a match can only be the intended one.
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

#[test]
fn an_index_that_does_not_fit_its_buffer_is_ignored_and_the_buffer_searched_in_full() {
  let buffer = rows(0..10);
  let segment = rows(4..6);
  let wrong_length = RowIndex::of(&rows(0..3), 2);
  let wrong_channels = RowIndex::of(&buffer, 4);

  for index in [&wrong_length, &wrong_channels] {
    assert_eq!(
      place_indexed(&segment, &[Some((&buffer[..], index))], 2),
      Placement::Slice { buffer: 0, start: 4 }
    );
  }
}

#[test]
fn an_index_holds_the_first_value_of_every_whole_row() {
  let index = RowIndex::of(&[1.0_f32, 9.0, 2.0, 9.0, 3.0], 2);

  assert_eq!(index.rows(), 2);
  assert_eq!(index.firsts, [1.0_f32.to_bits(), 2.0_f32.to_bits()]);
}

/// The definition of [`place`], applied without its one-value-per-row scan: the first candidate, and in it the
/// earliest row, from which every value equals the segment's, bit for bit, for as long as both last.
fn by_definition(segment: &[f32], candidates: &[Option<&[f32]>], channels: usize) -> Placement {
  let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
  let rows = segment.len() / channels;

  for (buffer, candidate) in candidates.iter().enumerate() {
    let Some(candidate) = candidate else { continue };

    let held = candidate.len() / channels;

    for start in 0..held {
      let overlap = rows.min(held - start);
      let here = &candidate[start * channels..(start + overlap) * channels];

      if bits(here) == bits(&segment[..overlap * channels]) {
        return if overlap == rows {
          Placement::Slice { buffer, start }
        } else {
          Placement::PrefixSlice {
            buffer,
            start,
            rows_in: overlap,
          }
        };
      }
    }
  }

  Placement::Own
}

/// Samples from a few values that repeat often, so equal rows, signed zeros and NaNs all occur.
fn sample() -> impl Strategy<Value = f32> {
  prop::sample::select(vec![0.0_f32, -0.0, 1.0, 2.5, f32::NAN])
}

/// `rows` rows of `channels` samples each.
fn rows_of(rows: std::ops::Range<usize>, channels: usize) -> impl Strategy<Value = Vec<f32>> {
  rows.prop_flat_map(move |rows| prop::collection::vec(sample(), rows * channels))
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

  #[test]
  fn any_run_of_a_buffers_rows_is_a_slice_at_the_earliest_equal_row(
    (channels, buffer, from, len) in (1_usize..4).prop_flat_map(|channels| {
      (Just(channels), rows_of(1..12, channels)).prop_flat_map(|(channels, buffer)| {
        let held = buffer.len() / channels;

        (Just(channels), Just(buffer), 0..held).prop_flat_map(move |(channels, buffer, from)| {
          (Just(channels), Just(buffer), Just(from), 1..=held - from)
        })
      })
    })
  ) {
    let segment = buffer[from * channels..(from + len) * channels].to_vec();
    let placement = place(&segment, &[Some(&buffer)], channels);

    prop_assert_eq!(placement, by_definition(&segment, &[Some(&buffer)], channels));

    // Found in full, at its own row or at an earlier row that holds the same values.
    let Placement::Slice { buffer: 0, start } = placement else {
      return Err(TestCaseError::fail(format!("{placement:?} is not a slice")));
    };

    prop_assert!(start <= from);
  }

  #[test]
  fn a_run_that_goes_on_past_the_buffers_end_is_found_from_its_first_row(
    (channels, buffer, from, extra) in (1_usize..4).prop_flat_map(|channels| {
      (Just(channels), rows_of(1..12, channels)).prop_flat_map(|(channels, buffer)| {
        let held = buffer.len() / channels;

        (Just(channels), Just(buffer), 0..held, rows_of(1..4, channels))
      })
    })
  ) {
    let mut segment = buffer[from * channels..].to_vec();
    segment.extend(&extra);

    let placement = place(&segment, &[Some(&buffer)], channels);

    prop_assert_eq!(placement, by_definition(&segment, &[Some(&buffer)], channels));

    // Its first rows end the buffer, so it is never an own segment: a prefix slice, or (when an earlier run of the
    // buffer happens to hold every row, the extra ones too) a slice.
    match placement {
      Placement::PrefixSlice { buffer: 0, start, rows_in } => {
        prop_assert!(start <= from);
        prop_assert_eq!(start + rows_in, buffer.len() / channels, "a prefix slice runs to the buffer's end");
      }
      Placement::Slice { buffer: 0, start } => prop_assert!(start < from),
      other => return Err(TestCaseError::fail(format!("{other:?}"))),
    }
  }

  #[test]
  fn any_segment_against_any_candidates_is_placed_as_the_definition_says(
    (channels, segment, own, next, previous) in (1_usize..4).prop_flat_map(|channels| {
      let candidate = || prop::option::of(rows_of(0..8, channels));

      (Just(channels), rows_of(0..5, channels), candidate(), candidate(), candidate())
    })
  ) {
    let candidates = [own.as_deref(), next.as_deref(), previous.as_deref()];
    let expected = if segment.is_empty() { Placement::Own } else { by_definition(&segment, &candidates, channels) };

    prop_assert_eq!(place(&segment, &candidates, channels), expected);
  }

  #[test]
  fn the_indexed_search_places_any_segment_where_the_plain_one_does(
    (channels, segment, own, next, previous) in (1_usize..4).prop_flat_map(|channels| {
      let candidate = || prop::option::of(rows_of(0..8, channels));

      (Just(channels), rows_of(0..5, channels), candidate(), candidate(), candidate())
    })
  ) {
    let candidates = [own.as_deref(), next.as_deref(), previous.as_deref()];
    let indexes = candidates.map(|candidate| candidate.map(|buffer| RowIndex::of(buffer, channels)));

    let indexed: Vec<_> = candidates
      .iter()
      .zip(&indexes)
      .map(|(buffer, index)| buffer.zip(index.as_ref()))
      .collect();

    prop_assert_eq!(place_indexed(&segment, &indexed, channels), place(&segment, &candidates, channels));
  }
}
