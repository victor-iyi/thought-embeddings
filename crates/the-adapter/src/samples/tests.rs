//! Conversions keep or round every sample the same way on any number of threads, and borrow when they can.

use super::*;
use crate::crew::{Crew, on_pool};

/// `n` doubles of every kind: fractions, values past `f32`'s range, zeros of both signs, NaNs and infinities.
fn doubles(n: usize) -> Vec<f64> {
  let special = [f64::NAN, -0.0, f64::INFINITY, 1e300, 1e-50, f64::NEG_INFINITY, 0.1];
  let mut state = 0x9e37_79b9_7f4a_7c15_u64;

  (0..n)
    .map(|i| {
      // xorshift64: cheap, deterministic noise.
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      if i % 97 == 0 {
        special[(i / 97) % special.len()]
      } else {
        f64::from_bits(state)
      }
    })
    .collect()
}

/// The bits of `values`, which is how two sample buffers are compared (a NaN equals itself).
fn bits(values: &[f32]) -> Vec<u32> {
  values.iter().map(|value| value.to_bits()).collect()
}

/// `values` as the little-endian bytes of a sample column.
fn le_bytes(values: &[f64]) -> Vec<u8> {
  values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The rounding loss of `values` taken one at a time, each compared with the running maximum.
///
/// What the scans must give whatever way they group their values.
fn loss_one_by_one(values: impl IntoIterator<Item = f64>) -> RoundingLoss {
  let mut total = RoundingLoss::default();

  for value in values {
    #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
    let lost = (value - f64::from(value as f32)).abs();

    if lost > 0.0 {
      total.changed += 1;
      total.max_abs = total.max_abs.max(lost);
    }
  }

  total
}

#[test]
fn doubles_round_to_nearest_and_singles_keep_their_bits() {
  let doubles = [1.0_f64, 0.1, -0.0, f64::NAN, 3.000_000_1, 1e-50, 1e300];
  let bytes = le_bytes(&doubles);
  let mut out = Vec::new();
  to_f32_le(&bytes, Precision::Double, &mut out);

  #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
  let expected: Vec<u32> = doubles.iter().map(|&v| (v as f32).to_bits()).collect();

  assert_eq!(bits(&out), expected);

  let singles = [f32::NAN, -0.0, 7.25, f32::MIN_POSITIVE / 2.0];
  let mut bytes: Vec<u8> = singles.iter().flat_map(|v| v.to_le_bytes()).collect();
  bytes.push(0xff);
  to_f32_le(&bytes, Precision::Single, &mut out);

  assert_eq!(bits(&out), bits(&singles), "bit for bit, the trailing byte ignored");
}

#[test]
fn a_long_run_converts_to_the_same_bits_on_any_number_of_threads() {
  // Long enough to be split into several tasks, and not a whole number of them.
  let values = doubles(PARALLEL_SAMPLES + TASK_SAMPLES + 3);
  let double_bytes = le_bytes(&values);

  #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
  let singles: Vec<f32> = values.iter().map(|&v| v as f32).collect();

  let single_bytes: Vec<u8> = singles.iter().flat_map(|v| v.to_le_bytes()).collect();
  let expected = bits(&singles);

  for threads in [1, 2, 7] {
    let (extended, filled) = on_pool(threads, || {
      // Buffers that already hold something: the conversion replaces it.
      let (mut from_doubles, mut from_singles) = (vec![1.0; 10], Vec::new());
      to_f32_le(&double_bytes, Precision::Double, &mut from_doubles);
      to_f32_le(&single_bytes, Precision::Single, &mut from_singles);

      let (mut into_doubles, mut into_singles) = (vec![7.0; values.len()], vec![7.0; values.len()]);
      fill_f32_le(&double_bytes, Precision::Double, &mut into_doubles);
      fill_f32_le(&single_bytes, Precision::Single, &mut into_singles);

      ([from_doubles, from_singles], [into_doubles, into_singles])
    });

    for converted in extended.iter().chain(&filled) {
      assert_eq!(bits(converted), expected, "{threads} threads");
    }
  }
}

#[test]
fn a_long_run_is_shared_between_threads_and_a_short_one_is_not() {
  let long = vec![[0_u8; 4]; 2 * PARALLEL_SAMPLES];
  let short = &long[..PARALLEL_SAMPLES - 1];

  let (long_threads, short_threads, caller) = on_pool(4, || {
    let (extended, filled) = (Crew::default(), Crew::default());
    let (extended_alone, filled_alone) = (Crew::default(), Crew::default());
    let mut out = Vec::new();

    extend(&mut out, &long, |sample| {
      extended.meet();

      f32::from_le_bytes(*sample)
    });

    assert_eq!(out.len(), long.len());

    fill(&mut out, &long, |sample| {
      filled.meet();

      f32::from_le_bytes(*sample)
    });

    extend(&mut out, short, |sample| {
      extended_alone.note();

      f32::from_le_bytes(*sample)
    });

    fill(&mut out[..short.len()], short, |sample| {
      filled_alone.note();

      f32::from_le_bytes(*sample)
    });

    (
      [extended.threads().len(), filled.threads().len()],
      [extended_alone.threads(), filled_alone.threads()],
      std::thread::current().id(),
    )
  });

  for threads in long_threads {
    assert!(
      threads > 1,
      "a run long enough to split was converted by {threads} thread"
    );
  }

  for threads in short_threads {
    assert_eq!(threads, [caller], "a run too short to split stays where it is");
  }
}

#[test]
fn filling_a_slice_gives_what_the_vector_form_gives() {
  let values = doubles(1000);
  let bytes = le_bytes(&values);
  let (mut expected, mut out) = (Vec::new(), vec![0.0; 1000]);

  to_f32_le(&bytes, Precision::Double, &mut expected);
  fill_f32_le(&bytes, Precision::Double, &mut out);

  assert_eq!(bits(&out), bits(&expected));

  // The bytes of the converted samples are single-precision samples; a trailing fragment is ignored.
  let mut singles: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
  singles.extend_from_slice(&[0xff; 3]);
  out.fill(0.0);
  fill_f32_le(&singles, Precision::Single, &mut out);

  assert_eq!(bits(&out), bits(&expected));

  // Nothing to convert fills nothing.
  fill_f32_le(&[], Precision::Double, &mut []);
}

#[test]
#[should_panic(expected = "the output holds 3 samples and the input 2")]
fn filling_a_slice_of_another_length_than_the_samples_panics() {
  fill_f32_le(&le_bytes(&[1.0, 2.0]), Precision::Double, &mut [0.0; 3]);
}

#[test]
fn single_samples_are_borrowed_when_aligned_and_copied_when_not() {
  let samples = [1.5_f32, f32::NAN, -0.0, 7.25, 3.0];
  // The bytes of an `f32` buffer start on an `f32` boundary; one byte further in they do not.
  let aligned: &[u8] = bytemuck::cast_slice(&samples);
  let mut scratch = vec![42.0];

  if cfg!(target_endian = "little") {
    let borrowed = as_f32_le(aligned, Precision::Single, &mut scratch);

    assert_eq!(bits(borrowed), bits(&samples));

    assert!(
      std::ptr::eq(borrowed.as_ptr().cast::<u8>(), aligned.as_ptr()),
      "nothing was copied"
    );

    assert_eq!(scratch, [42.0], "the scratch buffer was not needed");
  }

  // The same samples one byte off: bytes 1..17 hold no aligned `f32`, so they are converted into the scratch buffer.
  let mut shifted = vec![0_u8];
  shifted.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
  shifted.push(0xff);

  let copied = as_f32_le(&shifted[1..], Precision::Single, &mut scratch);

  assert_eq!(bits(copied), bits(&samples), "bit for bit, the trailing byte ignored");
  assert_eq!(bits(&scratch), bits(&samples));

  // Aligned bytes with a trailing fragment are still borrowed, without the fragment.
  let borrowed = as_f32_le(&aligned[..aligned.len() - 1], Precision::Single, &mut scratch);

  assert_eq!(bits(borrowed), bits(&samples[..4]));
}

#[test]
fn double_samples_are_always_converted_into_the_scratch_buffer() {
  let values = [0.5_f64, 0.1, f64::NAN, 1e300];
  let bytes = le_bytes(&values);
  let (mut scratch, mut reference) = (Vec::new(), Vec::new());

  to_f32_le(&bytes, Precision::Double, &mut reference);

  assert_eq!(
    bits(as_f32_le(&bytes, Precision::Double, &mut scratch)),
    bits(&reference)
  );
}

#[test]
fn the_rounding_loss_counts_only_values_that_change_and_keeps_the_largest_change() {
  let values = [0.25_f64, 0.1, 1_000_000.1, f64::NAN, f64::NEG_INFINITY];
  let bytes = le_bytes(&values);

  let loss = rounding_loss(&bytes);

  #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
  let change = |v: f64| (v - f64::from(v as f32)).abs();

  assert_eq!(loss.changed, 2);
  assert_eq!(loss.max_abs, change(0.1).max(change(1_000_000.1)));
  assert_eq!(rounding_loss(&[]), RoundingLoss::default());
}

#[test]
fn a_rounding_loss_of_any_length_is_what_its_values_give_one_by_one() {
  // Values that change by different finite amounts, so the largest change is one value's own, and values that never
  // count. Every length up to a few blocks puts each of them in every lane and in the part left after the blocks.
  let kinds = [
    0.1,
    1_000_000.1,
    f64::NAN,
    0.25,
    -123_456.789,
    f64::INFINITY,
    -0.0,
    1e-50,
    3.000_000_1,
    f64::NEG_INFINITY,
    16_777_217.0,
  ];

  for len in 0..=4 * LANES + 3 {
    for shift in 0..kinds.len() {
      let values: Vec<f64> = (0..len).map(|i| kinds[(i + shift) % kinds.len()]).collect();
      let expected = loss_one_by_one(values.iter().copied());
      let mut bytes = le_bytes(&values);

      assert_eq!(rounding_loss(&bytes), expected, "{len} values from kind {shift}");

      // A trailing fragment of a value is ignored.
      bytes.extend_from_slice(&[0xff; 7]);

      assert_eq!(rounding_loss(&bytes), expected, "{len} values and a fragment");
    }
  }

  // Values past `f32`'s range change by an infinite amount, in whatever lane they fall.
  let wide = doubles(10 * LANES + 5);

  assert_eq!(rounding_loss(&le_bytes(&wide)), loss_one_by_one(wide.iter().copied()));
  assert!(rounding_loss(&le_bytes(&wide)).max_abs.is_infinite());
}

#[test]
fn a_columns_rounding_loss_is_that_of_its_values_alone() {
  // Rows of three channels; each column is checked against the same values taken one by one. Every row count up to
  // a few blocks is tried, so rows fall in every lane and in the part left after the blocks.
  let values = doubles(3 * (4 * LANES + 3));

  for rows in 0..=4 * LANES + 3 {
    let bytes = le_bytes(&values[..3 * rows]);

    for channel in 0..3 {
      let column = values[..3 * rows].iter().copied().skip(channel).step_by(3);

      assert_eq!(
        rounding_loss_column(&bytes, 24, 8 * channel),
        loss_one_by_one(column),
        "{rows} rows, channel {channel}"
      );
    }
  }

  let rows = le_bytes(&values);

  assert!(
    rounding_loss_column(&rows, 24, 0).changed > 0,
    "the column holds values f32 cannot"
  );

  // A trailing fragment of a row is ignored, like a trailing fragment of a value.
  assert_eq!(
    rounding_loss_column(&rows[..rows.len() - 1], 24, 0),
    rounding_loss_column(&rows[..rows.len() - 24], 24, 0)
  );

  // A row as long as the whole buffer is one row; a longer one is none.
  assert_eq!(rounding_loss_column(&rows, rows.len(), 8), loss_one_by_one([values[1]]));

  assert_eq!(rounding_loss_column(&rows, rows.len() + 8, 8), RoundingLoss::default());
  assert_eq!(rounding_loss_column(&rows, usize::MAX, 8), RoundingLoss::default());

  // No row holds a value past its end, at an offset that overflows, or in no bytes at all.
  for (row_bytes, offset) in [(24, 17), (24, 24), (24, usize::MAX), (4, 0), (0, 0)] {
    assert_eq!(
      rounding_loss_column(&rows, row_bytes, offset),
      RoundingLoss::default(),
      "rows of {row_bytes} bytes, offset {offset}"
    );
  }
}
