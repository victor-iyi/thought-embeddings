//! Tests of the synthetic results file: what the value built from a shape holds.

use the::data::zuco::{Placement, place};

use super::*;
use crate::testing::TestResult;

/// Field `name` of element `index` of the struct array `array`.
fn field<'value>(array: &'value Value, index: usize, name: &str) -> Option<&'value Value> {
  match array {
    Value::Struct(array) => array.get(index, name),
    _ => None,
  }
}

/// The samples of a `single` matrix.
fn singles(value: Option<&Value>) -> Option<&[f32]> {
  match value {
    Some(Value::Numeric(Numeric {
      real: Data::F32(samples),
      ..
    })) => Some(samples),
    _ => None,
  }
}

/// Bytes of the sample matrices in `value`: every `rawData`, and every matrix in a `rawEEG` or `rawET` cell.
fn sample_bytes(value: &Value) -> u64 {
  let Value::Struct(array) = value else {
    return 0;
  };

  let matrix_bytes = |item: &Value| match item {
    Value::Numeric(numeric) if numeric.dims.numel() > 1 => numeric.real.as_bytes().len() as u64,
    _ => 0,
  };

  array
    .values
    .iter()
    .enumerate()
    .map(
      |(index, item)| match (array.fields[index % array.fields.len()].as_str(), item) {
        ("rawData", matrix) => matrix_bytes(matrix),
        ("rawEEG" | "rawET", Value::Cell(cell)) => cell.items.iter().map(matrix_bytes).sum(),
        ("word", words) => sample_bytes(words),
        _ => 0,
      },
    )
    .sum()
}

#[test]
fn a_double_sample_is_its_single_with_noise_in_the_bits_a_single_lacks() {
  let (single, double) = (SingleV5::signal(1000, 3), DoubleV73::signal(1000, 3));

  let widened = single
    .iter()
    .zip(&double)
    .all(|(single, double)| double.to_bits() & !BELOW_SINGLE == f64::from(*single).to_bits());

  let noisy = double
    .iter()
    .filter(|double| double.to_bits() & BELOW_SINGLE != 0)
    .count();

  assert!(widened);
  assert!(noisy > 990, "{noisy} of 1000");
  assert_eq!(double, DoubleV73::signal(1000, 3), "the noise is the same every time");
  assert_ne!(double, DoubleV73::signal(1000, 4));
}

#[test]
fn the_sample_matrices_of_a_file_add_up_to_what_its_shape_says() {
  let shape = Shape::QUICK;
  let single = sample_bytes(&sentence_data::<SingleV5>(shape));
  let double = sample_bytes(&sentence_data::<DoubleV73>(shape));

  assert_eq!(single, shape.sample_bytes(Precision::Single));
  assert_eq!(double, shape.sample_bytes(Precision::Double));
}

// The same search the parse makes, on the value before it is ever written to a file.
#[test]
fn each_fixation_is_found_in_its_sentence_where_its_kind_says() -> TestResult {
  let shape = Shape::QUICK;
  let sentences = sentence_data::<SingleV5>(shape);

  for sentence in 0..shape.sentences {
    let eeg = singles(field(&sentences, sentence, "rawData")).ok_or("a sentence has its EEG")?;
    let words = field(&sentences, sentence, "word").ok_or("a sentence has its words")?;

    for word in 0..shape.words {
      let recorded = match field(words, word, "rawEEG") {
        Some(Value::Cell(cell)) => singles(cell.items.first()),
        _ => None,
      };

      let found = recorded.map(|segment| place(segment, &[Some(eeg)], EEG_CHANNELS));

      let expected = match shape.fixation(sentence, word) {
        Fixation::Slice => Some(Placement::Slice {
          buffer: 0,
          start: shape.onset(word),
        }),
        Fixation::PrefixSlice => Some(Placement::PrefixSlice {
          buffer: 0,
          start: shape.rows - shape.prefix_rows(),
          rows_in: shape.prefix_rows(),
        }),
        Fixation::Own => Some(Placement::Own),
        Fixation::Placeholder | Fixation::None => None,
      };

      assert_eq!(found, expected, "sentence {sentence}, word {word}");
    }
  }

  Ok(())
}

#[test]
fn the_eye_tracker_steps_two_milliseconds_from_one_row_to_the_next() -> TestResult {
  let shape = Shape::QUICK;
  let gaze = gaze::<SingleV5>(shape, 0, 2);
  let samples = singles(Some(&gaze)).ok_or("eye tracking is a matrix")?;
  let times: Vec<f32> = samples.as_chunks::<ET_CHANNELS>().0.iter().map(|row| row[0]).collect();

  assert_eq!(times.len(), shape.fixation_rows);
  assert_eq!(times[0], TRACKER_STEP_MS * small(shape.onset(2)));
  assert!(times.windows(2).all(|pair| pair[1] - pair[0] == TRACKER_STEP_MS));

  Ok(())
}

#[test]
fn a_word_never_looked_at_has_no_measure_and_no_cell() -> TestResult {
  let shape = Shape::QUICK;

  let skipped = (0..shape.words)
    .find(|&word| shape.fixation(0, word) == Fixation::None)
    .ok_or("the first sentence of the quick file has a word never looked at")?;

  let [_, fixations, first, .., eeg, tracking] = word_fields::<SingleV5>(shape, 0, skipped, "word", &[]);

  assert_eq!(fixations, scalar(0.0));
  assert_eq!(first, Value::Empty);
  assert_eq!((eeg.numel(), tracking.numel()), (0, 0));

  Ok(())
}

#[test]
fn a_file_is_the_same_every_time_it_is_made() -> TestResult {
  for precision in [Precision::Single, Precision::Double] {
    assert_eq!(file(precision, Shape::QUICK)?, file(precision, Shape::QUICK)?);
  }

  Ok(())
}
