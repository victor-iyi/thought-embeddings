//! The synthetic results file: one file laid out as the ZuCo corpora lay theirs out, of the size a [`Shape`] says.
//!
//! A results file holds one variable, a struct array with one element per sentence. A sentence has its text, the EEG
//! recorded while it was read, a vector of band power, and a struct array of its words. A word has its text, its
//! reading measures, and a cell each of EEG and of eye-tracking matrices, with one item per fixation.
//!
//! A real file says most of its EEG twice: a fixation's matrix is nearly always a run of rows of its sentence's own
//! matrix. The parse looks for each fixation in the sentences around it, and stores what it finds only once. This
//! file gives the parse the same search, with every outcome it can have:
//!
//! | The fixation | Its EEG in the file |
//! |---|---|
//! | of most words | a run of rows cut from its sentence's EEG |
//! | of one word in 30 | the last rows of its sentence's EEG, then rows of its own |
//! | of one word in 30 | rows that are in no sentence's EEG |
//! | of one word in 30 | a NaN where the matrix would be: the eye was tracked, the EEG was not kept |
//! | of every fifth word | none: the word was never looked at |
//!
//! The two corpora differ in the container and in the class of the samples ([`Format`]). Everything else in the two
//! files is the same, so their rows in the table compare the two readers on equal content.

use rayon::prelude::*;
use the::adapter::mat::{Cell, Data, Dims, Numeric, Struct, Value};
use the::adapter::samples::Precision;
use the::data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS, VARIABLE};

use super::shape::{Fixation, Part, Shape};
use crate::error::BenchError;
use crate::suite::mix;
use crate::suites::script::{Script, Sentence};
use crate::suites::signal::signal;
use crate::suites::synthetic::{names, text};

/// The fields of a sentence, in the order its values are written.
const SENTENCE_FIELDS: [&str; 4] = ["content", "rawData", "mean_t1", "word"];

/// The fields of a word, in the order its values are written.
const WORD_FIELDS: [&str; 8] = ["content", "nFixations", "FFD", "TRT", "GD", "FFD_t1", "rawEEG", "rawET"];

/// Milliseconds from one row of eye tracking to the next: 500 rows a second.
const TRACKER_STEP_MS: f32 = 2.0;

/// Rows in one chunk of a matrix in a MAT v7.3 file.
const CHUNK_ROWS: u64 = 64;

/// The bits of a `double` that a `single` has no room for.
const BELOW_SINGLE: u64 = (1 << 29) - 1;

/// What sets the results files of one corpus apart from the other's: the container, and the class of the samples.
trait Format {
  /// The class of every sample of a matrix.
  type Sample: Copy + Send + Sync;

  /// Signal number `seed`, `len` samples long.
  fn signal(len: usize, seed: u64) -> Vec<Self::Sample>;

  /// `value` as a sample. Only whole numbers below 2^24 are asked for, so the sample is exact in either class.
  fn sample(value: f32) -> Self::Sample;

  /// The samples as the data of a MAT array.
  fn data(samples: Vec<Self::Sample>) -> Data;

  /// The bytes of a file holding `sentences` as its one variable.
  fn encode(sentences: &Value) -> Result<Vec<u8>, BenchError>;
}

/// MAT v5 with `single` samples, as MATLAB writes a file: little-endian, the variable compressed.
struct SingleV5;

impl Format for SingleV5 {
  type Sample = f32;

  fn signal(len: usize, seed: u64) -> Vec<f32> {
    signal(len, seed)
  }

  fn sample(value: f32) -> f32 {
    value
  }

  fn data(samples: Vec<f32>) -> Data {
    Data::F32(samples)
  }

  fn encode(sentences: &Value) -> Result<Vec<u8>, BenchError> {
    use the::adapter::mat::testing::{WriteOptions, write_mat};

    write_mat(&[(VARIABLE, sentences)], WriteOptions::default()).map_err(BenchError::other)
  }
}

/// MAT v7.3 with `double` samples: each matrix chunked in runs of whole rows and deflated.
struct DoubleV73;

impl Format for DoubleV73 {
  type Sample = f64;

  // A measured double carries noise in the bits a single has no room for. A single made wider has zeros there, and
  // a file of such doubles would deflate far better than a recording does.
  /// The same signal as the `single` file's, with pseudo-random bits where a single has none.
  fn signal(len: usize, seed: u64) -> Vec<f64> {
    let noise = mix(!seed);

    signal(len, seed)
      .into_par_iter()
      .enumerate()
      .map(|(index, sample)| {
        let wide = f64::from(sample).to_bits();

        f64::from_bits(wide | (mix(noise ^ index as u64) & BELOW_SINGLE))
      })
      .collect()
  }

  fn sample(value: f32) -> f64 {
    f64::from(value)
  }

  fn data(samples: Vec<f64>) -> Data {
    Data::F64(samples)
  }

  fn encode(sentences: &Value) -> Result<Vec<u8>, BenchError> {
    use the::adapter::mat73::testing::{WriteOptions, write_mat73};

    let options = WriteOptions {
      chunk: Some([CHUNK_ROWS, EEG_CHANNELS as u64]),
      ..WriteOptions::default()
    };

    write_mat73(&[(VARIABLE, sentences)], options).map_err(BenchError::other)
  }
}

/// The bytes of a results file of `shape`, in the container that goes with samples of `precision`.
///
/// # Errors
///
/// [`BenchError::Other`] if the file cannot be encoded.
pub(super) fn file(precision: Precision, shape: Shape) -> Result<Vec<u8>, BenchError> {
  match precision {
    Precision::Single => SingleV5::encode(&sentence_data::<SingleV5>(shape)),
    Precision::Double => DoubleV73::encode(&sentence_data::<DoubleV73>(shape)),
  }
}

// Sentences are made on all cores and collected in order, so the value is the same however many threads build it.
/// The one variable of a results file of `shape`: a `1 x sentences` struct array.
fn sentence_data<F: Format>(shape: Shape) -> Value {
  let script = Script::new(shape.sentences, shape.words);

  let values: Vec<Value> = script
    .sentences()
    .par_iter()
    .enumerate()
    .flat_map_iter(|(number, sentence)| sentence_fields::<F>(shape, number, sentence))
    .collect();

  Value::Struct(Struct {
    dims: Dims::row(dim(shape.sentences)),
    fields: names(SENTENCE_FIELDS),
    values,
  })
}

/// The field values of sentence number `number`: its text, its EEG, its band power and its words.
fn sentence_fields<F: Format>(shape: Shape, number: usize, sentence: &Sentence) -> [Value; 4] {
  let eeg = F::signal(shape.rows * EEG_CHANNELS, shape.seed(number, Part::Eeg));

  let words: Vec<Value> = sentence
    .words
    .iter()
    .enumerate()
    .flat_map(|(word, content)| word_fields::<F>(shape, number, word, content, &eeg))
    .collect();

  let words = Value::Struct(Struct {
    dims: Dims::row(dim(shape.words)),
    fields: names(WORD_FIELDS),
    values: words,
  });

  [
    text(&sentence.text),
    matrix::<F>(EEG_CHANNELS, eeg),
    power(shape.seed(number, Part::Power)),
    words,
  ]
}

/// The field values of word number `word` of sentence number `sentence`, whose EEG is `eeg`.
fn word_fields<F: Format>(shape: Shape, sentence: usize, word: usize, content: &str, eeg: &[F::Sample]) -> [Value; 8] {
  let fixation = shape.fixation(sentence, word);

  // A word never looked at has no measure, and a `1 x 0` array where its two cells would be.
  if fixation == Fixation::None {
    let none = || Value::Empty;

    return [
      text(content),
      scalar(0.0),
      none(),
      none(),
      none(),
      none(),
      empty_row(),
      empty_row(),
    ];
  }

  let rows = shape.fixation_rows;
  let onset = shape.onset(word);
  let own = || F::signal(rows * EEG_CHANNELS, shape.seed(sentence, Part::Own(word)));

  let segment = match fixation {
    Fixation::Slice => Some(eeg[onset * EEG_CHANNELS..(onset + rows) * EEG_CHANNELS].to_vec()),
    Fixation::PrefixSlice => {
      let head = shape.prefix_rows() * EEG_CHANNELS;
      let mut samples = eeg[eeg.len() - head..].to_vec();

      samples.extend_from_slice(&own()[head..]);

      Some(samples)
    }
    Fixation::Own => Some(own()),
    Fixation::Placeholder | Fixation::None => None,
  };

  let recorded = segment.map_or_else(|| scalar(f64::NAN), |samples| matrix::<F>(EEG_CHANNELS, samples));
  let duration = scalar(f64::from(TRACKER_STEP_MS) * f64::from(dim(rows)));

  [
    text(content),
    scalar(1.0),
    duration.clone(),
    duration.clone(),
    duration,
    power(shape.seed(sentence, Part::WordPower(word))),
    cell(recorded),
    cell(gaze::<F>(shape, sentence, word)),
  ]
}

// The lowering measures the tracker's rate from the time column, so the times must step as a tracker's do.
/// The eye tracking of the fixation of word number `word`: for each row a time, two positions and a pupil size, the
/// time in milliseconds from the start of the sentence.
fn gaze<F: Format>(shape: Shape, sentence: usize, word: usize) -> Value {
  let seed = shape.seed(sentence, Part::Gaze(word));
  let mut samples = F::signal(shape.fixation_rows * ET_CHANNELS, seed);
  let onset = shape.onset(word);

  for (row, values) in samples.as_chunks_mut::<ET_CHANNELS>().0.iter_mut().enumerate() {
    values[0] = F::sample(TRACKER_STEP_MS * small(onset + row));
  }

  matrix::<F>(ET_CHANNELS, samples)
}

/// A `channels x T` matrix of the file's sample class holding `samples`, one row of channels after the other.
fn matrix<F: Format>(channels: usize, samples: Vec<F::Sample>) -> Value {
  let dims = [channels, samples.len() / channels].map(dim);

  Value::Numeric(Numeric::new(dims, F::data(samples)))
}

/// A band power: one `double` per channel, from signal number `seed`.
fn power(seed: u64) -> Value {
  let values = signal(EEG_CHANNELS, seed).into_iter().map(f64::from).collect();

  Value::Numeric(Numeric::new([dim(EEG_CHANNELS), 1], Data::F64(values)))
}

/// A `1 x 1` `double`.
fn scalar(value: f64) -> Value {
  Value::Numeric(Numeric::new([1, 1], Data::F64(vec![value])))
}

/// A `1 x 0` `double`: what a field holds when there was nothing to put in it.
fn empty_row() -> Value {
  Value::Numeric(Numeric::new([1, 0], Data::F64(Vec::new())))
}

/// A `1 x 1` cell holding `item`.
fn cell(item: Value) -> Value {
  Value::Cell(Cell {
    dims: Dims::new(&[1, 1]),
    items: vec![item],
  })
}

/// A length as a MAT dimension.
fn dim(length: usize) -> u32 {
  u32::try_from(length).unwrap_or(u32::MAX)
}

/// A count below 65,536 as a float, exactly.
fn small(count: usize) -> f32 {
  f32::from(u16::try_from(count).unwrap_or(u16::MAX))
}

#[cfg(test)]
mod tests;
