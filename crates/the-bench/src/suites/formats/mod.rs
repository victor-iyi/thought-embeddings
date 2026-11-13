//! The `formats` suite: the readers of source formats, from a file's bytes to decoded numbers.
//!
//! | Benchmarks | What one iteration does |
//! |---|---|
//! | `mat5/inflate-only` | inflates a MAT v5 file to nowhere: what a parse of it cannot avoid |
//! | `mat5/parse/streamed` | parses that file with one struct element in memory at a time |
//! | `mat5/parse/whole` | parses that file into one value tree |
//! | `mat73/read/in-order` | reads the same content from a MAT v7.3 file, with the gaps a fingerprint needs |
//! | `mat73/read/out-of-order` | reads it again, taking from the file only what the parse needs |
//! | `hdf5/read/*` | reads one chunked, deflated HDF5 dataset: chunks of whole rows, and narrower ones |
//! | `samples/to-f32/*` | converts a column of little-endian `single` or `double` samples to `f32` |
//!
//! Both MAT files hold the same content: a struct array of sentences, each with its text, a matrix of samples and a
//! struct array of words, most of which hold a smaller matrix in a cell. So their rows compare the two readers on
//! equal work.
//!
//! A byte rate here counts the bytes of the numbers a benchmark decodes, never the bytes of the file it reads. That
//! makes the rows of one file comparable with each other, and with the other format. A note under the table gives
//! each file's size.
//!
//! Each file is read back once before any clock starts and compared with what was written, number for number.
//! Every iteration then counts what it decoded and checks the count. So a parse that skips part of its file fails;
//! it does not show up as a fast row.

mod hdf5;
mod mat5;
mod mat73;
mod samples;

use std::path::PathBuf;

use rayon::prelude::*;
use the::adapter::mat::{Cell, Data, Dims, Numeric, Struct, Value};

use crate::error::{BenchError, io};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::signal::signal;
use crate::suites::synthetic::{names, text};

/// Channels of every matrix of samples: its first MATLAB dimension.
const CHANNELS: u32 = 128;

/// The one top-level variable of every file this suite writes.
const VARIABLE: &str = "sentences";

/// What the two MAT files hold.
#[derive(Clone, Copy, Debug)]
struct Shape {
  /// Sentences: the elements of the top-level struct array.
  sentences: u32,
  /// Samples in each sentence's matrix.
  sentence_samples: u32,
  /// Words in each sentence.
  words: u32,
  /// Samples in each word's matrix.
  word_samples: u32,
}

impl Shape {
  /// A full run: a few dozen megabytes of samples, most of them in the sentences' matrices.
  const FULL: Self = Self {
    sentences: 24,
    sentence_samples: 2000,
    words: 15,
    word_samples: 100,
  };

  /// A quick run: the same structure, with matrices of a few dozen samples.
  const QUICK: Self = Self {
    sentences: 2,
    sentence_samples: 48,
    words: 3,
    word_samples: 8,
  };
}

/// Runs the formats suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: a synthetic file cannot be written, a reader refuses it, or a read
/// does not decode everything that was written.
pub fn formats(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  mat5::benchmarks(suite, shape)?;
  mat73::benchmarks(suite, shape)?;
  hdf5::benchmarks(suite)?;

  samples::benchmarks(suite)
}

// Sentences are made on all cores and collected in order, so the value is the same however many threads build it.
/// The content of both MAT files: a `1 x sentences` struct array.
fn content(shape: Shape) -> Value {
  let values: Vec<Value> = (0..shape.sentences)
    .into_par_iter()
    .flat_map_iter(|sentence| sentence_fields(shape, sentence))
    .collect();

  Value::Struct(Struct {
    dims: Dims::row(shape.sentences),
    fields: names(["text", "samples", "words"]),
    values,
  })
}

/// The field values of sentence `sentence`: its text, its samples and its words.
fn sentence_fields(shape: Shape, sentence: u32) -> [Value; 3] {
  // One signal per matrix: the sentence's own, then one for each word.
  let seed = u64::from(sentence) * u64::from(shape.words + 1);

  let words: Vec<Value> = (0..shape.words)
    .flat_map(|word| {
      // Every fourth word was never looked at: its samples are a value never assigned.
      let fixated = !(sentence + word).is_multiple_of(4);

      let samples = if fixated {
        Value::Cell(Cell {
          dims: Dims::new(&[1, 1]),
          items: vec![matrix(shape.word_samples, seed + 1 + u64::from(word))],
        })
      } else {
        Value::Empty
      };

      [
        text(&format!("word{word}")),
        Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::from(u8::from(fixated))]))),
        samples,
      ]
    })
    .collect();

  [
    text(&format!("Sentence {sentence} of the synthetic corpus.")),
    matrix(shape.sentence_samples, seed),
    Value::Struct(Struct {
      dims: Dims::row(shape.words),
      fields: names(["text", "fixations", "samples"]),
      values: words,
    }),
  ]
}

/// A `CHANNELS x samples` matrix of `single` holding signal number `seed`.
fn matrix(samples: u32, seed: u64) -> Value {
  let values = signal(CHANNELS as usize * samples as usize, seed);

  Value::Numeric(Numeric::new([CHANNELS, samples], Data::F32(values)))
}

/// What a read of a file decoded, counted so a benchmark can check that it read everything.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Census {
  /// Elements of the top-level struct array.
  elements: u64,
  /// Numeric arrays, at any depth.
  arrays: u64,
  /// Bytes of the numbers in those arrays.
  bytes: u64,
}

impl Census {
  /// The census of a variable held whole.
  fn of(variable: &Value) -> Self {
    let mut census = Self::default();
    census.variable(variable);

    census
  }

  /// Counts a top-level variable: a struct array element by element, anything else as one value.
  fn variable(&mut self, variable: &Value) {
    match variable {
      Value::Struct(array) => array.elements().for_each(|element| self.element(element)),
      other => self.value(other),
    }
  }

  /// Counts one element of the top-level struct array, given its field values.
  fn element(&mut self, values: &[Value]) {
    self.elements += 1;

    for value in values {
      self.value(value);
    }
  }

  /// Counts `value` and everything inside it.
  fn value(&mut self, value: &Value) {
    match value {
      Value::Numeric(numeric) => {
        self.arrays += 1;
        self.bytes += numeric.real.as_bytes().len() as u64;
      }
      Value::Cell(cell) => cell.items.iter().for_each(|item| self.value(item)),
      Value::Struct(array) => array.values.iter().for_each(|item| self.value(item)),
      Value::Empty | Value::Logical(_) | Value::Char(_) => {}
    }
  }
}

/// Whether `read`, a variable read back from a file, holds the numeric arrays of `content`, value for value.
fn same_numbers(read: &Value, content: &Value) -> bool {
  let (mut found, mut written) = (Vec::new(), Vec::new());

  numbers(read, &mut found);
  numbers(content, &mut written);

  found == written
}

// Only the numbers are compared: a text reads back with the storage type of the format it was read from, so two
// equal texts need not be equal values.
/// Adds every numeric array in `value` to `found`, in the order a walk of the value meets them.
fn numbers<'value>(value: &'value Value, found: &mut Vec<&'value Data>) {
  match value {
    Value::Numeric(numeric) => found.push(&numeric.real),
    Value::Cell(cell) => cell.items.iter().for_each(|item| numbers(item, found)),
    Value::Struct(array) => array.values.iter().for_each(|item| numbers(item, found)),
    Value::Empty | Value::Logical(_) | Value::Char(_) => {}
  }
}

/// A synthetic file, written once for the benchmarks that read it.
struct Written {
  /// The folder holding the file; removed when this is dropped.
  _dir: tempfile::TempDir,
  /// The file.
  path: PathBuf,
  /// Its size, in bytes.
  file_bytes: u64,
  /// What a complete read of it decodes.
  census: Census,
}

impl Written {
  /// Writes `bytes` as the file `name` in a scratch folder of its own.
  fn new(scratch: &Scratch, name: &str, bytes: &[u8], census: Census) -> Result<Self, BenchError> {
    let dir = scratch.dir()?;
    let path = dir.path().join(name);

    std::fs::write(&path, bytes).map_err(io(&path))?;

    Ok(Self {
      _dir: dir,
      path,
      file_bytes: bytes.len() as u64,
      census,
    })
  }

  /// One line for the reader: the file's size beside the numbers it holds.
  fn note(&self, what: &str) -> String {
    format!(
      "{what}: a file of {} holding {} of numbers in {} arrays.",
      crate::table::bytes(self.file_bytes),
      crate::table::bytes(self.census.bytes),
      crate::table::count(self.census.arrays),
    )
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_content_holds_what_its_shape_says() {
    let shape = Shape::QUICK;
    let census = Census::of(&content(shape));

    // Of the 6 words of 2 sentences of 3, only word 0 of sentence 0 was never looked at.
    let fixated = 5;
    let matrices = u64::from(shape.sentences) + fixated;
    let scalars = u64::from(shape.sentences * shape.words);

    let samples =
      u64::from(shape.sentences) * u64::from(shape.sentence_samples) + fixated * u64::from(shape.word_samples);

    assert_eq!(census.elements, u64::from(shape.sentences));
    assert_eq!(census.arrays, matrices + scalars);
    assert_eq!(census.bytes, samples * u64::from(CHANNELS) * 4 + scalars * 8);
  }

  #[test]
  fn the_content_is_the_same_every_time_and_no_two_matrices_are() {
    let content_a = content(Shape::QUICK);

    assert_eq!(content_a, content(Shape::QUICK));

    let Value::Struct(sentences) = &content_a else {
      panic!("the content is a struct array");
    };

    assert_ne!(sentences.get(0, "samples"), sentences.get(1, "samples"));
  }

  #[test]
  fn a_census_counts_a_variable_the_same_whole_or_element_by_element() {
    let content = content(Shape::QUICK);
    let whole = Census::of(&content);

    let Value::Struct(sentences) = &content else {
      panic!("the content is a struct array");
    };

    let mut streamed = Census::default();

    for element in sentences.elements() {
      streamed.element(element);
    }

    assert_eq!(streamed, whole);
    assert_eq!(Census::of(&matrix(3, 0)).elements, 0, "a matrix is no struct array");
  }

  #[test]
  fn two_values_hold_the_same_numbers_only_when_every_array_is_equal() {
    let content = content(Shape::QUICK);

    assert!(same_numbers(&content, &content.clone()));
    assert!(!same_numbers(&matrix(3, 0), &matrix(3, 1)), "another signal");
    assert!(!same_numbers(&Value::Empty, &content), "nothing was read");

    // The same numbers under another text are still the same numbers.
    let renamed = Value::Cell(Cell {
      dims: Dims::new(&[1, 2]),
      items: vec![text("other"), matrix(3, 0)],
    });

    let named = Value::Cell(Cell {
      dims: Dims::new(&[1, 2]),
      items: vec![text("name"), matrix(3, 0)],
    });

    assert!(same_numbers(&renamed, &named));
  }
}
