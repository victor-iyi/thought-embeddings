//! Small ZuCo-shaped values and results files for doctests, tests and examples, behind the crate's `testing` feature.
//!
//! The builders make MAT values the way a results file nests them ([`structure`], [`cell`], [`text`], [`single`],
//! [`double`], [`scalar`], [`nan`]). [`results_file`] writes such a value as a corpus's own file format with the MAT
//! test writers of `the-adapter`, and [`parsed`] parses it into an L2 artifact in one call.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco::testing::{cell, nan, parsed, single, structure, text};
//! use the_data::zuco::SegmentKind;
//! use the_data::zuco::layout::segment;
//! use the_data::zuco1::ZUCO1;
//!
//! // One sentence with a two-row EEG buffer, and one word whose only fixation is that buffer's second row.
//! let buffer: Vec<f32> = (0..210_u16).map(f32::from).collect();
//! let fixation = single(105, buffer[105..].to_vec());
//! let word = structure(&["content", "rawEEG"], vec![vec![text("Hi"), cell(vec![fixation])]]);
//! let sentences = structure(&["content", "rawData", "word"], vec![vec![text("Hi"), single(105, buffer), word]]);
//!
//! let work = tempfile::tempdir()?;
//! let l2 = parsed(&ZUCO1, &sentences, work.path())?;
//!
//! // L2 found the fixation's row in the sentence buffer and stored it as a view, not again.
//! let slot = l2.segments()[0];
//! assert_eq!(slot[segment::KIND], SegmentKind::Slice as i64);
//! assert_eq!((slot[segment::START], slot[segment::ROWS_IN]), (1, 1));
//! assert_eq!(nan().numel(), 1, "ZuCo's placeholder for a missing matrix is a 1 x 1 NaN");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fs;
use std::io;
use std::path::Path;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Cell, Char, Data, DataType, Dims, Logical, Numeric, Struct, Value};
use the_adapter::mat73::testing::write_mat73;
use the_adapter::samples::Precision;
use the_adapter::{IngestError, Unit};

use super::layout::{EEG_CHANNELS, VARIABLE};
use super::{Corpus, L2File, dense, parse_name};

/// A char value holding `s`.
#[must_use]
pub fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

/// A double array of `dims` holding `data` (column-major).
#[must_use]
pub fn double(dims: impl Into<Dims>, data: Vec<f64>) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(data)))
}

/// A `1 x 1` double: a word measure, say.
#[must_use]
pub fn scalar(value: f64) -> Value {
  double([1, 1], vec![value])
}

/// A `1 x 1` double NaN: ZuCo's placeholder for a missing matrix.
#[must_use]
pub fn nan() -> Value {
  scalar(f64::NAN)
}

/// A `channels x T` single matrix from `data`, which is time-major: `channels` values per sample, as MATLAB's
/// column-major order stores it. [`results_file`] writes it as double for a corpus whose samples are double.
#[must_use]
pub fn single(channels: usize, data: Vec<f32>) -> Value {
  let samples = data.len().checked_div(channels).unwrap_or(0);

  Value::Numeric(Numeric::new([dense(channels), dense(samples)], Data::F32(data)))
}

/// A `1 x n` cell of `items`.
#[must_use]
pub fn cell(items: Vec<Value>) -> Value {
  Value::Cell(Cell {
    dims: [1, dense(items.len())].into(),
    items,
  })
}

/// A `1 x n` struct array with `fields`: one element per entry of `elements`, each holding one value per field, in
/// field order.
#[must_use]
pub fn structure(fields: &[&str], elements: Vec<Vec<Value>>) -> Value {
  Value::Struct(Struct {
    dims: [1, dense(elements.len())].into(),
    fields: fields.iter().map(|&field| field.to_owned()).collect(),
    values: elements.into_iter().flatten().collect(),
  })
}

/// A `sentenceData` of one sentence: its `content`, and a `105 x rows` `rawData` counting up from 0 in MATLAB's
/// column-major order, so sample `t` of channel `c` holds `105 t + c`.
///
/// # Examples
///
/// ```
/// let sentence = the_data::zuco::testing::one_sentence("Hi", 2);
/// assert_eq!(sentence.numel(), 1, "a 1 x 1 struct array");
/// ```
#[must_use]
pub fn one_sentence(content: &str, rows: u8) -> Value {
  // At most 255 rows of 105 values: the count fits a `u16`, and every such count is an exact `f32`.
  let values = u16::from(rows) * u16::try_from(EEG_CHANNELS).unwrap_or(u16::MAX);
  let raw = single(EEG_CHANNELS, (0..values).map(f32::from).collect());

  structure(&["content", "rawData"], vec![vec![text(content), raw]])
}

/// `value` as a corpus whose samples are of `precision` stores it. For double, every `single` array becomes `double`
/// (each value exactly), and every array takes the storage type a MAT v7.3 file gives it; for single, `value` as it
/// is.
#[must_use]
pub fn as_stored(value: &Value, precision: Precision) -> Value {
  if precision == Precision::Single {
    return value.clone();
  }

  match value {
    Value::Numeric(Numeric {
      dims,
      real: Data::F32(data),
      imag: None,
      ..
    }) => double(dims.clone(), data.iter().map(|&v| f64::from(v)).collect()),
    // A v7.3 file stores every array in its class's own type, and chars as UTF-16 code units.
    Value::Numeric(numeric) => Value::Numeric(Numeric {
      imag: numeric.imag.clone(),
      ..Numeric::new(numeric.dims.clone(), numeric.real.clone())
    }),
    Value::Char(char) => Value::Char(Char {
      storage: DataType::UInt16,
      ..char.clone()
    }),
    Value::Logical(logical) => Value::Logical(Logical {
      storage: DataType::UInt8,
      ..logical.clone()
    }),
    Value::Cell(cell) => Value::Cell(Cell {
      dims: cell.dims.clone(),
      items: cell.items.iter().map(|item| as_stored(item, precision)).collect(),
    }),
    Value::Struct(s) => Value::Struct(Struct {
      dims: s.dims.clone(),
      fields: s.fields.clone(),
      values: s.values.iter().map(|item| as_stored(item, precision)).collect(),
    }),
    Value::Empty => Value::Empty,
  }
}

/// A results file of `corpus` holding `sentences` as its `sentenceData`, in the corpus's own format: MAT v5 with the
/// values as they are for a single-precision corpus, MAT v7.3 with [`as_stored`] values for a double-precision one.
///
/// # Errors
///
/// [`io::Error`] if a value cannot be written in that format.
///
/// # Examples
///
/// ```
/// use the_data::zuco::testing::{one_sentence, results_file};
/// use the_data::{zuco1, zuco2};
///
/// let sentence = one_sentence("Hi", 2);
/// assert!(results_file(&zuco1::ZUCO1, &sentence)?.starts_with(b"MATLAB 5.0 MAT-file"));
/// assert!(results_file(&zuco2::ZUCO2, &sentence)?.starts_with(b"MATLAB 7.3 MAT-file"));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn results_file(corpus: &Corpus, sentences: &Value) -> io::Result<Vec<u8>> {
  match corpus.precision {
    Precision::Single => write_mat(&[(VARIABLE, sentences)], WriteOptions::default()).map_err(io::Error::other),
    Precision::Double => write_mat73(
      &[(VARIABLE, &as_stored(sentences, Precision::Double))],
      the_adapter::mat73::testing::WriteOptions::default(),
    ),
  }
}

/// Writes `sentences` as a results file of `corpus` in `work` ([`results_file`]), parses it into an L2 artifact in
/// `work/l2` ([`Corpus::parse_file`]) and opens that artifact.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be written, and any error of the parse or of [`L2File::open`].
pub fn parsed(corpus: &Corpus, sentences: &Value, work: &Path) -> Result<L2File, IngestError> {
  let source = work.join("resultsZAB_NR.mat");
  let bytes = results_file(corpus, sentences).map_err(|error| IngestError::io(&source, error))?;
  fs::write(&source, bytes).map_err(|error| IngestError::io(&source, error))?;

  let dir = work.join("l2");
  corpus.parse_file(&source, &dir)?;

  L2File::open(dir)
}

/// The unit a results file named `name` is: its subject and task read from the name
/// ([`parse_name`]), itself as its only file, and no size.
///
/// # Examples
///
/// ```
/// let unit = the_data::zuco::testing::unit("resultsZAB_NR.mat");
/// assert_eq!((unit.subject.as_str(), unit.task.as_deref()), ("ZAB", Some("NR")));
/// ```
#[must_use]
pub fn unit(name: &str) -> Unit {
  let (subject, task) = match parse_name(name) {
    Some((subject, task)) => (subject, Some(task.name().to_owned())),
    None => (String::new(), None),
  };

  Unit {
    name: name.to_owned(),
    subject,
    session: None,
    task,
    files: vec![name.to_owned()],
    bytes: 0,
  }
}
