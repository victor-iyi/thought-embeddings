//! Writes a tiny ZuCo-shaped corpus (two `results*.mat` files, a few KB each) with the MAT test writer: the fixture the
//! Python package's tests parse. Every EEG sample is a formula of its position, so a reader can check it without Rust.
//!
//! Sentence buffers hold `1000 f + 100 s + t + c / 1000` (file `f`, sentence `s`, row `t`, channel `c`); rows a word
//! owns hold the same formula negated (`t` from 50 in the prefix slice, from 60 in the own segment); eye-tracking
//! rows hold `10 s + t + c / 10`. Sentence 0's first word also holds a slice of sentence 1's buffer (alignment `+1`),
//! a NaN eye-tracking placeholder (kind `other`) and a slot with eye tracking but no EEG (kind `absent`).
//!
//! `cargo run -p the-data --example zuco_fixture -- <out dir>`

use std::fs;
use std::ops::Range;
use std::path::PathBuf;

use anyhow::{Context, Result};
use the_data::zuco1::layout::{EEG_CHANNELS, ET_CHANNELS};
use the_ingest::mat::testing::{WriteOptions, write_mat};
use the_ingest::mat::{ByteOrder, Cell, Char, Data, Dims, Numeric, Struct, Value};

/// The fields of every `word` struct, in file order.
const WORD: [&str; 5] = ["content", "FFD", "rawEEG", "rawET", "nFixations"];
/// The fields of `sentenceData`, in file order.
const SENTENCE: [&str; 4] = ["content", "rawData", "word", "omissionRate"];

/// The files written: name and file number `f` of the formula.
const FILES: [(&str, u16); 2] = [("resultsZAA_NR.mat", 0), ("resultsZAB_SR.mat", 1)];

/// Rows of sentence 0's and sentence 1's EEG buffers; sentence 2 has none.
const BUFFER_ROWS: [u16; 2] = [6, 5];

/// EEG rows `rows` of file `f`'s sentence `sentence`, time-major: `sign * (1000 f + 100 s + t + c / 1000)`.
fn eeg_rows(file: u16, sentence: u16, rows: Range<u16>, sign: f32) -> Vec<f32> {
  rows
    .flat_map(|t| {
      (0..EEG_CHANNELS).map(move |c| {
        let c = f32::from(u16::try_from(c).unwrap_or(u16::MAX));
        sign * (1000.0 * f32::from(file) + 100.0 * f32::from(sentence) + f32::from(t) + c / 1000.0)
      })
    })
    .collect()
}

/// [`eeg_rows`] as a `105 x T` single matrix.
fn eeg(file: u16, sentence: u16, rows: Range<u16>, sign: f32) -> Value {
  matrix(EEG_CHANNELS, eeg_rows(file, sentence, rows, sign))
}

/// `rows` eye-tracking rows of sentence `sentence` as a `4 x T` single matrix: `10 s + t + c / 10`.
fn et(sentence: u16, rows: u16) -> Value {
  let data = (0..rows)
    .flat_map(|t| {
      (0..ET_CHANNELS).map(move |c| {
        let c = f32::from(u16::try_from(c).unwrap_or(u16::MAX));
        10.0 * f32::from(sentence) + f32::from(t) + c / 10.0
      })
    })
    .collect();
  matrix(ET_CHANNELS, data)
}

/// Time-major `data` of `channels` values per row as a `channels x T` single matrix.
fn matrix(channels: usize, data: Vec<f32>) -> Value {
  let dims = [channels, data.len() / channels].map(|d| u32::try_from(d).unwrap_or(u32::MAX));
  Value::Numeric(Numeric::new(dims, Data::F32(data)))
}

/// A double array of `dims` holding `data` (column-major).
fn double(dims: impl Into<Dims>, data: Vec<f64>) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(data)))
}

/// A `1 x 1` double NaN: ZuCo's placeholder for a missing matrix.
fn nan() -> Value {
  double([1, 1], vec![f64::NAN])
}

/// A char value holding `s`.
fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

/// A `1 x n` cell of `items`.
fn cell(items: Vec<Value>) -> Value {
  let n = u32::try_from(items.len()).unwrap_or(u32::MAX);
  Value::Cell(Cell {
    dims: [1, n].into(),
    items,
  })
}

/// A `1 x n` struct array with `fields`, one element per entry of `elements`.
fn structure(fields: &[&str], elements: Vec<Vec<Value>>) -> Value {
  let n = u32::try_from(elements.len()).unwrap_or(u32::MAX);
  Value::Struct(Struct {
    dims: [1, n].into(),
    fields: fields.iter().map(|&f| f.to_owned()).collect(),
    values: elements.into_iter().flatten().collect(),
  })
}

/// Three sentences: slices (one in the next sentence's buffer), a NaN placeholder and an EEG-less slot, then a prefix
/// slice and an own segment, then no EEG at all.
fn sentence_data(f: u16) -> Value {
  let s0_words = structure(
    &WORD,
    vec![
      // Slots: a slice; a NaN EEG placeholder; sentence 1's rows 0..2 with NaN eye tracking; eye tracking only.
      vec![
        text("The"),
        double([1, 1], vec![2.5]),
        cell(vec![eeg(f, 0, 1..4, 1.0), nan(), eeg(f, 1, 0..2, 1.0)]),
        cell(vec![et(0, 3), et(0, 1), nan(), et(0, 2)]),
        double([1, 1], vec![4.0]),
      ],
      // Not fixated: empty rawEEG and rawET.
      vec![
        text("cat"),
        Value::Empty,
        double([1, 0], vec![]),
        double([1, 0], vec![]),
        double([1, 1], vec![0.0]),
      ],
    ],
  );

  // The prefix slice ends sentence 1's buffer (rows 3 and 4) and goes on with two rows of its own.
  let mut prefix = eeg_rows(f, 1, 3..5, 1.0);
  prefix.extend(eeg_rows(f, 1, 50..52, -1.0));
  let s1_words = structure(
    &WORD,
    vec![
      vec![
        text("sat"),
        double([1, 1], vec![1.5]),
        cell(vec![matrix(EEG_CHANNELS, prefix)]),
        cell(vec![et(1, 4)]),
        double([1, 1], vec![1.0]),
      ],
      vec![
        text("down"),
        double([1, 1], vec![3.0]),
        cell(vec![eeg(f, 1, 60..63, -1.0)]),
        cell(vec![et(1, 2)]),
        double([1, 1], vec![1.0]),
      ],
    ],
  );

  structure(
    &SENTENCE,
    vec![
      vec![
        text("The cat"),
        eeg(f, 0, 0..BUFFER_ROWS[0], 1.0),
        s0_words,
        double([1, 1], vec![0.5]),
      ],
      vec![
        text("sat down"),
        eeg(f, 1, 0..BUFFER_ROWS[1], 1.0),
        s1_words,
        double([1, 1], vec![0.0]),
      ],
      vec![text("Nothing recorded."), nan(), nan(), Value::Empty],
    ],
  )
}

/// Writes [`FILES`] into the folder named by the first argument, creating it if needed.
fn main() -> Result<()> {
  let out = PathBuf::from(std::env::args_os().nth(1).context("usage: zuco_fixture <out dir>")?);
  fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
  let options = WriteOptions {
    order: ByteOrder::Little,
    compress: true,
    small_elements: true,
  };

  for (name, f) in FILES {
    let bytes = write_mat(&[("sentenceData", &sentence_data(f))], options)?;
    let path = out.join(name);
    fs::write(&path, &bytes).with_context(|| format!("writing {}", path.display()))?;
    println!("{} ({} bytes)", path.display(), bytes.len());
  }

  Ok(())
}
