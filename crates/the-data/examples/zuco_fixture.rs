//! Builds the tiny ZuCo-shaped corpus the Python package's tests parse: two `results*.mat` files, a few KB each,
//! written with the MAT test writer.
//!
//! ```text
//! cargo run -p the-data --example zuco_fixture
//! cargo run -p the-data --example zuco_fixture -- <out dir>
//! ```
//!
//! With no argument it writes nothing. It builds both files in memory and checks that they are the committed
//! `bindings/python/tests/fixtures/zuco/*.mat`, byte for byte; it exits non-zero when one differs. With a folder it
//! writes the files there, which is how the committed ones were made.
//!
//! Every sample is a formula of its position, so a reader can check it without Rust:
//!
//! - Sentence buffers hold `1000 f + 100 s + t + c / 1000` (file `f`, sentence `s`, row `t`, channel `c`).
//! - Rows a word owns hold the same formula negated: `t` counts from 50 in the prefix slice, from 60 in the own
//!   segment.
//! - Eye-tracking rows hold `10 s + t + c / 10`.
//!
//! Sentence 0's first word also holds a slice of sentence 1's buffer (alignment `+1`), a NaN eye-tracking placeholder
//! (kind `other`) and a slot with eye tracking but no EEG (kind `absent`).
//!
//! The parity fixture beside the committed files (`zuco-parity/*.source.json`) records each file's size and BLAKE3.
//! The files were first written when the MAT test writer named itself `zte-ingest`, so this example keeps that header
//! text rather than the writer's current one. The size and BLAKE3 it prints must equal `source_bytes` and
//! `source_blake3` there.

mod common;

use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use the_adapter::mat::testing::{WriteOptions, header, variable_element};
use the_adapter::mat::{ByteOrder, Value};
use the_data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS};
use the_data::zuco::testing::{cell, double, nan, single, structure, text};

/// What `--help` prints.
const USAGE: &str = "\
usage: zuco_fixture             build both files and compare them with the committed fixture (writes nothing)
       zuco_fixture <out dir>   write resultsZAA_NR.mat and resultsZAB_SR.mat into <out dir>";

/// The files built: name and file number `f` of the formula.
const FILES: [(&str, u16); 2] = [("resultsZAA_NR.mat", 0), ("resultsZAB_SR.mat", 1)];

/// Builds [`FILES`], then writes them into the folder the first argument names, or compares them with the committed
/// fixture when there is none.
fn main() -> Result<ExitCode> {
  let out = match std::env::args_os().nth(1) {
    Some(arg) if arg == "-h" || arg == "--help" => {
      println!("{USAGE}");

      return Ok(ExitCode::SUCCESS);
    }
    out => out.map(PathBuf::from),
  };

  // 1. Build both files in memory, compressed, as MATLAB writes a results file.
  let options = WriteOptions {
    order: ByteOrder::Little,
    compress: true,
    small_elements: true,
  };

  let mut files = Vec::new();

  for (name, f) in FILES {
    let bytes = fixture_file(&sentence_data(f), options)?;
    println!("1. {name}: {} bytes, blake3 {}", bytes.len(), blake3::hash(&bytes));

    files.push((name, bytes));
  }

  // 2. With a folder named, write the files there.
  if let Some(out) = out {
    fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;

    for (name, bytes) in &files {
      let path = out.join(name);
      fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;

      println!("2. wrote {}", path.display());
    }

    return Ok(ExitCode::SUCCESS);
  }

  // 2. With none, compare them with the committed copies: the fixture must stay what this example builds.
  let committed = common::in_workspace(common::FIXTURES)?;
  let mut same = true;

  for (name, bytes) in &files {
    let path = committed.join(name);
    let equal = fs::read(&path).with_context(|| format!("reading {}", path.display()))? == *bytes;
    same &= equal;

    println!(
      "2. {} {}",
      path.display(),
      if equal { "holds these bytes" } else { "DIFFERS" }
    );
  }

  Ok(if same { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// The fields of `sentenceData`, in file order.
const SENTENCE: [&str; 4] = ["content", "rawData", "word", "omissionRate"];

/// The fields of every `word` struct, in file order.
const WORD: [&str; 5] = ["content", "FFD", "rawEEG", "rawET", "nFixations"];

/// Rows of sentence 0's and sentence 1's EEG buffers; sentence 2 has none.
const BUFFER_ROWS: [u16; 2] = [6, 5];

/// The `sentenceData` of file `f`, three sentences: slices (one in the next sentence's buffer), a NaN placeholder
/// and an EEG-less slot; then a prefix slice and an own segment; then no EEG at all.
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
        cell(vec![single(EEG_CHANNELS, prefix)]),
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

/// EEG rows `rows` of file `file`'s sentence `sentence`, time-major: `sign * (1000 f + 100 s + t + c / 1000)`.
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
  single(EEG_CHANNELS, eeg_rows(file, sentence, rows, sign))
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

  single(ET_CHANNELS, data)
}

/// The descriptive text of the committed fixtures' header, before [`header`]'s padding to 116 bytes.
const HEADER_TEXT: &str = "MATLAB 5.0 MAT-file, Platform: zte-ingest testing, byte order Little";

/// Bytes of a MAT v5 header's descriptive text field.
const HEADER_TEXT_BYTES: usize = 116;

/// A MAT file holding `sentences` as `sentenceData`, as the MAT test writer writes it but with [`HEADER_TEXT`] in
/// its header.
fn fixture_file(sentences: &Value, options: WriteOptions) -> Result<Vec<u8>> {
  let mut bytes = header(options.order);

  let text = bytes
    .get_mut(..HEADER_TEXT_BYTES)
    .context("a MAT header is 128 bytes")?;

  text.fill(b' ');
  text[..HEADER_TEXT.len()].copy_from_slice(HEADER_TEXT.as_bytes());
  bytes.extend(variable_element("sentenceData", sentences, options)?);

  Ok(bytes)
}
