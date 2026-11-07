//! A walkthrough of ZuCo 1.0 through the engine, on a synthetic file small enough to read every number of: the file
//! is written with the MAT test writer, built (parsed into L2, lowered into THE-IR) into a throwaway store, and the
//! recording is read back event by event.
//!
//! The file holds two sentences. Sentence 0 has its own EEG buffer and a word with two fixations: one a slice of the
//! buffer, one with no EEG of its own (a NaN placeholder). Sentence 1 has a word whose fixation EEG L2 found nowhere
//! (an own segment). Every fixation has eye tracking at 500 Hz.
//!
//! `cargo run -p the-data --example zuco_walkthrough`

use std::fs;

use anyhow::{Context, Result};
use the_data::zuco1::layout::{EEG_CHANNELS, ET_CHANNELS};
use the_data::zuco1::{L2File, Zuco1};
use the_ingest::Options;
use the_ingest::mat::testing::{WriteOptions, write_mat};
use the_ingest::mat::{Cell, Char, Data, Numeric, Struct, Value};
use the_ir::EventKind;
use the_ir::layout::{event, extent};
use the_store::Store;

/// A `channels x rows` single matrix whose value at (channel `c`, row `t`) is `base + t + c / 1000`.
fn matrix(channels: usize, rows: u16, base: f32) -> Value {
  let data: Vec<f32> = (0..rows)
    .flat_map(|t| (0..channels).map(move |c| base + f32::from(t) + f32::from(u16::try_from(c).unwrap_or(0)) / 1000.0))
    .collect();
  let dims = [channels, usize::from(rows)].map(|d| u32::try_from(d).unwrap_or(u32::MAX));
  Value::Numeric(Numeric::new(dims, Data::F32(data)))
}

/// Eye tracking of `rows` samples whose time column steps by 2 ms (a 500 Hz tracker).
fn gaze(rows: u16, start_ms: f32) -> Value {
  let data: Vec<f32> = (0..rows)
    .flat_map(|t| [start_ms + 2.0 * f32::from(t), 100.0, 200.0, 3.5])
    .collect();
  Value::Numeric(Numeric::new([4, u32::from(rows)], Data::F32(data)))
}

/// A `1 x n` struct array with `fields`, one element per entry of `elements`.
fn structure(fields: &[&str], elements: Vec<Vec<Value>>) -> Value {
  Value::Struct(Struct {
    dims: [1, u32::try_from(elements.len()).unwrap_or(u32::MAX)].into(),
    fields: fields.iter().map(|&f| f.to_owned()).collect(),
    values: elements.into_iter().flatten().collect(),
  })
}

/// A `1 x n` cell of `items`.
fn cell(items: Vec<Value>) -> Value {
  Value::Cell(Cell {
    dims: [1, u32::try_from(items.len()).unwrap_or(u32::MAX)].into(),
    items,
  })
}

/// A char value.
fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

/// A `1 x 1` double.
fn scalar(value: f64) -> Value {
  Value::Numeric(Numeric::new([1, 1], Data::F64(vec![value])))
}

/// The two sentences described in the module documentation.
fn sentence_data() -> Value {
  let word = ["content", "FFD", "rawEEG", "rawET"];
  let buffer = matrix(EEG_CHANNELS, 8, 0.0);
  let Value::Numeric(numeric) = &buffer else {
    unreachable!("a matrix is numeric")
  };
  let Data::F32(rows) = &numeric.real else {
    unreachable!("a matrix is single")
  };
  // Rows 2..5 of sentence 0's buffer: L2 stores them as a view, not again.
  let slice = Value::Numeric(Numeric::new(
    [105, 3],
    Data::F32(rows[2 * EEG_CHANNELS..5 * EEG_CHANNELS].to_vec()),
  ));

  let s0_words = structure(
    &word,
    vec![vec![
      text("Hello"),
      scalar(180.0),
      cell(vec![slice, scalar(f64::NAN)]),
      cell(vec![gaze(3, 1000.0), gaze(2, 1010.0)]),
    ]],
  );
  let s1_words = structure(
    &word,
    vec![vec![
      text("again"),
      scalar(220.0),
      cell(vec![matrix(EEG_CHANNELS, 4, -50.0)]),
      cell(vec![gaze(4, 2000.0)]),
    ]],
  );

  structure(
    &["content", "rawData", "word"],
    vec![
      vec![text("Hello there."), buffer, s0_words],
      vec![text("Hello again."), scalar(f64::NAN), s1_words],
    ],
  )
}

fn main() -> Result<()> {
  let work = tempfile::tempdir()?;
  let source = work.path().join("zuco1");
  fs::create_dir_all(&source)?;
  let bytes = write_mat(&[("sentenceData", &sentence_data())], WriteOptions::default())?;
  fs::write(source.join("resultsZAB_NR.mat"), &bytes)?;
  println!("wrote resultsZAB_NR.mat ({} bytes)", bytes.len());

  // Parse into L2, check nothing (no reference digests here), lower into THE-IR, index and pin.
  let store = Store::open(work.path().join("store"))?;
  let summary = the_ingest::build(&store, &Zuco1, &source, &Options::default())?;
  println!(
    "built: {} parsed, {} lowered; capabilities {:?}",
    summary.parsed(),
    summary.lowered(),
    summary.index.capabilities
  );

  // The L2 artifact: what the parse stored, and how each fixation's EEG was placed.
  let native = summary.source.units[0].native.context("ZuCo has a native parse")?;
  let l2 = store.get(&native)?.context("the L2 artifact is in the store")?;
  let report = L2File::report(&l2.dir)?;
  println!(
    "L2: {} sentences ({} with EEG), {} words, {} values; fixation EEG by kind {:?}",
    report.sentences, report.sentences_with_raw, report.words, report.values, report.segments.eeg
  );

  // The recording: every event, with the samples its extents point at.
  let (_, dataset) = the_ingest::pinned_dataset(&store, "zuco1")?.context("the build pinned the dataset")?;
  let entry = &dataset.index().recordings[0];
  let recording = dataset.recording(&store, entry)?;
  let streams: Vec<&str> = recording.streams().iter().map(|s| s.meta.name.as_str()).collect();
  println!("recording {}: streams {streams:?}", recording.meta().provenance.source);
  for (row, e) in recording.events()?.iter().enumerate() {
    let kind = EventKind::from_code(e[event::KIND]).context("a known event kind")?;
    let extents: Vec<String> = recording
      .extents()?
      .iter()
      .filter(|x| usize::try_from(x[extent::EVENT]) == Ok(row))
      .map(|x| {
        let stream = streams[usize::try_from(x[extent::STREAM]).unwrap_or(0)];
        let width = if stream == "eeg" { EEG_CHANNELS } else { ET_CHANNELS };
        let samples = recording.extent_samples(x).map_or(0, |s| s.len() / width);
        format!("{stream} {samples} rows")
      })
      .collect();
    println!(
      "  {row:>2} {kind:?} ordinal {}: {}",
      e[event::ORDINAL],
      extents.join(", ")
    );
  }
  for omission in &recording.meta().provenance.omissions {
    println!("  left out: {} {}", omission.count, omission.what);
  }

  Ok(())
}
