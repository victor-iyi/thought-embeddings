//! A walkthrough of a ZuCo corpus through the engine, on a synthetic file small enough to read every number of: the
//! file is written with the corpus's own format (MAT v5 with `single` samples for ZuCo 1.0, MAT v7.3 with `double`
//! ones for ZuCo 2.0) by the test writers, built (parsed into L2, lowered into THE-IR) into a throwaway store, and the
//! recording is read back event by event, each with the samples its extents point at.
//!
//! The file holds two sentences. Sentence 0 has its own EEG buffer and a word with two fixations: one a slice of the
//! buffer, one with no EEG of its own (a NaN placeholder). Sentence 1 has a word whose fixation EEG L2 found nowhere
//! (an own segment). Every fixation has eye tracking at 500 Hz.
//!
//! The extents are grouped by event in one pass before printing, so reading a recording costs its events plus its
//! extents, not their product.
//!
//! `cargo run -p the-data --example zuco_walkthrough [-- --dataset zuco1|zuco2]` (default `zuco1`); it needs no data.
//! It prints the file's size, the build's counts, the L2 report, the recording's streams, one line per event with
//! its extents' rows, and what the lowering left out.

use std::fs;

use anyhow::{Context, Result, bail};
use the_adapter::mat::{Cell, Char, Data, DataType, Numeric, Struct, Value};
use the_adapter::samples::Precision;
use the_data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS};
use the_data::zuco::{Corpus, L2File};
use the_data::{zuco1, zuco2};
use the_ingest::Options;
use the_ir::EventKind;
use the_ir::layout::{event, extent};
use the_store::Store;

/// The usage line `--help` prints.
const USAGE: &str = "usage: zuco_walkthrough [--dataset zuco1|zuco2]  (synthetic; needs no data)";

/// The corpora this walkthrough can write a file for.
const CORPORA: [&Corpus; 2] = [&zuco1::ZUCO1, &zuco2::ZUCO2];

/// `data` (time-major, `channels` values per row) as a `channels x T` matrix of `precision`.
fn numeric(channels: usize, data: Vec<f32>, precision: Precision) -> Value {
  let dims = [channels, data.len() / channels].map(|d| u32::try_from(d).unwrap_or(u32::MAX));

  let data = match precision {
    Precision::Single => Data::F32(data),
    Precision::Double => Data::F64(data.into_iter().map(f64::from).collect()),
  };

  Value::Numeric(Numeric::new(dims, data))
}

/// `rows` time-major EEG rows whose value at (row `t`, channel `c`) is `base + t + c / 1000`.
fn eeg_rows(rows: std::ops::Range<u16>, base: f32) -> Vec<f32> {
  rows
    .flat_map(|t| {
      (0..EEG_CHANNELS).map(move |c| base + f32::from(t) + f32::from(u16::try_from(c).unwrap_or(0)) / 1000.0)
    })
    .collect()
}

/// Eye tracking of `rows` samples whose time column steps by 2 ms (a 500 Hz tracker).
fn gaze(rows: u16, start_ms: f32, precision: Precision) -> Value {
  let data = (0..rows)
    .flat_map(|t| [start_ms + 2.0 * f32::from(t), 100.0, 200.0, 3.5])
    .collect();

  numeric(ET_CHANNELS, data, precision)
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

// A v7.3 file stores chars as UTF-16 code units, a v5 file as the writer's default (UTF-8).
/// A char value, stored as the corpus's format stores it.
fn text(s: &str, precision: Precision) -> Value {
  let mut char = Char::from_text(s);

  if precision == Precision::Double {
    char.storage = DataType::UInt16;
  }

  Value::Char(char)
}

/// A `1 x 1` double.
fn scalar(value: f64) -> Value {
  Value::Numeric(Numeric::new([1, 1], Data::F64(vec![value])))
}

/// The two sentences described in the module documentation, with samples of `precision`.
fn sentence_data(precision: Precision) -> Value {
  let word = ["content", "FFD", "rawEEG", "rawET"];
  // Rows 2..5 of sentence 0's 8-row buffer: L2 stores them as a view, not again.
  let buffer = numeric(EEG_CHANNELS, eeg_rows(0..8, 0.0), precision);
  let slice = numeric(EEG_CHANNELS, eeg_rows(2..5, 0.0), precision);

  let s0_words = structure(
    &word,
    vec![vec![
      text("Hello", precision),
      scalar(180.0),
      cell(vec![slice, scalar(f64::NAN)]),
      cell(vec![gaze(3, 1000.0, precision), gaze(2, 1010.0, precision)]),
    ]],
  );

  let s1_words = structure(
    &word,
    vec![vec![
      text("again", precision),
      scalar(220.0),
      cell(vec![numeric(EEG_CHANNELS, eeg_rows(0..4, -50.0), precision)]),
      cell(vec![gaze(4, 2000.0, precision)]),
    ]],
  );

  structure(
    &["content", "rawData", "word"],
    vec![
      vec![text("Hello there.", precision), buffer, s0_words],
      vec![text("Hello again.", precision), scalar(f64::NAN), s1_words],
    ],
  )
}

/// A results file of `corpus` holding [`sentence_data`], in the corpus's own format.
fn results_file(corpus: &Corpus) -> Result<Vec<u8>> {
  let sentences = sentence_data(corpus.precision);
  let variables = [("sentenceData", &sentences)];

  Ok(match corpus.precision {
    Precision::Single => {
      the_adapter::mat::testing::write_mat(&variables, the_adapter::mat::testing::WriteOptions::default())?
    }
    Precision::Double => {
      the_adapter::mat73::testing::write_mat73(&variables, the_adapter::mat73::testing::WriteOptions::default())?
    }
  })
}

/// The corpus `--dataset` names (`zuco1` when absent), or `None` when `--help` asks for the usage.
fn parse_arguments() -> Result<Option<&'static Corpus>> {
  let mut dataset = zuco1::DATASET.to_owned();
  let mut args = std::env::args().skip(1);

  while let Some(arg) = args.next() {
    match arg.as_str() {
      "-h" | "--help" => return Ok(None),
      "--dataset" => dataset = args.next().context("--dataset needs a value")?,
      other => bail!("unknown argument {other:?}\n{USAGE}"),
    }
  }

  match CORPORA.into_iter().find(|c| c.dataset == dataset) {
    Some(corpus) => Ok(Some(corpus)),
    None => bail!("--dataset must be zuco1 or zuco2, not {dataset:?}"),
  }
}

/// Writes, builds and reads back one synthetic results file of `corpus`.
fn walk(corpus: &'static Corpus) -> Result<()> {
  let tmp = the_store::workspace_res()?
    .context("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let work = tempfile::tempdir_in(&tmp)?;
  let source = work.path().join(corpus.dataset);
  fs::create_dir_all(&source)?;

  let name = format!(
    "results{}_NR.mat",
    if corpus.dataset == zuco1::DATASET { "ZAB" } else { "YAC" }
  );

  let bytes = results_file(corpus)?;
  fs::write(source.join(&name), &bytes)?;
  println!("{}: wrote {name} ({} bytes)", corpus.dataset, bytes.len());

  // Parse into L2, check nothing (no reference digests here), lower into THE-IR, index and pin.
  let store = Store::open(work.path().join("store"))?;
  let summary = the_ingest::build(&store, corpus, &source, &Options::default())?;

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
    "L2 ({:?} samples): {} sentences ({} with EEG), {} words, {} values; fixation EEG by kind {:?}",
    corpus.precision, report.sentences, report.sentences_with_raw, report.words, report.values, report.segments.eeg
  );

  // The recording: every event, with the samples its extents point at.
  let (_, dataset) = the_ingest::pinned_dataset(&store, corpus.dataset)?.context("the build pinned the dataset")?;
  let entry = &dataset.index().recordings[0];
  let recording = dataset.recording(&store, entry)?;
  let streams: Vec<&str> = recording.streams().iter().map(|s| s.meta.name.as_str()).collect();
  println!("recording {}: streams {streams:?}", recording.meta().provenance.source);

  // One pass over the extents groups them by event row, instead of a scan of every extent per event.
  let events = recording.events()?;
  let mut by_event: Vec<Vec<&[i64; extent::WIDTH]>> = vec![Vec::new(); events.len()];

  for x in recording.extents()? {
    let row = usize::try_from(x[extent::EVENT])
      .ok()
      .and_then(|row| by_event.get_mut(row));

    row
      .context("an extent of an event the recording does not have")?
      .push(x);
  }

  for (row, (e, extents)) in events.iter().zip(&by_event).enumerate() {
    let kind = EventKind::from_code(e[event::KIND]).context("a known event kind")?;

    let described: Vec<String> = extents
      .iter()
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
      described.join(", ")
    );
  }

  for omission in &recording.meta().provenance.omissions {
    println!("  left out: {} {}", omission.count, omission.what);
  }

  Ok(())
}

fn main() -> Result<()> {
  let Some(corpus) = parse_arguments()? else {
    println!("{USAGE}");
    return Ok(());
  };

  walk(corpus)
}
