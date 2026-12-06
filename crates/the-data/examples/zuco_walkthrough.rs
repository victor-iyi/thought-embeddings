//! A synthetic ZuCo results file through the engine, one step at a time: written, built into L2 and THE-IR, read back
//! event by event, and checked. The file is small enough to read every number of.
//!
//! ```text
//! cargo run -p the-data --example zuco_walkthrough
//! cargo run -p the-data --example zuco_walkthrough -- --dataset zuco2
//! ```
//!
//! It needs no data. The test writers write the file in the corpus's own format: MAT v5 with `single` samples for
//! ZuCo 1.0 (the default), MAT v7.3 with `double` ones for ZuCo 2.0.
//!
//! The file holds two sentences:
//!
//! - Sentence 0 has an EEG buffer of 8 rows, and one word with two fixations. The first fixation's EEG is rows 2 to 4
//!   of the buffer. The second has no EEG, only a NaN placeholder.
//! - Sentence 1 has no EEG buffer (a NaN placeholder), and one word, fixated once. No buffer holds that fixation's
//!   EEG, so L2 stores it as an own segment.
//!
//! Every fixation has eye tracking at 500 Hz. Every step prints what it found and asserts it, so the program fails if
//! the adapter stops keeping a promise.

mod common;

use std::fs;

use anyhow::{Context, Result, bail};
use the_adapter::mat::Value;
use the_data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS};
use the_data::zuco::testing::{cell, nan, results_file, scalar, single, structure, text};
use the_data::zuco::{Corpus, L2File, checked};
use the_data::{zuco1, zuco2};
use the_ingest::Options;
use the_ir::layout::{event, extent};
use the_ir::{EventKind, Recording};
use the_store::{Cancel, Outcome, Store};

/// The usage line `--help` prints.
const USAGE: &str = "usage: zuco_walkthrough [--dataset zuco1|zuco2]  (synthetic; needs no data)";

/// The corpora this walkthrough can write a file for.
const CORPORA: [&Corpus; 2] = [&zuco1::ZUCO1, &zuco2::ZUCO2];

/// Writes, builds, reads back and checks one synthetic results file, in a scratch folder under `res/tmp`.
fn main() -> Result<()> {
  let Some(corpus) = parse_arguments()? else {
    println!("{USAGE}");

    return Ok(());
  };

  let work = tempfile::tempdir_in(the_store::scratch_root()?)?;

  // 1. Write the results file in the corpus's own format, into a source folder.
  let source = work.path().join(corpus.dataset.as_str());
  fs::create_dir_all(&source)?;

  let name = if corpus.dataset == zuco1::DATASET {
    "resultsZAB_NR.mat"
  } else {
    "resultsYAC_NR.mat"
  };

  let bytes = results_file(corpus, &sentence_data())?;
  fs::write(source.join(name), &bytes)?;

  println!(
    "1. wrote {name} as {} stores it ({} bytes)",
    corpus.dataset,
    bytes.len()
  );

  // 2. Build the folder. The engine parses the file into L2, lowers L2 into a THE-IR recording, and indexes and pins
  //    both. Each is a store artifact, so a second build finds them and does no work.
  let store = Store::open(work.path().join("store"))?;
  let built = the_ingest::build(&store, corpus, &source, &Options::default())?;
  assert_eq!((built.parsed(), built.lowered()), (1, 1));

  println!(
    "2. built: {} parsed, {} lowered; capabilities {:?}",
    built.parsed(),
    built.lowered(),
    built.index.capabilities
  );

  let again = the_ingest::build(&store, corpus, &source, &Options::default())?;
  assert!(again.nothing_done());

  println!("   built again: nothing to do, every artifact is in the store");

  // 3. Read the L2 artifact's report: what the parse kept, and where it found each fixation's EEG.
  let native = built.source.units[0].native.context("ZuCo has a native parse")?;
  let l2 = store.get(&native)?.context("the L2 artifact is in the store")?;
  let report = L2File::report(&l2.dir)?;
  let placed = &report.segments.eeg;
  assert_eq!((report.sentences, report.sentences_with_raw, report.words), (2, 1, 2));
  assert_eq!((placed["slice"], placed["own"], placed["other"]), (1, 1, 1));

  println!(
    "3. L2 ({:?} samples): {} sentences ({} with EEG), {} words, {} values; fixation EEG by kind {placed:?}",
    corpus.precision, report.sentences, report.sentences_with_raw, report.words, report.values
  );

  // 4. Open the recording the pinned dataset index lists.
  let (_, dataset) = the_ingest::pinned_dataset(&store, corpus.dataset)?.context("the build pinned the dataset")?;
  let recording = dataset.recording(&store, &dataset.index().recordings[0])?;
  let streams: Vec<&str> = recording.streams().iter().map(|s| s.meta.name.as_str()).collect();
  assert_eq!(streams, ["eeg", "gaze"]);

  println!(
    "4. recording of {}: streams {streams:?}",
    recording.meta().provenance.source
  );

  // 5. Read every event with the samples its extents point at. A fixation found in a sentence buffer is a view into
  //    that buffer's span; no sample is stored twice.
  let events = described(&recording, &streams)?;

  assert_eq!(
    events,
    [
      "Sentence 0: eeg 8 rows",
      "Word 0: no samples",
      "Fixation 0: eeg 3 rows, gaze 3 rows",
      "Fixation 1: gaze 2 rows",
      "Sentence 1: no samples",
      "Word 0: no samples",
      "Fixation 0: eeg 4 rows, gaze 4 rows",
    ]
  );

  println!("5. events, each with its ordinal and its extents:");

  for (row, event) in events.iter().enumerate() {
    println!("   {row} {event}");
  }

  // 6. Read what the lowering left out. Every omission is counted, with its reason: here the two NaN placeholders,
  //    and for a double-precision corpus the values rounded to the IR's `f32`.
  let omissions = &recording.meta().provenance.omissions;
  let left_out = |what: &str| omissions.iter().any(|o| o.count == 1 && o.what.starts_with(what));
  assert!(left_out("sentences whose rawData is not") && left_out("fixation EEG cells that are not"));

  println!("6. left out:");

  for omission in omissions {
    println!("   {} {}", omission.count, omission.what);
  }

  // 7. Check the recording against its L2, sample for sample. The verdict is kept in the store too.
  let artifact = store
    .get(&built.units[0].recording)?
    .context("the recording is in the store")?;

  let (tally, outcome) = checked(&store, &artifact, &l2, &Cancel::new())?;
  assert!(tally.passed() && outcome == Outcome::Created);
  // Three EEG blocks (8, 3 and 4 rows of 105 values) and three eye-tracking ones (3, 2 and 4 rows of 4).
  assert_eq!((tally.blocks, tally.values), (6, 15 * 105 + 9 * 4));

  println!(
    "7. the recording holds exactly L2's samples: {} blocks, {} values",
    tally.blocks, tally.values
  );

  Ok(())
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

  match CORPORA.into_iter().find(|c| c.dataset == dataset.as_str()) {
    Some(corpus) => Ok(Some(corpus)),
    None => bail!("--dataset must be zuco1 or zuco2, not {dataset:?}"),
  }
}

// The samples are written here as singles; `results_file` stores them as each corpus does (doubles for ZuCo 2.0).
/// The two sentences the module documentation describes.
fn sentence_data() -> Value {
  let word = ["content", "FFD", "rawEEG", "rawET"];
  // Rows 2 to 4 of sentence 0's 8-row buffer: L2 stores them as a view, not again.
  let (buffer, slice) = (eeg_rows(0..8, 0.0), eeg_rows(2..5, 0.0));

  let s0_words = structure(
    &word,
    vec![vec![
      text("Hello"),
      scalar(180.0),
      cell(vec![slice, nan()]),
      cell(vec![gaze(3, 1000.0), gaze(2, 1010.0)]),
    ]],
  );

  let s1_words = structure(
    &word,
    vec![vec![
      text("again"),
      scalar(220.0),
      cell(vec![eeg_rows(0..4, -50.0)]),
      cell(vec![gaze(4, 2000.0)]),
    ]],
  );

  structure(
    &["content", "rawData", "word"],
    vec![
      vec![text("Hello there."), buffer, s0_words],
      vec![text("Hello again."), nan(), s1_words],
    ],
  )
}

/// `rows` time-major EEG rows whose value at (row `t`, channel `c`) is `base + t + c / 1000`.
fn eeg_rows(rows: std::ops::Range<u16>, base: f32) -> Value {
  let data = rows
    .flat_map(|t| {
      (0..EEG_CHANNELS).map(move |c| base + f32::from(t) + f32::from(u16::try_from(c).unwrap_or(0)) / 1000.0)
    })
    .collect();

  single(EEG_CHANNELS, data)
}

/// Eye tracking of `rows` samples whose time column steps by 2 ms (a 500 Hz tracker).
fn gaze(rows: u16, start_ms: f32) -> Value {
  let data = (0..rows)
    .flat_map(|t| [start_ms + 2.0 * f32::from(t), 100.0, 200.0, 3.5])
    .collect();

  single(ET_CHANNELS, data)
}

// The extents are grouped by event in one pass first, so reading a recording costs its events plus its extents, not
// their product.
/// One line per event of `recording`, in table order: its kind, its ordinal, and the rows of each of its extents in
/// the stream (of `streams`, by index) the extent names.
fn described(recording: &Recording, streams: &[&str]) -> Result<Vec<String>> {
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

  let mut lines = Vec::with_capacity(events.len());

  for (e, extents) in events.iter().zip(&by_event) {
    let kind = EventKind::from_code(e[event::KIND]).context("a known event kind")?;
    let mut held = Vec::with_capacity(extents.len());

    for x in extents {
      let stream = usize::try_from(x[extent::STREAM])
        .ok()
        .and_then(|index| streams.get(index))
        .context("an extent of a stream the recording does not have")?;

      let width = if *stream == "eeg" { EEG_CHANNELS } else { ET_CHANNELS };
      held.push(format!("{stream} {} rows", recording.extent_samples(x)?.len() / width));
    }

    let samples = if held.is_empty() {
      "no samples".to_owned()
    } else {
      held.join(", ")
    };

    lines.push(format!("{kind:?} {}: {samples}", e[event::ORDINAL]));
  }

  Ok(lines)
}
