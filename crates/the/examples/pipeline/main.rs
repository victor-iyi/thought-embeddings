//! The whole data pipeline, end to end, through the `the` facade: how the workspace members work together.
//!
//! `cargo run -p the --example pipeline`
//!
//! It needs no data and takes no arguments. Everything is written into a temporary folder under the workspace's
//! `res/tmp`, removed on exit.
//!
//! A made-up dataset (four subjects reading sentences, two EEG channels) goes through every stage a real one does,
//! from its source files to the views a model trains on. Each stage prints what it made and how long it took:
//!
//! 1. `store`: open a content-addressed store (`the::store`); every later stage is an artifact in it.
//! 2. `source`: write the dataset's files, as `the ingest fetch` would leave them in its source folder.
//! 3. `adapter`: ask the adapter (`the::ingest::Adapter`, the only dataset-specific code) which units it sees.
//! 4. `build`: the engine (`the::ingest::build`) reads each source once, parses it natively into an NPY artifact,
//!    lowers that to a THE-IR recording (`the::ir`), indexes source and dataset, and pins both.
//! 5. `verify`: an independent reader's digests of the source are compared with the native parse's
//!    (`the::ingest::verify`), and the dataset index is republished as verified.
//! 6. `rebuild`: the same build again finds every artifact in the store and does nothing.
//! 7. `open`: the pinned dataset index is opened by name (`the::ingest::pinned_dataset`), as any reader starts.
//! 8. `read`: each recording's streams, spans, samples and sentence events are read back, copying nothing.
//! 9. `epochs`: a view (`the::view`) of the dataset gives one epoch per sentence, as rows of an index; an epoch's
//!    samples are the recording's own memory-mapped bytes.
//! 10. `masks`: which reading units have samples, and where the samples are NaN.
//! 11. `splits`: leave-one-subject-out folds, each with who trains, who validates and who is held out.
//!
//! Every view is a store artifact as well: asked for again, it is found, not built.
//!
//! # Reading order
//!
//! Read this file first. `main` runs three functions in turn (`ingest`, `read`, `views`), and they hold the eleven
//! stages. The helpers below them read a stage's result back and put it into words. Then:
//!
//! - `dataset.rs` is the adapter: the only dataset-specific code. A real dataset keeps it in its own module of
//!   `the-data`.
//! - `source.rs` writes the made-up files.
//!
//! # Where to go next
//!
//! - The `epochs`, `masks` and `splits` examples show each view in full.
//! - The smaller `csv_dataset` example of `the-ingest` is the template for an adapter without a native parse.
//! - The adapters in `the::data` are the real thing.

mod dataset;
mod source;

use std::error::Error;
use std::fmt::Display;
use std::fs;
use std::path::Path;
use std::time::Instant;

use the::ingest::{Adapter as _, BuildSummary, Options, ParityStatus, build, dataset_pin, pinned_dataset, verify};
use the::ir::layout::{event, event_text, extent, span};
use the::ir::{ContentId, Dataset, EventKind, StreamKind};
use the::store::Store;
use the::view::{Epoch, Epochs, Protocol, Role, Split, View};

use crate::dataset::{CHANNELS, DATASET, Demo};
use crate::source::{SUBJECTS, write_source};

/// Runs the eleven stages on a scratch folder under the workspace's `res/tmp`, removed when the example ends.
fn main() -> Result<(), Box<dyn Error>> {
  let work = the::view::testing::tempdir()?;

  // Stages 1 to 6: from the source files to a built, verified and pinned dataset.
  let store = ingest(work.path())?;

  // Stages 7 and 8: the pinned dataset, opened by name and read back.
  read(&store)?;

  // Stages 9 to 11: epochs, masks and splits, the views a model trains on.
  views(&store)
}

/// Stages 1 to 6: from the dataset's source files to a built, verified and pinned dataset in a new store.
///
/// Everything is written under `work`: the source files, the reference digests and the store.
///
/// # Errors
///
/// Any error writing the files, or as the store and the engine fail.
fn ingest(work: &Path) -> Result<Store, Box<dyn Error>> {
  let (root, references) = (work.join(DATASET), work.join("references"));
  let options = Options::default();

  let store = stage(1, "store", || {
    let store = Store::open(work.join("store"))?;
    let status = store.status()?;
    let said = format!("{} artifacts, {} pins in a new store", status.artifacts, status.pins);

    Ok((store, said))
  })?;

  stage(2, "source", || {
    fs::create_dir_all(&root)?;
    fs::create_dir_all(&references)?;

    let bytes = write_source(&root, &references)?;

    Ok((
      (),
      format!(
        "{} subjects, {bytes} bytes of .tsv, one reference digest each",
        SUBJECTS.len()
      ),
    ))
  })?;

  stage(3, "adapter", || {
    let mut units = Demo.discover(&root)?;
    units.sort_by(|a, b| a.name.cmp(&b.name));

    let listed: Vec<String> = units
      .iter()
      .map(|unit| format!("{} ({} B)", unit.name, unit.bytes))
      .collect();

    Ok(((), format!("{} discovers {}", Demo.id(), listed.join(", "))))
  })?;

  let first = stage(4, "build", || {
    let summary = build(&store, &Demo, &root, &options)?;
    let said = describe_build(&summary);

    Ok((summary, said))
  })?;

  for unit in &first.source.units {
    println!(
      "       {}: source {} B, BLAKE3 {:.16}..., native {:.16}..., summary {}",
      unit.name,
      unit.sources[0].bytes,
      unit.sources[0].blake3.to_hex(),
      unit.native.map_or_default(|key| key.to_hex()),
      unit.summary
    );
  }

  let pins: Vec<String> = store
    .pins()?
    .into_iter()
    .map(|(name, key)| format!("{name} -> {:.16}...", key.to_hex()))
    .collect();

  println!("       pins: {}", pins.join(", "));

  stage(5, "verify", || {
    let summary = verify(&store, &Demo, &references, &options)?;

    let units: Vec<String> = summary
      .units
      .iter()
      .map(|unit| match &unit.status {
        ParityStatus::Pass { patterns, .. } => format!("{} pass ({patterns} patterns)", unit.name),
        ParityStatus::Fail { mismatched, .. } => format!("{} FAIL ({mismatched} differ)", unit.name),
        ParityStatus::Unchecked => format!("{} unchecked", unit.name),
      })
      .collect();

    let said = format!(
      "{}; {} of {} failed",
      units.join(", "),
      summary.failed(),
      summary.checked()
    );

    Ok(((), said))
  })?;

  stage(6, "rebuild", || {
    let again = build(&store, &Demo, &root, &options)?;

    let said = format!(
      "nothing done: {}, {} parsed, {} lowered",
      again.nothing_done(),
      again.parsed(),
      again.lowered()
    );

    Ok(((), said))
  })?;

  Ok(store)
}

/// Stages 7 and 8: the pinned dataset opened by name and every recording read back, as any reader starts.
///
/// # Errors
///
/// As the store and THE-IR fail.
fn read(store: &Store) -> Result<(), Box<dyn Error>> {
  let dataset = stage(7, "open", || {
    let (key, dataset) = pinned_dataset(store, DATASET)?.ok_or("the build pinned the dataset index")?;
    let index = dataset.index();
    let capabilities: Vec<&str> = index.capabilities.iter().map(|capability| capability.name()).collect();

    let said = format!(
      "{} -> {:.16}...: subjects {:?}, verified: {} ({}), capabilities {}",
      dataset_pin(&const { the::ir::DatasetId::from_static(DATASET) }),
      key.to_hex(),
      index.subjects,
      index.verified,
      index.verification,
      capabilities.join(", ")
    );

    Ok((dataset, said))
  })?;

  let lines = stage(8, "read", || read_back(store, &dataset))?;

  for line in lines {
    println!("       {line}");
  }

  Ok(())
}

/// Stages 9 to 11: the views a model trains on, each made from the pinned dataset and kept in the store.
///
/// # Errors
///
/// As the store, THE-IR and the views fail.
fn views(store: &Store) -> Result<(), Box<dyn Error>> {
  // A view is one dataset, narrowed to the tasks a study uses if it asks; every view below is made from it.
  let view = View::open(store, DATASET)?;

  // The dataset says what its neural stream is called; nothing downstream of the adapter names it.
  let stream = view.stream(StreamKind::Neural)?;
  let sentence = Epoch::new(EventKind::Sentence, stream);

  let (epochs, lines) = stage(9, "epochs", || {
    let epochs = view.epochs(&sentence)?;
    let (lines, counts) = describe_epochs(&epochs)?;

    // The same spec again is the same artifact: found in the store, not built.
    let again = view.epochs(&sentence)?;

    let said = format!(
      "{counts}; {:?} now, {:?} when asked again",
      epochs.outcome(),
      again.outcome()
    );

    Ok(((epochs, lines), said))
  })?;

  for line in lines {
    println!("       {line}");
  }

  stage(10, "masks", || {
    // The NaN scan reads every sample once and is its own artifact, shared by every mask over the stream.
    let nan = view.nan(stream)?;
    let masks = view.masks(&epochs, EventKind::Sentence)?;
    let (mut units, mut with_samples, mut missing, mut elements) = (0, 0, 0, 0);

    for report in masks.reports() {
      units += report.units;
      with_samples += report.with_samples;
      missing += report.nan;
      elements += report.elements;
    }

    let said = format!(
      "{units} units, {with_samples} with samples; {missing} NaN among {elements} values (scan {:?}, masks {:?})",
      nan.outcome(),
      masks.outcome()
    );

    Ok(((), said))
  })?;

  let splits = stage(11, "splits", || {
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

    let said = format!(
      "leave one subject out: {} folds, {} skipped ({:?})",
      splits.folds().len(),
      splits.skipped().len(),
      splits.outcome()
    );

    Ok((splits, said))
  })?;

  for (number, fold) in splits.folds().iter().enumerate() {
    println!(
      "       fold {number}: held out {}, validating {}, training {}; units train {}, validation {}, test {}",
      fold.held_out,
      fold.validation.join(" and "),
      fold.train.join(", "),
      fold.units[Role::Train.index()],
      fold.units[Role::Validation.index()],
      fold.units[Role::Test.index()]
    );
  }

  Ok(())
}

/// Runs one stage, printing its number, name, wall time and one-line result.
///
/// # Errors
///
/// Whatever `work` returns.
fn stage<T, S: Display>(
  number: u8,
  name: &str,
  work: impl FnOnce() -> Result<(T, S), Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
  let started = Instant::now();
  let (value, said) = work()?;

  println!(
    "[{number:>2}] {name:<8} {:>8.2} ms  {said}",
    started.elapsed().as_secs_f64() * 1e3
  );

  Ok(value)
}

/// The build's one-line result: what ran, how long each stage took, what the index found.
fn describe_build(summary: &BuildSummary) -> String {
  let times = summary.times();

  format!(
    "{} parsed, {} lowered (over all units: parse {:.2} ms, lower {:.2} ms); {} texts, {} shared; verified: {}",
    summary.parsed(),
    summary.lowered(),
    times.native.as_secs_f64() * 1e3,
    times.lower.as_secs_f64() * 1e3,
    summary.index.texts.values().sum::<u64>(),
    summary.index.shared_texts,
    summary.index.verified,
  )
}

/// Reads every recording of `dataset` back: its EEG stream, each span's samples and each sentence event's extent.
///
/// Returns one line per stream, span and sentence, and the stage's one-line result.
///
/// # Errors
///
/// Any error opening a recording or reading its tables, or a recording without an `eeg` stream.
fn read_back(store: &Store, dataset: &Dataset) -> Result<(Vec<String>, String), Box<dyn Error>> {
  let mut lines = Vec::new();
  let (mut spans_read, mut samples_read) = (0, 0);

  for entry in &dataset.index().recordings {
    // Opening maps every table and checks its invariants once; the reads below copy nothing.
    let recording = dataset.recording(store, entry)?;
    let eeg = recording.stream_index("eeg").ok_or("an eeg stream")?;
    let stream = &recording.streams()[eeg].meta;

    lines.push(format!(
      "{}: stream {} at {} Hz, {} channels, {} rows in {} span(s)",
      entry.id.subject,
      stream.name,
      stream.rate_hz,
      stream.montage.channels.len(),
      stream.rows,
      stream.spans
    ));

    for (index, row) in recording.spans(eeg)?.iter().enumerate() {
      let samples = recording.span_samples(eeg, index)?;
      let first: Vec<String> = samples.iter().take(CHANNELS.len()).map(f32::to_string).collect();

      lines.push(format!(
        "  span {index}: rows {}..{}, first time step [{}]",
        row[span::START],
        row[span::START] + row[span::ROWS],
        first.join(", ")
      ));

      spans_read += 1;
      samples_read += samples.len();
    }

    // An event names its text by content id; the dataset's text table resolves it.
    let (events, texts) = (recording.events()?, recording.event_texts()?);

    for row in recording.extents()? {
      let event = usize::try_from(row[extent::EVENT])?;

      if events[event][event::KIND] != EventKind::Sentence.code() {
        continue;
      }

      let id = ContentId(texts[event][event_text::TEXT]);
      let (_, sentence) = dataset.texts().get(id).ok_or("the sentence's text")?;
      let samples = recording.extent_samples(row)?;

      lines.push(format!(
        "  sentence {sentence:?} ({:016x}): {} time steps x {} channels",
        id.0,
        samples.len() / CHANNELS.len(),
        CHANNELS.len()
      ));
    }
  }

  let said = format!(
    "{} recordings, {spans_read} spans, {samples_read} samples",
    dataset.index().recordings.len()
  );

  Ok((lines, said))
}

/// Checks that every sentence epoch's samples are THE-IR's own bytes, and describes each recording's epochs.
///
/// Returns one line per recording, and how many epochs and rows there are in all.
///
/// # Errors
///
/// Any error reading a recording's tables, or an epoch whose samples are not its sentence's extent in place.
fn describe_epochs(epochs: &Epochs) -> Result<(Vec<String>, String), Box<dyn Error>> {
  let mut lines = Vec::new();
  let mut rows = 0;

  for recording in epochs.recordings() {
    let ir = recording.recording();
    let report = recording.report();

    // An epoch is rows of an index; its samples are a slice of the recording's mapped part, the very slice the
    // sentence's extent names, so no sample was copied to make the view. The made-up recordings hold one extent per
    // sentence, in order, so epoch `i` is extent `i`.
    for (epoch, row) in ir.extents()?.iter().enumerate() {
      let (mapped, in_place) = (
        ir.extent_samples(row)?,
        recording.samples(&recording.segments_of(epoch)[0])?,
      );

      if !std::ptr::eq(mapped.as_ptr(), in_place.as_ptr()) || mapped.len() != in_place.len() {
        return Err(format!("{} epoch {epoch} is a copy of its samples", ir.meta().id.subject).into());
      }
    }

    lines.push(format!(
      "{}: {} epochs over {} rows, each its sentence's samples in place",
      ir.meta().id.subject,
      report.epochs,
      report.rows
    ));

    rows += report.rows;
  }

  Ok((lines, format!("{} sentence epochs, {rows} rows", epochs.len())))
}
