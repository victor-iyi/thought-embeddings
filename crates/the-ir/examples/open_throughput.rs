//! Times what opening a recording costs, stage by stage, on synthetic recordings of chosen sizes.
//!
//! `cargo run --release -p the-ir --example open_throughput -- [events ...]`
//!
//! A benchmark, not a lesson: it shows where the time of `Recording::open` goes and how it grows with a recording.
//! With no arguments it times four sizes, from 1,000 to 1,000,000 events.
//!
//! For each size it writes one recording under the workspace's `res/tmp` (removed on exit) and prints the best of
//! several runs of each stage. Each recording has `events` trials, each with one extent of one row, and a tenth as
//! many distinct labels, so every table grows with the size. Set `RAYON_NUM_THREADS=1` to see the same work on one
//! core.

use std::path::Path;
use std::time::{Duration, Instant};

use the_ir::layout::{self, EVENT_TEXTS, EVENTS, EXTENTS, TEXT_BYTES, TEXT_UNITS};
use the_ir::{
  Channel, ChannelKind, DatasetBuilder, Event, EventKind, Level, Montage, Provenance, Recording, RecordingId,
  RecordingMeta, RecordingWriter, SignalForm, StreamKind, TextTable, Unit,
};
use the_store::{Key, Npy};

/// Sizes timed when none is given, each ten times the one before.
const DEFAULT_EVENTS: [usize; 4] = [1_000, 10_000, 100_000, 1_000_000];

/// Runs of each stage; the fastest is reported, since the others only add the machine's noise.
const RUNS: usize = 7;

/// Times each stage of an open for every size given, or for [`DEFAULT_EVENTS`].
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let sizes = std::env::args()
    .skip(1)
    .map(|text| text.parse())
    .collect::<Result<Vec<usize>, _>>()?;

  let sizes = if sizes.is_empty() {
    DEFAULT_EVENTS.to_vec()
  } else {
    sizes
  };

  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  println!(
    "threads: {}; best of {RUNS} runs, in microseconds\n",
    rayon::current_num_threads()
  );

  println!(
    "{:>9} {:>8} | {:>9} {:>9} {:>9} {:>10} | {:>10} {:>9} | {:>9}",
    "events", "texts", "json", "maps", "texts", "open", "row checks", "ns/event", "scan"
  );

  for events in sizes {
    // 1. Write one recording of this size.
    let dir = tempfile::tempdir_in(&tmp)?;
    write(dir.path(), events)?;

    // 2. Time the stages of an open one by one: the description, the maps, the texts.
    let json = best(|| RecordingMeta::read(dir.path()))?;

    let tables = [
      layout::part_path("eeg", 0),
      layout::spans_path("eeg"),
      EVENTS.to_owned(),
      EVENT_TEXTS.to_owned(),
      EXTENTS.to_owned(),
      TEXT_UNITS.to_owned(),
      TEXT_BYTES.to_owned(),
    ];

    let maps = best(|| {
      tables
        .iter()
        .map(|table| Npy::open(dir.path().join(table)))
        .collect::<Result<Vec<_>, _>>()
    })?;

    let texts = best(|| TextTable::read(dir.path()))?;

    // 3. Time the whole open. What it does besides the three stages above is the check of every span, event and
    //    extent row.
    let open = best(|| Recording::open(dir.path()))?;
    let checks = open.saturating_sub(json + maps + texts);

    #[expect(clippy::cast_precision_loss, reason = "an event count for display")]
    let per_event = checks.as_secs_f64() * 1e9 / events as f64;

    // 4. Time the scan a dataset index makes of the opened recording.
    let recording = Recording::open(dir.path())?;
    let scan = best(|| DatasetBuilder::scan(Key::from_bytes([0; 32]), &recording))?;

    println!(
      "{events:>9} {:>8} | {:>9.1} {:>9.1} {:>9.1} {:>10.1} | {:>10.1} {per_event:>9.1} | {:>9.1}",
      recording.texts().len(),
      micros(json),
      micros(maps),
      micros(texts),
      micros(open),
      micros(checks),
      micros(scan),
    );
  }

  Ok(())
}

/// Writes a recording of `events` trials into `dir`.
///
/// Each trial covers one row of a one-channel stream, and the labels cycle through `events / 10` distinct texts.
fn write(dir: &Path, events: usize) -> Result<(), Box<dyn std::error::Error>> {
  let id = RecordingId::new("throughput", "S01", "trials");
  let provenance = Provenance::new("the_ir::examples::open_throughput", 1, "synthetic");
  let mut writer = RecordingWriter::create(dir, id, SignalForm::Continuous, provenance, vec![])?;

  let montage = Montage::new(
    "one electrode",
    vec![Channel::new("Cz", ChannelKind::Eeg, Unit::Microvolt)],
  );

  let eeg = writer.add_stream("eeg", StreamKind::Neural, 250.0, "declared by the example", montage)?;
  let span = writer.append_span(eeg, &vec![0.0; events], Some(0))?;

  let labels = (0..(events / 10).max(1))
    .map(|n| writer.text(Level::Label, &format!("label {n}")))
    .collect::<Result<Vec<_>, _>>()?;

  for row in 0..events {
    let trial = writer.add_event(Event {
      text: Some(labels[row % labels.len()]),
      ..Event::new(EventKind::Trial)
    })?;

    writer.add_extent(trial, eeg, span, row as u64, 1)?;
  }

  writer.finish()?;

  Ok(())
}

/// The fastest of [`RUNS`] runs of `stage`.
fn best<T, E>(mut stage: impl FnMut() -> Result<T, E>) -> Result<Duration, E> {
  let mut fastest = Duration::MAX;

  for _ in 0..RUNS {
    let started = Instant::now();
    let made = stage()?;
    fastest = fastest.min(started.elapsed());

    drop(made);
  }

  Ok(fastest)
}

/// `duration` in microseconds, for display.
fn micros(duration: Duration) -> f64 {
  duration.as_secs_f64() * 1e6
}
