//! `band/long` and `band/long/half`: band power over one continuous span far longer than a block of the transform,
//! and over one half as long. The span is read and transformed a bounded block at a time, so what an iteration holds
//! on the heap does not grow with the span: the two rows' peak heaps say whether it does.
//!
//! The dataset is one subject's recording of one span, with a trial of half a second every second; it is written in
//! a store of its own, so the reading dataset of the other benchmarks is not touched.

use std::time::Duration;

use the::ir::{
  DatasetBuilder, Event, EventKind, Level, Recording, RecordingId, RecordingWriter, SignalForm, StreamKind, dataset_pin,
};
use the::store::{Determinism, GcOptions, Outcome, Producer, Recipe};
use the::view::{Bands, Epoch, Signal, View};

use crate::error::{BenchError, check};
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::signal::signal;
use crate::suites::synthetic::{self, provenance, subject_name};

/// The dataset's id.
const DATASET: &str = "bench-long";

/// The name of the recording's one stream.
const STREAM: &str = "eeg";

/// Samples per second of the stream.
const RATE_HZ: f64 = 1000.0;

/// Rows from one trial's start to the next.
const TRIAL_STEP: usize = 1000;

/// Rows of each trial.
const TRIAL_ROWS: usize = 500;

/// The span's rows and channels: about 17 minutes of 16 channels, sixteen blocks of the transform.
const FULL: (usize, usize) = (1 << 20, 16);

/// The quick run's span: four blocks of the transform, so it and its half are still cut, of 4 channels.
const QUICK: (usize, usize) = (1 << 18, 4);

/// Each benchmark, with how many times shorter its span is than the full one.
const SPANS: [(&str, usize); 2] = [("band/long", 1), ("band/long/half", 2)];

/// The producer of every artifact this benchmark publishes itself.
fn producer() -> Producer {
  the::store::producer!("the-bench/view-long", 1)
}

/// Writes the recording of one span of `rows` rows of `channels` channels into a fresh store, then indexes and pins
/// the dataset.
fn write(scratch: &Scratch, (rows, channels): (usize, usize)) -> Result<ScratchStore, BenchError> {
  let store = scratch.store()?;
  let recipe = Recipe::new("bench.recording", producer()).params(&(rows, channels))?;

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let id = RecordingId {
      dataset: const { the::ir::DatasetId::from_static(DATASET) },
      subject: the::ir::SubjectId::new(subject_name(0)),
      session: None,
      task: the::ir::TaskId::new("cued"),
      run: None,
      aggregate: false,
    };

    let mut writer = RecordingWriter::create(dir, id, SignalForm::Continuous, provenance(), vec![])?;
    let eeg = writer.add_stream(
      STREAM,
      StreamKind::Neural,
      RATE_HZ,
      "set by the benchmark",
      synthetic::cap(channels),
    )?;
    let span = writer.append_span(eeg, &signal(rows * channels, 0), Some(0))?;

    for trial in 0..rows / TRIAL_STEP {
      let label = writer.text(Level::Label, "cue")?;
      let event = writer.add_event(Event {
        text: Some(label),
        ..Event::new(EventKind::Trial)
      })?;

      writer.add_extent(event, eeg, span, (trial * TRIAL_STEP) as u64, TRIAL_ROWS as u64)?;
    }

    Ok(writer.finish()?.1)
  })?;

  let recording = Recording::open(&artifact.dir)?;
  let mut builder = DatasetBuilder::new(synthetic::card(
    const { the::ir::DatasetId::from_static(DATASET) },
    "Benchmark long span",
  ));
  builder.add(artifact.key(), &recording)?;

  // Named as an input, so the pin on the index keeps the recording through a garbage collection.
  let index = Recipe::new("bench.dataset", producer()).input(artifact.key());

  let (indexed, _) = store.get_or_create_prehashed(&index, Determinism::Exact, |dir| {
    let (_, entries) = builder.finish(
      dir,
      false,
      "a synthetic recording: there is no source to verify against",
    )?;

    Ok(entries)
  })?;

  store.pin(
    &dataset_pin(&const { the::ir::DatasetId::from_static(DATASET) }),
    &indexed.key(),
  )?;

  Ok(store)
}

/// `band/long` and `band/long/half`: the classic bands of every trial over the one long span, and over one half as
/// long, computed from scratch.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let (full, channels) = suite.sized(FULL, QUICK);

  for (name, shorter) in SPANS {
    let rows = full / shorter;

    suite.bench(name, |b| {
      let store = write(b.scratch(), (rows, channels))?;

      b.throughput_bytes((rows * channels * 4) as u64);

      b.try_iter_with_setup(
        || {
          // No pin reaches a view, so this removes the band power of the iteration before, and keeps the dataset.
          store.gc(GcOptions {
            apply: true,
            min_age: Duration::ZERO,
            ..GcOptions::default()
          })?;

          let view = View::open(&store, DATASET)?;
          let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, STREAM))?, &Signal::default())?;

          Ok((view, frame))
        },
        |(view, frame)| {
          let power = frame.band_power(&Bands::classic())?;

          check(
            power.outcome() == Outcome::Created && power.rows().len() == rows / TRIAL_STEP,
            "every trial's band power is computed",
          )?;

          Ok((power, frame, view))
        },
      )
    })?;
  }

  Ok(())
}
