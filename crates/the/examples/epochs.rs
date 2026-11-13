//! Every epoch view a dataset allows: built, timed, and checked against THE-IR.
//!
//! `cargo run -p the --example epochs`
//!
//! With no arguments it runs on a small synthetic reading dataset and needs no data. For a real dataset, built and
//! pinned in the workspace's store (`the ingest build --dataset <id>`), add `-- --dataset <id>` and build with
//! `--release`. `--help` lists every argument.
//!
//! An epoch view is a table of rows that say where each epoch's samples are. It copies no sample. The example reads
//! only THE-IR, so it names no dataset's format. What it does:
//!
//! 1. Opens a view of the dataset.
//! 2. Lists the specs to build. For each anchor kind the dataset has neural samples for, that is the kind's extent
//!    epochs. Fixations also get the `first`, `largest` and `concat` policies and a window from 100 ms before the
//!    onset to 700 ms after it.
//! 3. Asks for each view twice and logs both times. The first call builds the view (`created`), or finds it if an
//!    earlier run built it (`hit`). The second call always finds it.
//! 4. Logs how many anchors, epochs, segments and sample rows the view holds.
//! 5. Checks every extent epoch under the `all` policy against THE-IR: the same bytes of the same memory map, not a
//!    copy.

#[path = "common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::error::Error;
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;
use the::ir::layout::extent;
use the::ir::{Capability, EventKind, StreamKind};
use the::view::{Epoch, Epochs, Policy, View, Window, segment, testing};

use crate::common::{Common, TARGET};

/// Builds, times and checks every epoch view the dataset allows.
fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = args.common.telemetry()?;

  // 1. Open a view of the dataset. The synthetic one is sentences of words with fixations, EEG and gaze, read by two
  //    subjects, so every anchor kind and policy below has something to build.
  let opened = args.common.open("reading", testing::reading)?;
  let view = View::open(&opened.store, &opened.dataset)?;
  tracing::info!(target: TARGET, dataset = %opened.dataset, recordings = view.recordings().count(), "opened");

  // No stream is named here: the dataset says what its neural stream is called.
  let stream = match &args.stream {
    Some(name) => name.as_str(),
    None => view.stream(StreamKind::Neural)?,
  };

  // 2. The specs this dataset allows.
  for spec in specs(&view, stream) {
    // 3. Ask for the view twice: the first call builds or finds it, the second always finds it.
    let started = Instant::now();
    let epochs = view.epochs(&spec)?;
    let first = started.elapsed();

    let started = Instant::now();
    view.epochs(&spec)?;
    let again = started.elapsed();

    // 4. What the view holds, summed over its recordings.
    let (mut anchors, mut with_samples, mut segments, mut rows, mut refused) = (0, 0, 0, 0, 0);

    for recording in epochs.recordings() {
      let report = recording.report();

      anchors += report.anchors;
      with_samples += report.anchors_with_samples;
      segments += report.segments;
      rows += report.rows;
      refused += report.refused_window;
    }

    tracing::info!(
      target: TARGET,
      anchor = spec.anchor.name(),
      window = ?spec.window,
      policy = ?spec.policy,
      outcome = ?epochs.outcome(),
      anchors,
      with_samples,
      epochs = epochs.len(),
      segments,
      rows,
      refused,
      first_ms = first.as_millis(),
      again_ms = again.as_millis(),
      "epochs"
    );

    // 5. Extent epochs that keep every extent must be THE-IR's own bytes.
    if !args.no_check && spec.window == Window::Extent && spec.policy == Policy::All {
      let started = Instant::now();
      let checked = check(&epochs).map_err(|error| error as Box<dyn Error>)?;
      let ms = started.elapsed().as_millis();

      tracing::info!(target: TARGET, anchor = spec.anchor.name(), checked, ms, "every segment is its IR extent");
    }
  }

  Ok(())
}

/// Builds, times and checks every epoch view a dataset allows.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset and the log level.
  #[command(flatten)]
  common: Common,
  /// The stream the epochs read, by name [default: the dataset's one neural stream].
  #[arg(long)]
  stream: Option<String>,
  /// Skip the check against THE-IR's extents.
  #[arg(long)]
  no_check: bool,
}

/// The specs to build: per anchor kind with neural samples, its extent epochs; fixations also by policy and window.
fn specs(view: &View<'_>, stream: &str) -> Vec<Epoch> {
  let index = view.dataset().index();
  let mut specs = Vec::new();

  for (anchor, capability) in [
    (EventKind::Sentence, Capability::NeuralSentence),
    (EventKind::Fixation, Capability::NeuralFixation),
    (EventKind::WordOnset, Capability::NeuralWordOnset),
    (EventKind::Trial, Capability::NeuralTrial),
  ] {
    if !index.has(capability) {
      continue;
    }

    let epoch = Epoch::new(anchor, stream);
    specs.push(epoch.clone());

    if anchor == EventKind::Fixation {
      specs.extend([Policy::First, Policy::Largest, Policy::Concat].map(|policy| epoch.clone().policy(policy)));

      // A window around the onset, in nanoseconds: from 100 ms before it to 700 ms after it.
      specs.push(epoch.onset(-100_000_000, 700_000_000));
    }
  }

  specs
}

/// Checks every epoch of `epochs` against THE-IR's extents, and returns how many segments were checked.
///
/// `epochs` must be extent epochs under [`Policy::All`]. Each epoch must then hold every extent of its event in the
/// stream, in table order, each at the same address and of the same length in the same memory map.
///
/// # Errors
///
/// A message naming the first epoch that differs, or as the IR fails.
fn check(epochs: &Epochs) -> Result<usize, Box<dyn Error + Send + Sync>> {
  let recordings = epochs.recordings();

  // Recordings are checked on every core, and so are the epochs of each.
  let counts = recordings
    .par_iter()
    .map(|recording| -> Result<usize, Box<dyn Error + Send + Sync>> {
      let ir = recording.recording();
      let stream = i64::try_from(ir.stream_index(&epochs.spec().stream).ok_or("no stream")?)?;
      let mut by_event: HashMap<i64, Vec<&[i64; extent::WIDTH]>> = HashMap::new();

      for row in ir.extents()?.iter().filter(|row| row[extent::STREAM] == stream) {
        by_event.entry(row[extent::EVENT]).or_default().push(row);
      }

      // Each epoch (one anchor under `all`) holds exactly its event's extents, in table order, each in place.
      (0..recording.len())
        .into_par_iter()
        .try_for_each(|epoch| -> Result<(), Box<dyn Error + Send + Sync>> {
          let segments = recording.segments_of(epoch);

          let extents = by_event
            .get(&segments[0][segment::EVENT])
            .ok_or("a segment without an extent")?;

          let same = segments.len() == extents.len()
            && segments.iter().zip(extents).all(|(row, extent)| {
              let (got, expected) = (recording.samples(row), ir.extent_samples(extent));

              got.ok().zip(expected.ok()).is_some_and(|(got, expected)| {
                std::ptr::eq(got.as_ptr(), expected.as_ptr()) && got.len() == expected.len()
              })
            });

          if same {
            Ok(())
          } else {
            Err(
              format!(
                "{} epoch {epoch} is not its event's extents in order",
                ir.meta().id.subject
              )
              .into(),
            )
          }
        })?;

      Ok(recording.segments().len())
    });

  counts.sum()
}
