//! Every epoch view a pinned dataset's capabilities allow, built, timed, and checked against THE-IR.
//!
//! It opens the dataset pinned in the default store (`the ingest build --dataset <id>` made it) and reads only THE-IR,
//! so it names no dataset's format. For each anchor kind the dataset has neural samples for, it builds that kind's
//! extent epochs; for fixations also the `first`, `largest` and `concat` policies and a -100 to +700 ms onset window.
//! Each view is asked for twice; the first call's store outcome (`created` when this run built it, `hit` when an
//! earlier run did) and both times are logged with the counts. Then every extent epoch under the `all` policy is
//! checked to be exactly THE-IR's extent: the same bytes of the same memory map, not a copy.
//!
//! `cargo run --release -p the --example epochs -- --dataset zuco1`; `--help` lists every argument.

use std::collections::HashMap;
use std::error::Error;
use std::time::Instant;

use clap::builder::PossibleValuesParser;
use clap::{ArgAction, Parser};
use rayon::prelude::*;
use the::ir::layout::extent;
use the::ir::{Capability, EventKind};
use the::store::Store;
use the::telemetry::{self, Options, Verbosity};
use the::view::{Epoch, Epochs, Policy, View, Window, segment};

// The default filters show the workspace's own targets at info and dependencies at warn; an example's module path is
// its file name, so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event here.
const TARGET: &str = "the::example";

/// Builds, times and checks every epoch view a pinned dataset allows.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset: one with an adapter, built and pinned in the default store (`the ingest build --dataset <id>`).
  #[arg(long, default_value = the::data::DEFAULT, value_parser = PossibleValuesParser::new(the::data::IMPLEMENTED))]
  dataset: String,
  /// The stream the epochs read, by name.
  #[arg(long, default_value = "eeg")]
  stream: String,
  /// Skip the check against THE-IR's extents.
  #[arg(long)]
  no_check: bool,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
}

/// The specs to build: per anchor kind with neural samples, its extent epochs; fixations also by policy and window.
///
/// # Arguments
///
/// * `view` - the dataset's view.
/// * `stream` - the stream's name.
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
      specs.push(epoch.onset(-100_000_000, 700_000_000));
    }
  }

  specs
}

/// Checks every epoch of extent epochs under [`Policy::All`] against THE-IR's extents of its event in the stream: all
/// of them, in table order, each the same address and length in the same map. Returns how many segments were checked.
///
/// # Arguments
///
/// * `epochs` - extent epochs under [`Policy::All`].
///
/// # Errors
///
/// A message naming the first segment that differs, or as the IR fails.
fn check(epochs: &Epochs) -> Result<usize, Box<dyn Error + Send + Sync>> {
  let recordings = epochs.recordings();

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

fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = telemetry::init(Options {
    verbosity: Verbosity::from_flags(args.quiet, args.verbose),
    ..Options::default()
  })?;

  let store = Store::open(the::store::default_root()?)?;
  let view = View::open(&store, &args.dataset)?;
  tracing::info!(target: TARGET, dataset = %args.dataset, recordings = view.recordings().count(), "opened");

  for spec in specs(&view, &args.stream) {
    let started = Instant::now();
    let epochs = view.epochs(&spec)?;
    let cold = started.elapsed();
    let started = Instant::now();
    view.epochs(&spec)?;

    let warm = started.elapsed();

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
      first_ms = cold.as_millis(),
      again_ms = warm.as_millis(),
      "epochs"
    );

    if !args.no_check && spec.window == Window::Extent && spec.policy == Policy::All {
      let started = Instant::now();
      let checked = check(&epochs).map_err(|error| error as Box<dyn Error>)?;
      let ms = started.elapsed().as_millis();
      tracing::info!(target: TARGET, anchor = spec.anchor.name(), checked, ms, "every segment is its IR extent");
    }
  }

  Ok(())
}
