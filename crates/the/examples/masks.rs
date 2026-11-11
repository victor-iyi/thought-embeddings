//! A pinned dataset's masks, per recording: units, fixated, has samples, extents lying in another event's, and NaN.
//!
//! It opens the dataset pinned in the default store and reads only THE-IR, so it names no dataset's format. The
//! epochs are fixations if the dataset has neural samples for them, else trials; the units are words if it has word
//! events, else the anchors themselves. Per recording it logs the three masks' counts, kept apart; how many anchor
//! extents lie in another event's samples (excluded, or kept with `--keep`; the adapter's provenance notes are logged
//! beside them for comparison) and how many could not be judged; and NaN counts. `--feature NAME` adds how many units
//! have a value of that feature. Then the totals, the store outcomes and the times.
//!
//! `cargo run --release -p the --example masks -- --dataset zuco1 --feature TRT`; `--help` lists every argument.

use std::error::Error;
use std::time::Instant;

use clap::builder::PossibleValuesParser;
use clap::{ArgAction, Parser};
use the::ir::{Capability, EventKind, Recording};
use the::store::Store;
use the::telemetry::{self, Options, Verbosity};
use the::view::{Containment, Epoch, View, unit};

// The default filters show the workspace's own targets at info and dependencies at warn; an example's module path is
// its file name, so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event here.
const TARGET: &str = "the::example";

/// Logs a pinned dataset's masks per recording.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset: one with an adapter, built and pinned in the default store (`the ingest build --dataset <id>`).
  #[arg(long, default_value = the::data::DEFAULT, value_parser = PossibleValuesParser::new(the::data::IMPLEMENTED))]
  dataset: String,
  /// The stream the epochs read, by name.
  #[arg(long, default_value = "eeg")]
  stream: String,
  /// A feature the recordings declare: count the units with a value of it.
  #[arg(long)]
  feature: Option<String>,
  /// Keep anchor extents whose samples lie in another event's (flagged) rather than excluding them.
  #[arg(long)]
  keep: bool,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
}

/// How many of recording `position`'s units have a value (not NaN) of feature `name`.
///
/// # Arguments
///
/// * `ir` - the recording.
/// * `units` - the masks' selected units.
/// * `position` - the recording's position in the dataset index.
/// * `name` - a feature the recording declares.
///
/// # Errors
///
/// A message if the recording declares no such feature, or as the IR fails.
fn featured_units(
  ir: &Recording,
  units: &[&[i64; unit::WIDTH]],
  position: i64,
  name: &str,
) -> Result<usize, Box<dyn Error>> {
  let declared = &ir.meta().features;

  let column = declared
    .iter()
    .position(|spec| spec.name == name)
    .ok_or("no such feature")?;

  let values = ir.features()?.unwrap_or(&[]);

  Ok(
    units
      .iter()
      .filter(|u| u[unit::RECORDING] == position)
      .filter(|u| {
        let cell = usize::try_from(u[unit::EVENT]).unwrap_or(usize::MAX) * declared.len() + column;
        values.get(cell).is_some_and(|value| !value.is_nan())
      })
      .count(),
  )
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
  let index = view.dataset().index();

  let anchor = if index.has(Capability::NeuralFixation) {
    EventKind::Fixation
  } else {
    EventKind::Trial
  };

  let unit_kind = if index.has(Capability::EventsWord) {
    EventKind::Word
  } else {
    anchor
  };

  let started = Instant::now();

  let containment = if args.keep {
    Containment::Keep
  } else {
    Containment::Exclude
  };

  let epochs = view.epochs(&Epoch::new(anchor, args.stream.as_str()).containment(containment))?;
  let epochs_ms = started.elapsed().as_millis();
  let started = Instant::now();
  let runs = view.nan(&args.stream)?;
  let nan_ms = started.elapsed().as_millis();
  let started = Instant::now();
  let masks = view.masks(&epochs, unit_kind)?;
  let masks_ms = started.elapsed().as_millis();

  let units = masks.selected_units();
  let (mut total_units, mut fixated, mut with_samples, mut outside, mut featured) = (0, 0, 0, 0, 0);
  let mut unchecked = 0;
  let (mut nan, mut elements, mut with_nan, mut all_nan) = (0, 0, 0, 0);

  for ((recording, report), position) in epochs.recordings().iter().zip(masks.reports()).zip(0..) {
    let ir = recording.recording();
    let id = &ir.meta().id;

    let feature = args
      .feature
      .as_deref()
      .map(|name| featured_units(ir, &units, position, name))
      .transpose()?;

    let epochs_report = recording.report();

    tracing::info!(
      target: TARGET,
      recording = %format!("{}/{}", id.subject, id.task),
      units = report.units,
      fixated = ?report.fixated,
      with_samples = report.with_samples,
      feature = ?feature,
      outside = epochs_report.outside,
      unchecked = epochs_report.unchecked,
      epochs_with_nan = report.epochs_with_nan,
      epochs_all_nan = report.epochs_all_nan,
      nan = report.nan,
      "masks"
    );

    if epochs_report.outside > 0 {
      for note in &ir.meta().provenance.notes {
        tracing::info!(target: TARGET, recording = %format!("{}/{}", id.subject, id.task), %note, "provenance");
      }
    }

    total_units += report.units;
    fixated += report.fixated.unwrap_or(0);
    with_samples += report.with_samples;
    outside += epochs_report.outside;
    unchecked += epochs_report.unchecked;
    featured += feature.unwrap_or(0);
    (nan, elements) = (nan + report.nan, elements + report.elements);
    (with_nan, all_nan) = (with_nan + report.epochs_with_nan, all_nan + report.epochs_all_nan);
  }

  tracing::info!(
    target: TARGET,
    anchor = anchor.name(),
    unit = unit_kind.name(),
    units = total_units,
    fixated = ?masks.has_fixated().then_some(fixated),
    with_samples,
    featured = ?args.feature.as_ref().map(|_| featured),
    outside,
    unchecked,
    kept = args.keep,
    epochs = epochs.len(),
    epochs_with_nan = with_nan,
    epochs_all_nan = all_nan,
    nan,
    elements,
    epochs_outcome = ?epochs.outcome(),
    nan_outcome = ?runs.outcome(),
    masks_outcome = ?masks.outcome(),
    epochs_ms,
    nan_ms,
    masks_ms,
    "totals"
  );

  Ok(())
}
