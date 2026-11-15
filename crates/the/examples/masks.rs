//! A dataset's masks, per recording: which units are fixated, which have samples, and where the samples are NaN.
//!
//! `cargo run -p the --example masks`
//!
//! With no arguments it runs on a small synthetic reading dataset and needs no data. Its words carry the feature
//! `fixations`, so `-- --feature fixations` shows the feature count too. For a real dataset, built and pinned in the
//! workspace's store (`the ingest build --dataset <id>`), add `-- --dataset <id>` and build with `--release`.
//! `--task NAME` narrows the view to the recordings of a task. `--help` lists every argument.
//!
//! Masks say which units (words, trials) have data, and which samples of each epoch are NaN. There are three, kept
//! apart: a unit is fixated, a unit has samples, and NaN per sample. The example reads only THE-IR, so it names no
//! dataset's format. What it does:
//!
//! 1. Opens a view of the dataset and chooses the kinds and the stream. The epochs are fixations if the dataset has
//!    neural samples for them, else trials. The units are words if it has word events, else the anchors themselves.
//!    The stream is the dataset's one neural stream, unless `--stream` names another.
//! 2. Builds three artifacts and times each: the epochs, the NaN scan of the stream, and the masks.
//! 3. Logs each recording's counts: its units, how many are fixated, how many have samples, and its NaN counts. It
//!    also logs how many anchor extents lie in another event's samples. Those are excluded, or kept and flagged with
//!    `--keep`; the adapter's provenance notes are logged beside them for comparison. `--feature NAME` adds how many
//!    units have a value of that feature.
//! 4. Logs the totals, the store outcomes and the times.

#[path = "common/mod.rs"]
mod common;

use std::error::Error;
use std::time::Instant;

use clap::Parser;
use the::ir::{Capability, DatasetIndex, EventKind, Recording, StreamKind};
use the::view::{Containment, Epoch, MaskReport, Masks, RecordingEpochs, View, testing, unit};

use crate::common::{Common, TARGET};

/// Builds a dataset's masks and logs them, recording by recording.
fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = args.common.telemetry()?;

  // 1. Open a view of the dataset and choose the kinds. The synthetic one has words fixated zero to three times, a
  //    feature per word, and one fixation whose EEG lies in another sentence's buffer: every mask below has something
  //    to say.
  let opened = args.common.open("reading", testing::reading)?;
  let view = View::open(&opened.store, &opened.dataset)?;

  let view = if args.task.is_empty() {
    view
  } else {
    view.tasks(&args.task.iter().map(String::as_str).collect::<Vec<_>>())?
  };

  let (anchor, unit_kind) = kinds(view.dataset().index());

  // No stream is named here: the dataset says what its neural stream is called.
  let stream = match &args.stream {
    Some(name) => name.as_str(),
    None => view.stream(StreamKind::Neural)?,
  };

  let containment = if args.keep {
    Containment::Keep
  } else {
    Containment::Exclude
  };

  // 2. Build the epochs, the NaN scan and the masks. Each is a store artifact: a second run finds all three.
  let started = Instant::now();
  let epochs = view.epochs(&Epoch::new(anchor, stream).containment(containment))?;
  let epochs_ms = started.elapsed().as_millis();

  let started = Instant::now();
  let runs = view.nan(stream)?;
  let nan_ms = started.elapsed().as_millis();

  let started = Instant::now();
  let masks = view.masks(&epochs, unit_kind)?;
  let masks_ms = started.elapsed().as_millis();

  // 3. Each recording's counts. A recording's units and its report are found by its position in the dataset index,
  //    which is not its place among the selected recordings once the view is narrowed.
  let (mut total_units, mut fixated, mut with_samples, mut outside, mut featured) = (0, 0, 0, 0, 0);
  let mut unchecked = 0;
  let (mut nan, mut elements, mut with_nan, mut all_nan) = (0, 0, 0, 0);

  for recording in &epochs.recordings() {
    let ir = recording.recording();
    let id = &ir.meta().id;
    let (own, report) = own(&masks, recording)?;

    let feature = args
      .feature
      .as_deref()
      .map(|name| featured_units(ir, own, name))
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

  // 4. The totals, how each artifact was obtained, and the times.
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

/// Logs a dataset's masks per recording.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset and the log level.
  #[command(flatten)]
  common: Common,
  /// The stream the epochs read, by name [default: the dataset's one neural stream].
  #[arg(long)]
  stream: Option<String>,
  /// Read only the recordings of this task; may be repeated [default: every task].
  #[arg(long)]
  task: Vec<String>,
  /// A feature the recordings declare: count the units with a value of it.
  #[arg(long)]
  feature: Option<String>,
  /// Keep anchor extents whose samples lie in another event's (flagged) rather than excluding them.
  #[arg(long)]
  keep: bool,
}

/// The anchor the epochs are of and the unit the masks are of, by what the dataset has.
///
/// The anchor is the fixation if the dataset has neural samples for fixations, else the trial. The unit is the word
/// if the dataset has word events, else the anchor itself.
#[must_use]
pub fn kinds(index: &DatasetIndex) -> (EventKind, EventKind) {
  let anchor = if index.has(Capability::NeuralFixation) {
    EventKind::Fixation
  } else {
    EventKind::Trial
  };

  let unit = if index.has(Capability::EventsWord) {
    EventKind::Word
  } else {
    anchor
  };

  (anchor, unit)
}

/// One recording's rows of the units table, and its report.
type Own<'m> = (&'m [[i64; unit::WIDTH]], &'m MaskReport);

/// One recording's units and its report, both found by the recording's position in the dataset index.
///
/// The units are a slice of the masks' table: nothing is copied.
///
/// # Errors
///
/// A message if `masks` were made over another dataset than `recording`'s epochs, so they hold no report for it.
pub fn own<'m>(masks: &'m Masks, recording: &RecordingEpochs<'_>) -> Result<Own<'m>, Box<dyn Error>> {
  let position = recording.position();

  let report = masks
    .report(position)
    .ok_or_else(|| format!("the masks hold no report for recording {position}"))?;

  Ok((masks.units_of(position), report))
}

/// How many of one recording's `units` have a value (not NaN) of the feature `name`.
///
/// `units` are the recording's own units.
///
/// # Errors
///
/// A message if the recording declares no such feature, or as the IR fails.
fn featured_units(ir: &Recording, units: &[[i64; unit::WIDTH]], name: &str) -> Result<usize, Box<dyn Error>> {
  let declared = &ir.meta().features;

  let column = declared
    .iter()
    .position(|spec| spec.name == name)
    .ok_or_else(|| format!("{} declares no feature {name:?}", ir.meta().id.subject))?;

  // The feature table holds one row per event and one column per declared feature, row after row.
  let values = ir.features()?.unwrap_or(&[]);

  Ok(
    units
      .iter()
      .filter(|u| {
        let cell = usize::try_from(u[unit::EVENT]).unwrap_or(usize::MAX) * declared.len() + column;
        values.get(cell).is_some_and(|value| !value.is_nan())
      })
      .count(),
  )
}
