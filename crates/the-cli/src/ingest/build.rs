//! `the ingest build`: runs the engine for one dataset and prints what it did, the dataset index and the omissions.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;

use color_eyre::eyre::Result;
use rayon::prelude::*;
use serde::Serialize;
use the::data;
use the::ingest::{Adapter, BuildSummary, FetchSummary, IngestError, Options, UnitOutcome, source_pin};
use the::ir::{DatasetIndex, RecordingMeta};
use the::store::{Key, Outcome, Store};

use super::fetch::FetchReport;
use super::index::print_index;
use crate::ir::recording_meta;
use crate::output::emit;

/// What a build did, as `--json` prints it.
#[derive(Debug, Serialize)]
pub(crate) struct BuildReport<'a> {
  /// The dataset id.
  dataset: &'a str,
  /// The dataset index artifact, pinned for the dataset.
  key: Key,
  /// How the dataset index was obtained.
  outcome: Outcome,
  /// The source index artifact.
  source: Key,
  /// Whether every unit, recording and index was already in the store.
  nothing_done: bool,
  /// Units parsed by this run.
  parsed: usize,
  /// Recordings lowered by this run.
  lowered: usize,
  /// Parses and lowerings this run did and then threw away, because another run published the same artifact first.
  raced: usize,
  /// Staging entries of interrupted runs removed at the start.
  swept: usize,
  /// Wall time of the whole build, in seconds.
  seconds: f64,
  /// What `--fetch` downloaded first; `null` without it.
  fetch: Option<FetchReport<'a>>,
  /// Every unit, sorted by name.
  units: Vec<UnitReport<'a>>,
  /// The dataset index.
  index: &'a DatasetIndex,
  /// Capabilities the registry expects of the dataset that the lowered data does not give.
  unmet: &'a [String],
}

/// One unit of a [`BuildReport`].
#[derive(Debug, Serialize)]
struct UnitReport<'a> {
  /// The unit's name.
  name: &'a str,
  /// How the native artifact was obtained; `null` when the adapter has no native parse.
  native: Option<Outcome>,
  /// The THE-IR recording artifact.
  recording: Key,
  /// How the recording was obtained.
  lowered: Outcome,
  /// Wall time per stage.
  seconds: StageSeconds,
}

/// A unit's wall time per stage, in seconds.
#[derive(Debug, Serialize)]
struct StageSeconds {
  /// The native parse.
  native: f64,
  /// The lowering to THE-IR.
  lower: f64,
}

impl<'a> BuildReport<'a> {
  /// The report of `summary`, borrowing its names and its index.
  ///
  /// `fetched` is what `--fetch` downloaded before the build, if it was given. `unmet` lists the capabilities the
  /// registry expects that the index lacks.
  pub(crate) fn new(summary: &'a BuildSummary, fetched: Option<&'a FetchSummary>, unmet: &'a [String]) -> Self {
    let unit = |unit: &'a UnitOutcome| UnitReport {
      name: &unit.name,
      native: unit.native,
      recording: unit.recording,
      lowered: unit.lowered,
      seconds: StageSeconds {
        native: unit.times.native.as_secs_f64(),
        lower: unit.times.lower.as_secs_f64(),
      },
    };

    Self {
      dataset: &summary.dataset,
      key: summary.key,
      outcome: summary.outcome,
      source: summary.source_key,
      nothing_done: summary.nothing_done(),
      parsed: summary.parsed(),
      lowered: summary.lowered(),
      raced: summary.raced(),
      swept: summary.swept,
      seconds: summary.elapsed.as_secs_f64(),
      fetch: fetched.map(FetchReport::new),
      units: summary.units.iter().map(unit).collect(),
      index: &summary.index,
      unmet,
    }
  }
}

/// Builds a dataset into the store and prints what was done, as [`report`] does.
///
/// # Errors
///
/// Whatever [`the::ingest::build`] returns (a missing source folder, a malformed unit, an I/O error, cancellation),
/// and what [`report`] returns.
pub(super) fn build(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  json: bool,
) -> Result<ExitCode> {
  let summary = the::ingest::build(store, adapter, root, options)?;

  report(store, &summary, None, json)
}

/// Prints what a build did.
///
/// The text shows the summary and the dataset index. When something was lowered, it also shows the omissions summed
/// over recordings. It warns when the registry expects capabilities the lowered data does not give.
///
/// With `json`, a [`BuildReport`] is printed instead: the summary, every unit and the index. It holds `fetched`, what
/// `--fetch` downloaded first, under `"fetch"`.
///
/// # Errors
///
/// [`IngestError`] if the registry cannot be read or a recording's description cannot be read while omissions are
/// summed, or the JSON report's write failure.
pub(crate) fn report(
  store: &Store,
  summary: &BuildSummary,
  fetched: Option<&FetchSummary>,
  json: bool,
) -> Result<ExitCode> {
  let unmet = data::registry::unmet(&summary.dataset, summary.capabilities())?;

  if json {
    emit(&BuildReport::new(summary, fetched, &unmet))?;

    return Ok(ExitCode::SUCCESS);
  }

  if !unmet.is_empty() {
    tracing::warn!(
      dataset = summary.dataset,
      unmet = unmet.join(", "),
      "datasets/registry.toml expects capabilities the lowered data does not give; update the registry or the adapter"
    );
  }

  let n = summary.units.len();

  if summary.nothing_done() {
    println!(
      "{}: every unit, recording and index was already in the store; nothing to do ({:.2} s)",
      summary.dataset,
      summary.elapsed.as_secs_f64()
    );
  } else {
    let times = summary.times();

    println!(
      "{}: {n} units; {} parsed now, {} recordings lowered now, the rest already in the store; index {:?} ({:.1} s \
       wall)",
      summary.dataset,
      summary.parsed(),
      summary.lowered(),
      summary.outcome,
      summary.elapsed.as_secs_f64()
    );

    println!(
      "summed over units: native {:.1} s, lower {:.1} s",
      times.native.as_secs_f64(),
      times.lower.as_secs_f64()
    );
  }

  if let Some(line) = raced_line(summary.raced()) {
    println!("{line}");
  }

  if summary.swept > 0 {
    println!("removed {} staging entries left by an interrupted run", summary.swept);
  }

  println!(
    "source index {}, pinned as `{}`",
    summary.source_key,
    source_pin(&summary.dataset)
  );

  print_index(summary.key, &summary.index);

  // Shown when this run lowered something, not on a rerun that did nothing.
  if !summary.nothing_done() {
    print_omissions(store, &summary.index)?;
  }

  Ok(ExitCode::SUCCESS)
}

/// The line a build prints when it did work twice: `raced` parses and lowerings whose artifact another run had
/// published by the time they finished. `None` for a build that raced with no one.
pub(super) fn raced_line(raced: usize) -> Option<String> {
  (raced > 0)
    .then(|| format!("{raced} parses or lowerings were done twice: another run published the same artifacts first"))
}

// The build has just checked every recording, and the index it returned names them all, so only each recording's
// description is read: one small JSON file, not the tables, and not the dataset's merged texts.
/// Prints the omissions summed over recordings, by what is omitted, and every recording's provenance notes.
///
/// `index` is the dataset index the build returned.
///
/// # Errors
///
/// [`IngestError`] if a recording is gone from the store or its description cannot be read.
fn print_omissions(store: &Store, index: &DatasetIndex) -> Result<(), IngestError> {
  // One small file per recording, on every core; collected in index order, so the notes print in that order.
  let described = index
    .recordings
    .par_iter()
    .map(|entry| recording_meta(store, entry))
    .collect::<Result<Vec<_>, _>>()?;

  let (totals, notes) = omissions(&described);

  if !totals.is_empty() {
    println!("  omitted (kept in the native artifact), summed over recordings:");

    for (what, count) in totals {
      println!("    {count:>9}  {what}");
    }
  }

  if !notes.is_empty() {
    println!("  notes:");

    for note in notes {
      println!("    {note}");
    }
  }

  Ok(())
}

/// What `recordings` leave out, and what their provenance notes say.
///
/// The omissions are summed by what is omitted, and sorted by that text. Every note is prefixed with its recording's
/// subject and task; the notes keep the order of `recordings`.
fn omissions(recordings: &[RecordingMeta]) -> (BTreeMap<&str, u64>, Vec<String>) {
  let mut totals = BTreeMap::<&str, u64>::new();
  let mut notes = Vec::new();

  for meta in recordings {
    for omission in &meta.provenance.omissions {
      *totals.entry(omission.what.as_str()).or_default() += omission.count;
    }

    for note in &meta.provenance.notes {
      notes.push(format!("{} {}: {note}", meta.id.subject, meta.id.task));
    }
  }

  (totals, notes)
}

#[cfg(test)]
mod tests {
  use the::ir::{IR_VERSION, Omission, Provenance, RecordingCounts, RecordingId, SignalForm};

  use super::*;

  /// A recording's description holding only what [`omissions`] reads: who it is, and what its provenance says.
  fn described(subject: &str, omitted: &[(&str, u64)], notes: &[&str]) -> RecordingMeta {
    RecordingMeta {
      ir_version: IR_VERSION,
      id: RecordingId {
        dataset: the::ir::DatasetId::from_static("demo"),
        subject: the::ir::SubjectId::new(subject),
        session: None,
        task: the::ir::TaskId::new("read"),
        run: None,
        aggregate: false,
      },
      form: SignalForm::Continuous,
      streams: vec![],
      features: vec![],
      counts: RecordingCounts::default(),
      provenance: Provenance {
        adapter: "demo".to_owned(),
        adapter_version: 1,
        source: format!("{subject}.mat"),
        omissions: omitted
          .iter()
          .map(|&(what, count)| Omission {
            count,
            what: what.to_owned(),
          })
          .collect(),
        notes: notes.iter().map(|&note| note.to_owned()).collect(),
      },
    }
  }

  #[test]
  fn omissions_are_summed_by_what_is_omitted_and_notes_keep_the_recordings_order() {
    let recordings = [
      described("S2", &[("raw gaze", 3), ("empty cells", 1)], &["second"]),
      described("S1", &[("raw gaze", 4)], &["first", "also first"]),
      described("S3", &[], &[]),
    ];

    let (totals, notes) = omissions(&recordings);

    assert_eq!(
      totals.into_iter().collect::<Vec<_>>(),
      [("empty cells", 1), ("raw gaze", 7)]
    );

    assert_eq!(notes, ["S2 read: second", "S1 read: first", "S1 read: also first"]);
  }
}
