//! The one writer and reader of a held-out report (`train.report`): `report.json`, holding the run's record, each
//! gallery's scorecard by label with its key, the probes, the model fit and the notes, and nothing else.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, FileEntry, Key, write_file};

use crate::{ModelFit, ProbeResult, Scorecard, VerdictError};

/// The report's one file.
pub const REPORT: &str = "report.json";

/// A held-out evaluation of a finished run: what it scored, each gallery's card, the probes, and what could not be
/// computed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
  /// The run's key and the output hash of the record that was scored: what ties a report to one record.
  #[serde(with = "record")]
  pub record: (Key, Key),
  /// Each gallery's scorecard by label, with the `verdict.scorecard` artifact's key; written as `{ key, card }`.
  #[serde(with = "cards")]
  pub cards: BTreeMap<String, (Key, Scorecard)>,
  /// The probes: brain-free quantities regressed on the embeddings.
  pub probes: Vec<ProbeResult>,
  /// What the scored model was trained on.
  pub model_fit: ModelFit,
  /// The controls that could not run, and the text encoder's card.
  pub notes: ReportNotes,
}

/// What a report says beside its numbers: a missing control is a printed line, never a silence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportNotes {
  /// Each floor that could not be computed, with why (the signature floors without a piece-count tokeniser).
  pub floors_missing: Vec<String>,
  /// The gaze floor's state.
  pub gaze: GazeNote,
  /// The text encoder's card (name, revision, licence, parity); `null` when the run has no text encoder.
  pub parity: serde_json::Value,
  /// The fold's gallery-only readings (training subjects' readings of held-out stimuli), which each reader gallery
  /// holds among its candidates. Absent from the file when 0, so a report without any keeps its bytes.
  #[serde(default, skip_serializing_if = "is_zero")]
  pub gallery_only_readings: usize,
  /// Each reader gallery's label, when the fold has gallery-only readings, with the label its scoring without them
  /// goes under. That card is missing when no query keeps a positive without them, as none does when every other
  /// reading of a held-out stimulus is gallery-only.
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub without: BTreeMap<String, String>,
}

/// Whether `count` is 0: a count the report leaves out of its file.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes a reference"
)]
const fn is_zero(count: &usize) -> bool {
  *count == 0
}

/// Whether the cards carry the gaze floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GazeNote {
  /// Every card lists the gaze floor, fitted on the training readings.
  Floored,
  /// The frame's epochs carry no gaze (trials, sentence epochs): there is no gaze floor.
  NoGazeRoute,
  /// The epochs carry gaze, but the run's fit is not on a train split, so no gaze floor stands on the score's basis.
  FitNotOnTrain,
}

/// Writes `report` into `dir` as [`REPORT`] and returns the file's entry.
///
/// A card is written exactly as `serde_json` writes a [`Scorecard`], so [`read_report`] reads back what was written
/// and a rewrite is the same bytes.
///
/// # Errors
///
/// [`VerdictError::Json`] when the report does not serialise and [`VerdictError::Store`] when the file cannot be
/// written.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use std::collections::BTreeMap;
///
/// use the_store::{Determinism, Key, Recipe, Store, producer};
/// use the_verdict::ModelFit;
/// use the_verdict::artifacts::report::{GazeNote, Report, ReportNotes, read_report, write_report};
///
/// let root = the_view::testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// let report = Report {
///   record: (Key::from(blake3::hash(b"run")), Key::from(blake3::hash(b"record"))),
///   cards: BTreeMap::new(),
///   probes: Vec::new(),
///   model_fit: ModelFit::declared(["P02", "P03"]),
///   notes: ReportNotes {
///     floors_missing: Vec::new(),
///     gaze: GazeNote::NoGazeRoute,
///     parity: serde_json::Value::Null,
///     gallery_only_readings: 0,
///     without: BTreeMap::new(),
///   },
/// };
///
/// let recipe = Recipe::new("train.report", producer!("example", 1));
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(write_report(dir, &report)?))?;
///
/// assert_eq!(read_report(&artifact)?, report);
/// # Ok(())
/// # }
/// ```
pub fn write_report(dir: &Path, report: &Report) -> Result<Vec<FileEntry>, VerdictError> {
  let bytes = serde_json::to_vec(report).map_err(|source| VerdictError::Json {
    path: dir.join(REPORT),
    source,
  })?;

  Ok(vec![write_file(dir, REPORT, &bytes)?])
}

/// Reads the report [`write_report`] wrote into `artifact`.
///
/// # Errors
///
/// [`VerdictError::Io`] when the file cannot be read and [`VerdictError::Json`] when it is not a report.
pub fn read_report(artifact: &Artifact) -> Result<Report, VerdictError> {
  let path = artifact.path(REPORT)?;
  let bytes = std::fs::read(&path).map_err(|source| VerdictError::Io {
    path: path.clone(),
    source,
  })?;

  serde_json::from_slice(&bytes).map_err(|source| VerdictError::Json { path, source })
}

/// The record as `{ run, output }`.
mod record {
  use serde::{Deserialize, Deserializer, Serialize, Serializer};
  use the_store::Key;

  /// The record's two keys, named.
  #[derive(Serialize, Deserialize)]
  struct Record {
    /// The run's key.
    run: Key,
    /// The output hash of the record that was scored.
    output: Key,
  }

  /// Writes `(run, output)` as a [`Record`].
  pub(super) fn serialize<S: Serializer>(record: &(Key, Key), serializer: S) -> Result<S::Ok, S::Error> {
    Record {
      run: record.0,
      output: record.1,
    }
    .serialize(serializer)
  }

  /// Reads a [`Record`] as `(run, output)`.
  pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<(Key, Key), D::Error> {
    let Record { run, output } = Record::deserialize(deserializer)?;

    Ok((run, output))
  }
}

/// The cards as `{ label: { key, card } }`.
mod cards {
  use std::collections::BTreeMap;

  use serde::ser::SerializeMap;
  use serde::{Deserialize, Deserializer, Serialize, Serializer};
  use the_store::Key;

  use crate::Scorecard;

  /// One card as written, borrowed.
  #[derive(Serialize)]
  struct Written<'a> {
    /// The scorecard artifact's key.
    key: &'a Key,
    /// The card.
    card: &'a Scorecard,
  }

  /// One card as read.
  #[derive(Deserialize)]
  struct Read {
    /// The scorecard artifact's key.
    key: Key,
    /// The card.
    card: Scorecard,
  }

  /// Writes each `(key, card)` as a [`Written`] under its label.
  pub(super) fn serialize<S: Serializer>(
    cards: &BTreeMap<String, (Key, Scorecard)>,
    serializer: S,
  ) -> Result<S::Ok, S::Error> {
    let mut map = serializer.serialize_map(Some(cards.len()))?;

    for (label, (key, card)) in cards {
      map.serialize_entry(label, &Written { key, card })?;
    }

    map.end()
  }

  /// Reads each label's [`Read`] as `(key, card)`.
  pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
  ) -> Result<BTreeMap<String, (Key, Scorecard)>, D::Error> {
    let read = BTreeMap::<String, Read>::deserialize(deserializer)?;

    Ok(
      read
        .into_iter()
        .map(|(label, Read { key, card })| (label, (key, card)))
        .collect(),
    )
  }
}
