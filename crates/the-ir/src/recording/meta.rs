//! A recording's description, as stored in its JSON file: identity, streams, features, counts and provenance.

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::rules::{check_features, check_stream_descriptions};
use crate::error::IrError;
use crate::json::read_json;
use crate::layout::{EventKind, IR_VERSION, RECORDING_JSON, SignalForm, StreamKind, event};
use crate::montage::Montage;
use crate::tables::PARALLEL_ROWS;
use crate::text::{Level, TextTable};

/// One stream's description: a sampled signal, its channels, and how its samples are laid out on disk.
///
/// It is stored in [`RECORDING_JSON`](crate::layout::RECORDING_JSON). A writer fills it in as spans are added; a
/// reader gets it from [`RecordingMeta::streams`].
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// // One 2-channel EEG span of 3 rows at 500 Hz, and one trial labelled "house" over its rows 1..3.
/// let recording = the_ir::testing::one_trial(dir.path())?;
/// let eeg = &recording.meta().streams[0];
/// assert_eq!((eeg.name.as_str(), eeg.rate_hz, eeg.montage.channels.len()), ("eeg", 500.0, 2));
/// assert_eq!((eeg.parts.as_slice(), eeg.rows, eeg.spans), (&[3][..], 3, 1));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamMeta {
  /// The stream's name, unique in the recording (`eeg`, `meg`, `gaze`); it names its folder.
  pub name: String,
  /// What it carries.
  pub kind: StreamKind,
  /// Samples per second; finite and positive.
  pub rate_hz: f64,
  /// Where the rate comes from: the source's header, its documentation, or a measurement on the data.
  pub rate_source: String,
  /// Its channels, one per sample column.
  pub montage: Montage,
  /// Rows of each part file ([`layout::part_path`](crate::layout::part_path)), in part order.
  pub parts: Vec<u64>,
  /// Sample rows covered by spans: the stream's usable samples, which may be fewer than the parts hold.
  pub rows: u64,
  /// The number of spans.
  pub spans: u64,
}

/// A per-event value the source provides: one column of [`FEATURES`](crate::layout::FEATURES).
///
/// Columns are stored in the order the features are declared.
///
/// # Examples
///
/// ```
/// use the_ir::{EventKind, FeatureSpec};
///
/// let total_reading_time = FeatureSpec {
///   name: "TRT".into(),
///   event: EventKind::Word,
///   unit: "ms".into(),
///   description: "total reading time".into(),
/// };
/// assert_eq!(serde_json::to_value(&total_reading_time).unwrap()["event"], "word");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureSpec {
  /// The column name, such as `TRT`.
  pub name: String,
  /// The kind of event that carries it; other events hold NaN.
  pub event: EventKind,
  /// Its unit, as the source states it.
  pub unit: String,
  /// What it measures.
  pub description: String,
}

/// Where a recording came from, and what of the source it does not hold.
///
/// # Examples
///
/// ```
/// use the_ir::{Omission, Provenance};
///
/// let provenance = Provenance {
///   omissions: vec![Omission { count: 12, what: "sentences without EEG, left in the source".into() }],
///   ..Provenance::new("the_data::demo", 3, "S01.mat")
/// };
/// assert_eq!((provenance.adapter_version, provenance.notes.len()), (3, 0));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
  /// The adapter that lowered it, as `crate::module`.
  pub adapter: String,
  /// The adapter's version; a new version re-lowers.
  pub adapter_version: u32,
  /// The source file or folder, relative to the dataset's source root.
  pub source: String,
  /// What the adapter left out of the source, and why: the IR never drops data silently.
  pub omissions: Vec<Omission>,
  /// Facts about the source that a reader must know and that are not omissions.
  ///
  /// A source that stores some fixations' EEG in the next sentence's buffer, say.
  #[serde(default)]
  pub notes: Vec<String>,
}

/// Something of the source the adapter did not lower, counted, so a reader sees what is missing and how much.
///
/// See the [`Provenance`] example.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Omission {
  /// How many values, cells or items.
  pub count: u64,
  /// What they are, why they were left out, and where they still are.
  pub what: String,
}

/// Who and what a recording is; unique within its dataset.
///
/// # Examples
///
/// ```
/// use the_ir::RecordingId;
///
/// let id = RecordingId { session: Some("1".into()), ..RecordingId::new("demo", "S01", "reading") };
/// assert_eq!((id.subject.as_str(), id.run, id.aggregate), ("S01", None, false));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RecordingId {
  /// The dataset's id.
  pub dataset: String,
  /// The subject's code, as the source gives it.
  pub subject: String,
  /// The session, if the source has sessions.
  pub session: Option<String>,
  /// The task or condition (`NR`, `SR`, `listening`).
  pub task: String,
  /// The run, if the source splits a session into runs.
  pub run: Option<String>,
  /// Whether this is an aggregate over subjects (a released grand average).
  ///
  /// An aggregate counts as no subject, so nothing scored per subject can run on it.
  #[serde(default)]
  pub aggregate: bool,
}

/// Row counts of a recording: its events by kind, its extents, and its texts by level.
///
/// [`Recording::open`](crate::Recording::open) checks them against the tables, so a summary read from
/// [`RECORDING_JSON`](crate::layout::RECORDING_JSON) alone is true.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
/// let counts = the_ir::testing::one_trial(dir.path())?.meta().counts.clone();
/// assert_eq!((counts.events["trial"], counts.extents, counts.texts["label"]), (1, 1, 1));
/// assert!(!counts.events.contains_key("word"), "kinds without events are absent");
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingCounts {
  /// Events by [`EventKind::name`]; kinds without events are absent.
  pub events: BTreeMap<String, u64>,
  /// Extent rows.
  pub extents: u64,
  /// Text units by [`Level::name`]; levels without units are absent.
  pub texts: BTreeMap<String, u64>,
}

/// A recording's description: the contents of [`RECORDING_JSON`](crate::layout::RECORDING_JSON).
///
/// [`RecordingMeta::read`] reads it without mapping any table; [`Recording::meta`](crate::Recording::meta) is the
/// same value for an opened recording.
///
/// See the [`RecordingMeta::read`] example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingMeta {
  /// The IR version it was written with.
  ///
  /// [`Recording::open`](crate::Recording::open) reads only [`IR_VERSION`](crate::IR_VERSION).
  pub ir_version: u32,
  /// Who and what.
  pub id: RecordingId,
  /// How the signal was released: continuous, segmented by the source, or epoched.
  pub form: SignalForm,
  /// The streams, in index order: a [`StreamId`](crate::StreamId) or an extent's stream column indexes this list.
  pub streams: Vec<StreamMeta>,
  /// The feature columns, in [`FEATURES`](crate::layout::FEATURES) column order.
  pub features: Vec<FeatureSpec>,
  /// Row counts.
  pub counts: RecordingCounts,
  /// Where it came from.
  pub provenance: Provenance,
}

impl RecordingId {
  /// The identity of `subject` doing `task` in `dataset`: no session, no run, not an aggregate.
  ///
  /// Set the other fields with struct update syntax, as in the [`RecordingId`] example.
  #[must_use]
  pub fn new(dataset: impl Into<String>, subject: impl Into<String>, task: impl Into<String>) -> Self {
    Self {
      dataset: dataset.into(),
      subject: subject.into(),
      session: None,
      task: task.into(),
      run: None,
      aggregate: false,
    }
  }
}

impl Provenance {
  /// A provenance with no omissions and no notes: `adapter` at `adapter_version` lowered `source`.
  ///
  /// Add what was left out with struct update syntax, as in the [`Provenance`] example.
  #[must_use]
  pub fn new(adapter: impl Into<String>, adapter_version: u32, source: impl Into<String>) -> Self {
    Self {
      adapter: adapter.into(),
      adapter_version,
      source: source.into(),
      omissions: Vec::new(),
      notes: Vec::new(),
    }
  }
}

impl RecordingMeta {
  /// Reads the description of the recording in `dir` without mapping any of its tables.
  ///
  /// The description is checked as far as it can be alone: its IR version, and its stream names, rates, channel
  /// counts and feature names, as a writer checks them. Names become paths, so a description that passes names no
  /// file outside `dir`. Nothing here says the tables agree with it: [`Recording::open`](crate::Recording::open)
  /// checks that.
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`RECORDING_JSON`] cannot be read, [`IrError::Version`] if it was
  /// written by another IR version, and [`IrError::Invalid`] for a stream or feature a writer would refuse.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{IrError, RecordingMeta};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// assert!(matches!(RecordingMeta::read(dir.path()), Err(IrError::Io { .. })), "nothing written yet");
  ///
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// let meta = RecordingMeta::read(dir.path())?;
  /// assert_eq!(&meta, recording.meta());
  /// assert_eq!(meta.streams[0].rows, 3);
  /// # Ok(())
  /// # }
  /// ```
  pub fn read(dir: impl AsRef<Path>) -> Result<Self, IrError> {
    let dir = dir.as_ref();
    let meta: Self = read_json(dir, RECORDING_JSON)?;

    if meta.ir_version != IR_VERSION {
      return Err(IrError::Version {
        at: dir.to_path_buf(),
        found: meta.ir_version,
        expected: IR_VERSION,
      });
    }

    // Names become paths, so they are checked before any file is opened: `../x` must not reach outside `dir`.
    // Rates, channels and feature names are checked with them, exactly as the writer checked them.
    check_stream_descriptions(dir, &meta.streams)?;
    check_features(dir, &meta.features)?;

    Ok(meta)
  }
}

/// One slot per [`EventKind`], in code order, and a last one for kind codes no kind has.
type KindCounts = [u64; EventKind::ALL.len() + 1];

/// The events of each kind in `events`, by slot.
fn count_kinds(events: &[[i64; event::WIDTH]]) -> KindCounts {
  let mut by_kind = [0; EventKind::ALL.len() + 1];

  for row in events {
    let slot = EventKind::from_code(row[event::KIND]).map_or(EventKind::ALL.len(), |kind| usize::from(kind as u8));
    by_kind[slot] += 1;
  }

  by_kind
}

impl RecordingCounts {
  /// The counts of an events table, an extents table of `extents` rows, and a text table.
  ///
  /// A kind code no [`EventKind`] has is counted as `unknown`. A large events table is counted on every core; the
  /// counts are whole numbers, so they are the same for any number of threads.
  pub(super) fn of(events: &[[i64; event::WIDTH]], extents: usize, texts: &TextTable) -> Self {
    // Counted by code into fixed slots (the last for unknown kinds), then named once per non-empty slot: the same
    // maps as counting by name, without a String and a string-keyed search per row.
    let by_kind = if events.len() < PARALLEL_ROWS {
      count_kinds(events)
    } else {
      events.par_chunks(PARALLEL_ROWS).map(count_kinds).reduce(
        || [0; EventKind::ALL.len() + 1],
        |mut total, piece| {
          for (total, piece) in total.iter_mut().zip(piece) {
            *total += piece;
          }

          total
        },
      )
    };

    let names = EventKind::ALL.iter().map(|kind| kind.name()).chain(["unknown"]);

    Self {
      events: named(names.zip(by_kind)),
      extents: extents as u64,
      texts: named(Level::ALL.iter().map(|level| level.name()).zip(texts.level_counts())),
    }
  }
}

/// The non-zero counts of `counts`, keyed by name: the form [`RecordingCounts`] stores.
fn named<'a>(counts: impl Iterator<Item = (&'a str, u64)>) -> BTreeMap<String, u64> {
  counts
    .filter(|&(_, count)| count > 0)
    .map(|(name, count)| (name.to_owned(), count))
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::layout::NONE;

  /// The plain way to count, as the oracle: one String per row, counted in a string-keyed map.
  fn reference(events: &[[i64; event::WIDTH]], extents: usize, texts: &TextTable) -> RecordingCounts {
    let mut counts = RecordingCounts {
      extents: extents as u64,
      ..RecordingCounts::default()
    };

    for row in events {
      let name = EventKind::from_code(row[event::KIND]).map_or("unknown", EventKind::name);
      *counts.events.entry(name.to_owned()).or_default() += 1;
    }

    for (_, level, _) in texts.iter() {
      *counts.texts.entry(level.name().to_owned()).or_default() += 1;
    }

    counts
  }

  #[test]
  fn counts_by_slot_equal_counting_by_name_row_by_row() -> Result<(), IrError> {
    let mut texts = TextTable::new();

    for (level, text) in [
      (Level::Sentence, "One two."),
      (Level::Sentence, "Three."),
      (Level::Word, "One"),
      (Level::Phoneme, "w"),
      (Level::Passage, "A story."),
    ] {
      texts.insert(level, text)?;
    }

    let mut events: Vec<[i64; event::WIDTH]> = [0, 1, 1, 2, 2, 2, 3, 4, 4, -1, 5, 99, i64::MIN, 0]
      .into_iter()
      .map(|kind| [kind, NONE, NONE, 0, 0, 0])
      .collect();

    for extents in [0, 7] {
      let counted = RecordingCounts::of(&events, extents, &texts);
      assert_eq!(counted, reference(&events, extents, &texts));
      assert_eq!(counted.events["unknown"], 4);

      assert_eq!(
        serde_json::to_string(&counted).ok(),
        serde_json::to_string(&reference(&events, extents, &texts)).ok()
      );
    }

    events.retain(|row| row[event::KIND] == 2);

    let only = RecordingCounts::of(&events, 0, &TextTable::new());
    assert_eq!(only, reference(&events, 0, &TextTable::new()));

    assert_eq!(
      only.events.keys().collect::<Vec<_>>(),
      ["fixation"],
      "empty kinds are absent"
    );

    assert!(only.texts.is_empty());

    Ok(())
  }

  #[test]
  fn a_large_table_counts_the_same_on_one_thread_and_on_many() -> Result<(), rayon::ThreadPoolBuildError> {
    // Long enough to be counted in pieces on several cores, with a last piece that is not a whole one, and with
    // every kind and two unknown codes mixed through it.
    let events: Vec<[i64; event::WIDTH]> = (0..3 * PARALLEL_ROWS + 5)
      .map(|row| [[0, 1, 2, 2, 3, 4, 1, -1, 7][row % 9], NONE, NONE, 0, 0, 0])
      .collect();

    let expected = reference(&events, 11, &TextTable::new());
    assert_eq!(expected.events.values().sum::<u64>(), events.len() as u64);

    for threads in [1, 2, 8] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
      let counted = pool.install(|| RecordingCounts::of(&events, 11, &TextTable::new()));

      assert_eq!(counted, expected, "{threads} threads");
    }

    Ok(())
  }

  #[test]
  fn the_constructors_leave_every_optional_field_unset() {
    let id = RecordingId::new("demo", "S01", "reading");

    assert_eq!(
      (id.dataset.as_str(), id.subject.as_str(), id.task.as_str()),
      ("demo", "S01", "reading")
    );

    assert_eq!((id.session, id.run, id.aggregate), (None, None, false));

    let provenance = Provenance::new("the_data::demo", 3, "S01.mat");

    assert_eq!(
      (provenance.adapter.as_str(), provenance.adapter_version),
      ("the_data::demo", 3)
    );

    assert_eq!(provenance.source, "S01.mat");
    assert!(provenance.omissions.is_empty() && provenance.notes.is_empty());
  }
}
