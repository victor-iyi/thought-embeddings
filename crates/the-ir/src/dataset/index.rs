//! The dataset index: what the dataset's JSON file holds, and the questions asked of it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_store::Key;

use super::capability::{Capability, Requirement};
use crate::card::DatasetCard;
use crate::error::IrError;
use crate::ids::{StreamName, SubjectId, TaskId};
use crate::json::read_json;
use crate::layout::{DATASET_JSON, IR_VERSION, StreamKind};
use crate::recording::RecordingId;
use crate::text::{Level, TextTable};

/// One stream of a recording, as the index summarises it, so a listing needs no recording opened.
///
/// See the [`DatasetIndex`] example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamSummary {
  /// The stream's name.
  pub name: StreamName,
  /// What it carries.
  pub kind: StreamKind,
  /// Samples per second.
  pub rate_hz: f64,
  /// Channels: the montage's channel count.
  pub channels: u64,
  /// Sample rows covered by spans.
  pub rows: u64,
}

/// One recording of the index: its store key, identity, streams and event counts.
///
/// See the [`DatasetIndex`] example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingEntry {
  /// The recording artifact's key in the store; open it with [`Dataset::recording`](crate::Dataset::recording).
  pub key: Key,
  /// Who and what.
  pub id: RecordingId,
  /// Its streams.
  pub streams: Vec<StreamSummary>,
  /// Events by [`EventKind::name`](crate::EventKind::name).
  pub events: BTreeMap<String, u64>,
}

/// A dataset's index: the contents of [`DATASET_JSON`](crate::layout::DATASET_JSON).
///
/// # Examples
///
/// ```
/// use the_ir::{Capability, DatasetBuilder, DatasetIndex, Recording};
/// use the_store::Key;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let (recording, dataset) = (root.path().join("recording"), root.path().join("dataset"));
/// std::fs::create_dir_all(&recording)?;
/// std::fs::create_dir_all(&dataset)?;
///
/// // One subject reading "Hello world" with EEG and gaze; a real key comes from the recording's recipe.
/// the_ir::testing::reading(&recording, "S1", "Hello world", true)?;
/// let mut builder = DatasetBuilder::new(the_ir::testing::card());
/// builder.add(Key::from_bytes([1; 32]), &Recording::open(&recording)?)?;
/// builder.finish(&dataset, false, "synthetic")?;
///
/// // The index alone: no text table is read, no recording is opened.
/// let index = DatasetIndex::read(&dataset)?;
/// assert!(index.has(Capability::NeuralFixation) && !index.has(Capability::SubjectsMulti));
/// let entry = &index.recordings[0];
/// assert_eq!((entry.id.subject.as_str(), entry.events["fixation"]), ("S1", 2));
/// let eeg = &entry.streams[0];
/// assert_eq!((eeg.name.as_str(), eeg.channels, eeg.rows), ("eeg", 3, 10));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetIndex {
  /// The IR version it was written with.
  ///
  /// [`Dataset::open`](crate::Dataset::open) reads only [`IR_VERSION`](crate::IR_VERSION).
  pub ir_version: u32,
  /// What the dataset is.
  pub card: DatasetCard,
  /// Whether the source's native parse passed its parity gate against an independent reader.
  ///
  /// The gate compares every unit's native digest with the reader's digest of the same file. The lowering itself is
  /// not checked by this flag: each adapter's fixture tests compare every extent with the native reader bit for bit.
  pub verified: bool,
  /// How it was verified, or why it is not.
  pub verification: String,
  /// The recordings, sorted by subject, session, task and run.
  pub recordings: Vec<RecordingEntry>,
  /// Subjects with neural samples for some event, sorted; aggregate recordings add none.
  pub subjects: Vec<SubjectId>,
  /// Tasks of every recording, sorted.
  pub tasks: Vec<TaskId>,
  /// What the data allows, computed from the contents, sorted.
  pub capabilities: Vec<Capability>,
  /// Distinct texts by [`Level::name`]; levels without texts are absent.
  pub texts: BTreeMap<String, u64>,
  /// Distinct texts presented with neural samples to two or more (non-aggregate) subjects.
  pub shared_texts: u64,
}

impl DatasetIndex {
  /// Reads the index of the dataset in `dir` and nothing else: no text table is read and no recording is opened.
  ///
  /// This is all a listing, a capability check or a status report needs. [`Dataset::open`](crate::Dataset::open)
  /// reads the texts too and checks them against the index.
  ///
  /// See the [`DatasetIndex`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`DATASET_JSON`] cannot be read, and [`IrError::Version`] if it was
  /// written by another IR version.
  pub fn read(dir: impl AsRef<Path>) -> Result<Self, IrError> {
    let dir = dir.as_ref();
    let index: Self = read_json(dir, DATASET_JSON)?;

    if index.ir_version != IR_VERSION {
      return Err(IrError::Version {
        at: dir.to_path_buf(),
        found: index.ir_version,
        expected: IR_VERSION,
      });
    }

    Ok(index)
  }

  /// Whether the dataset has `capability`.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn has(&self, capability: Capability) -> bool {
    self.capabilities.contains(&capability)
  }

  /// The capabilities in `required` (everything a recipe needs) that the dataset lacks, in the order given.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn missing(&self, required: &[Capability]) -> Vec<Capability> {
    required.iter().copied().filter(|c| !self.has(*c)).collect()
  }

  /// The requirements in `required` that the dataset does not meet, in the order given.
  ///
  /// `required` is everything a recipe states; the result is empty when the dataset can run the recipe. See the
  /// [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn unmet<'a>(&self, required: &'a [Requirement]) -> Vec<&'a Requirement> {
    required
      .iter()
      .filter(|requirement| !requirement.met_by(&self.capabilities))
      .collect()
  }
}

/// Units of `texts` by [`Level::name`], levels without units left out: the form [`DatasetIndex::texts`] stores.
pub(super) fn level_counts(texts: &TextTable) -> BTreeMap<String, u64> {
  Level::ALL
    .into_iter()
    .zip(texts.level_counts())
    .filter(|&(_, count)| count > 0)
    .map(|(level, count)| (level.name().to_owned(), count))
    .collect()
}
