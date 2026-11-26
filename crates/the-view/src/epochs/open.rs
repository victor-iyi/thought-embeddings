//! [`View::epochs`], which builds or finds a spec's epochs artifact and opens it, and [`Epochs`], the opened
//! artifact read for the view's selected recordings.

use std::sync::Arc;

use rayon::prelude::*;
use the_ir::{Capability, EventKind, Recording, StreamKind};
use the_store::{Key, Outcome, Recipe, producer};

use super::build::write;
use super::read::RecordingEpochs;
use super::spec::Epoch;
use super::tables::Tables;
use super::{EPOCHS_VERSION, epoch, recording, segment};
use crate::error::ViewError;
use crate::produce::produce;
use crate::table::at;
use crate::view::View;

impl View {
  // One artifact per (spec, dataset) rather than per recording: publishing is a durable commit (several full flushes),
  // which per recording dominated the cold build; a task-narrowed view reads its recordings' rows of the same tables.
  // The key names every recording's key, not the index's, so editing a dataset's card recomputes nothing.
  /// The epochs `spec` describes, over the selected recordings.
  ///
  /// They come from one store artifact per (spec, dataset). It is built over every recording, on all cores, the first
  /// time, and mapped after. Asking the same `View` again for the same spec costs one store lookup: its tables stay
  /// open and checked.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Unmet`] if `spec` reads a neural stream and the dataset lacks the matching
  /// `neural.*` capability, and [`ViewError::NoStream`] listing the selected recordings without the stream. Then as
  /// the store and the IR fail, and [`ViewError::Cancelled`] once the view's token fires.
  ///
  /// # Examples
  ///
  /// See [`View`].
  pub fn epochs(&self, spec: &Epoch) -> Result<Epochs, ViewError> {
    self.cancel().check()?;

    let index = self.dataset().index();

    let lacking: Vec<String> = self
      .recordings()
      .filter(|entry| !entry.streams.iter().any(|stream| stream.name == *spec.stream))
      .map(|entry| format!("{}/{}", entry.id.subject, entry.id.task))
      .collect();

    if !lacking.is_empty() {
      return Err(ViewError::NoStream {
        stream: spec.stream.clone(),
        recordings: lacking,
      });
    }

    // Capabilities are the dataset's, not the selected tasks': a narrowed view that lacks one finds no epochs.
    let neural = self
      .recordings()
      .flat_map(|entry| &entry.streams)
      .any(|stream| stream.name == *spec.stream && stream.kind == StreamKind::Neural);

    if let Some(capability) = neural_capability(spec.anchor).filter(|&capability| neural && !index.has(capability)) {
      return Err(ViewError::Unmet {
        dataset: index.card.id.to_string(),
        missing: vec![capability],
      });
    }

    let recipe = Recipe::new("view.epochs", producer!("the-view/epochs", EPOCHS_VERSION))
      .inputs(index.recordings.iter().map(|entry| entry.key))
      .params(spec)?;

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| {
      // The index counted each recording's events by kind, so a batch is sized before any recording is read.
      let anchors: Vec<u64> = index
        .recordings
        .iter()
        .map(|entry| entry.events.get(spec.anchor.name()).copied().unwrap_or(0))
        .collect();

      write(&self.every_recording()?, &anchors, spec, self.cancel(), dir)
    })?;

    let tables = self.epochs.get_or_open(&artifact.key(), || {
      Tables::open(&artifact.dir, artifact.key(), index.recordings.len(), self.selected())
    })?;

    let recordings = self
      .selected()
      .par_iter()
      .map(|&position| {
        let recording = self.recording(position)?;

        let stream = recording
          .stream_index(&spec.stream)
          .ok_or_else(|| ViewError::NoStream {
            stream: spec.stream.clone(),
            recordings: vec![format!("{}/{}", recording.meta().id.subject, recording.meta().id.task)],
          })?;

        Ok((position, stream, recording))
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let mut offsets = Vec::with_capacity(recordings.len() + 1);
    offsets.push(0);

    for &(position, _, _) in &recordings {
      let total = offsets.last().copied().unwrap_or(0) + tables.of(position).0.len();
      offsets.push(total);
    }

    Ok(Epochs {
      spec: spec.clone(),
      key: artifact.key(),
      dataset: self.key(),
      outcome,
      tables,
      recordings,
      offsets,
    })
  }
}

/// The capability saying a dataset has neural samples for `anchor` events, if one exists for that kind.
fn neural_capability(anchor: EventKind) -> Option<Capability> {
  match anchor {
    EventKind::Sentence => Some(Capability::NeuralSentence),
    EventKind::Fixation => Some(Capability::NeuralFixation),
    EventKind::WordOnset => Some(Capability::NeuralWordOnset),
    EventKind::Trial => Some(Capability::NeuralTrial),
    EventKind::Word => None,
  }
}

/// A dataset's epochs, read for the view's selected recordings.
///
/// It holds the mapped tables and the recordings they index. It numbers the selected recordings' epochs from 0:
/// selected recordings in index order, each recording's epochs in table order.
///
/// Three numbers name an epoch, and they differ once a view is narrowed or has more than one recording:
///
/// - its index over the view, `0..len()`: what [`epoch`](Self::epoch) and [`locate`](Self::locate) take;
/// - its index within its recording: what [`RecordingEpochs`] takes;
/// - its row in the artifact's epochs table, which lists every recording of the dataset: what the masks' tables are
///   indexed by and hand back. [`row`](Self::row) and [`RecordingEpochs::row`] give it; [`at_row`](Self::at_row)
///   and [`index_of`](Self::index_of) lead back from it.
///
/// # The artifact
///
/// One store artifact per (spec, dataset) holds the epochs of every recording:
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`EPOCHS`] | `(epochs, 5)` i64 | see [`epoch`]: recording, group event, first segment, segment count, rows |
/// | [`SEGMENTS`] | `(segments, 5)` i64 | see [`segment`]: event, span, part, start row in the part, rows |
/// | [`RECORDINGS`] | `(recordings, 2)` i64 | see [`recording`]: each recording's first epoch and epoch count |
/// | [`OUTSIDE`] | `(flagged,)` i64 | segment rows lying in another event's samples, sorted ([`Containment::Keep`]) |
/// | [`REPORT`] | JSON | one [`EpochReport`] per recording, in index order |
///
/// Epochs are in (recording, group event) order, and a group's segments in (ordinal, event, span, onset) order. One
/// recording's epochs and segments are therefore contiguous, and an epoch's index over the view needs no lookup
/// table. A segment is a contiguous run of rows of one part, so its samples are a slice of a memory map.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::trials(&store, "trials")?;
///
/// // Three recordings of 11 epochs each; `overt` is the third's task.
/// let overt = View::open(&store, "trials")?.tasks(&["overt"])?;
/// let epochs = overt.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// assert_eq!(epochs.len(), 11);
///
/// // The view's first epoch is its one recording's first, and row 22 of the dataset's table.
/// let (recording, epoch) = epochs.epoch(0).ok_or("in range")?;
/// assert_eq!((recording.position(), epoch, recording.row(epoch)), (2, 0, 22));
/// assert_eq!(epochs.row(0), Some(22));
///
/// // Its samples: the first trial's 500 rows, a slice of the memory-mapped part.
/// let segment = recording.segments_of(epoch)[0];
/// assert_eq!(recording.samples(&segment)?.len(), 500 * recording.channels());
/// # Ok(())
/// # }
/// ```
///
/// [`epoch`]: mod@crate::epoch
/// [`segment`]: mod@crate::segment
/// [`recording`]: mod@crate::recording
/// [`EPOCHS`]: crate::EPOCHS
/// [`SEGMENTS`]: crate::SEGMENTS
/// [`RECORDINGS`]: crate::RECORDINGS
/// [`OUTSIDE`]: crate::OUTSIDE
/// [`REPORT`]: crate::REPORT
/// [`EpochReport`]: crate::EpochReport
/// [`Containment::Keep`]: crate::Containment::Keep
#[derive(Debug, Clone)]
pub struct Epochs {
  /// The spec they were made from.
  spec: Epoch,
  /// The artifact's key.
  key: Key,
  /// The key of the dataset index they were made over.
  dataset: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The dataset-wide tables, shared with the `View` that opened them.
  tables: Arc<Tables>,
  /// The selected recordings: position in the index, stream index, the recording.
  recordings: Vec<(usize, usize, Arc<Recording>)>,
  /// Epoch offsets over the view: selected recording `i`'s epochs are `offsets[i]..offsets[i + 1]`.
  offsets: Vec<usize>,
}

impl Epochs {
  /// The spec the epochs were made from.
  #[must_use]
  pub fn spec(&self) -> &Epoch {
    &self.spec
  }

  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// The key of the dataset index the epochs were made over: [`View::key`] of the view that made them.
  #[must_use]
  pub fn dataset(&self) -> Key {
    self.dataset
  }

  /// Whether the artifact was built by this call ([`Outcome::Created`]) or reused ([`Outcome::Hit`], ...).
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// The dataset-wide tables.
  pub(crate) fn tables(&self) -> &Tables {
    &self.tables
  }

  /// The selected recordings, in index order: position in the index, the stream's index in it, the recording.
  pub(crate) fn opened(&self) -> &[(usize, usize, Arc<Recording>)] {
    &self.recordings
  }

  /// Every selected recording's epochs, in index order: a new vector each call, so a loop holds it, or asks for one
  /// recording with [`recording`](Self::recording).
  #[must_use]
  pub fn recordings(&self) -> Vec<RecordingEpochs<'_>> {
    (0..self.recordings.len())
      .filter_map(|selected| self.recording(selected))
      .collect()
  }

  /// The epochs of the `selected`-th selected recording, without allocating; `None` past the last.
  ///
  /// `selected` is the recording's place among the selected ones, as [`locate`](Self::locate) returns it. It is not
  /// the recording's position in the dataset index, which [`RecordingEpochs::position`] gives.
  ///
  /// # Examples
  ///
  /// See [`RecordingEpochs`].
  #[must_use]
  pub fn recording(&self, selected: usize) -> Option<RecordingEpochs<'_>> {
    let (position, stream, recording) = self.recordings.get(selected)?;

    Some(RecordingEpochs::new(recording, *stream, &self.tables, *position))
  }

  /// Every recording's epoch rows: the artifact's epochs table (see [`epoch`](mod@crate::epoch)), selected or not.
  #[must_use]
  pub fn table(&self) -> &[[i64; epoch::WIDTH]] {
    self.tables.epochs()
  }

  /// Every recording's segment rows: the artifact's segments table (see [`segment`](mod@crate::segment)).
  #[must_use]
  pub fn segments(&self) -> &[[i64; segment::WIDTH]] {
    self.tables.segments()
  }

  /// The number of epochs over the selected recordings.
  #[must_use]
  pub fn len(&self) -> usize {
    self.offsets.last().copied().unwrap_or(0)
  }

  /// Whether there are no epochs at all.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Epoch `index` of the view as (selected recording, epoch within it), found by binary search without allocating;
  /// `None` past the end.
  ///
  /// `index` counts the selected recordings' epochs only. It is a row of the artifact's epochs table only when
  /// every recording is selected: [`row`](Self::row) converts.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// let epochs = View::open(&store, "trials")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  /// assert_eq!(epochs.locate(11), Some((1, 0)), "the second recording's first epoch");
  /// assert_eq!(epochs.locate(epochs.len()), None);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn locate(&self, index: usize) -> Option<(usize, usize)> {
    if index >= self.len() {
      return None;
    }

    let recording = self.offsets.partition_point(|&offset| offset <= index) - 1;

    Some((recording, index - self.offsets[recording]))
  }

  /// Epoch `index` of the view as its recording's epochs and its index within them; `None` past the end.
  ///
  /// This is the read for one epoch: [`locate`](Self::locate), then [`recording`](Self::recording), with no
  /// allocation.
  ///
  /// # Examples
  ///
  /// See [`Epochs`].
  #[must_use]
  pub fn epoch(&self, index: usize) -> Option<(RecordingEpochs<'_>, usize)> {
    let (selected, epoch) = self.locate(index)?;

    Some((self.recording(selected)?, epoch))
  }

  /// The row of the view's epoch `index` in the artifact's epochs table, which lists every recording of the dataset;
  /// `None` past the end.
  ///
  /// # Examples
  ///
  /// See [`Epochs`].
  #[must_use]
  pub fn row(&self, index: usize) -> Option<usize> {
    let (selected, epoch) = self.locate(index)?;
    let position = self.recordings[selected].0;

    Some(at(self.tables.ranges()[position][recording::FIRST]) + epoch)
  }

  /// Row `row` of the artifact's epochs table as (selected recording, epoch within it), found by binary search;
  /// `None` for a row past the table or of a recording the view does not select.
  fn selected_at(&self, row: usize) -> Option<(usize, usize)> {
    let ranges = self.tables.ranges();
    let first = |position: usize| at(ranges[position][recording::FIRST]);

    // The ranges follow each other in index order, as the selected recordings do: the last one that starts at or
    // before the row is the only one that can hold it.
    let selected = self
      .recordings
      .partition_point(|&(position, _, _)| first(position) <= row)
      .checked_sub(1)?;

    let position = self.recordings[selected].0;
    let epoch = row - first(position);

    (epoch < at(ranges[position][recording::COUNT])).then_some((selected, epoch))
  }

  /// The epoch at row `row` of the artifact's epochs table, as its recording's epochs and its index within them.
  ///
  /// `None` for a row past the table, or of a recording the view does not select. Nothing is allocated.
  ///
  /// This reads what the masks hand back as table rows: [`Masks::epochs_of`](crate::Masks::epochs_of) lists a unit's
  /// epochs that way, whatever the view selects. [`RecordingEpochs::row`] gives an epoch's row.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// // Three recordings of 11 epochs each; `overt` is the third's task, so its rows are 22 to 32.
  /// let overt = View::open(&store, "trials")?.tasks(&["overt"])?;
  /// let epochs = overt.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  ///
  /// let (recording, epoch) = epochs.at_row(25).ok_or("a row of the third recording")?;
  /// assert_eq!((recording.position(), epoch, epochs.index_of(25)), (2, 3, Some(3)));
  /// assert!(epochs.at_row(5).is_none(), "a row of a recording the view does not select");
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn at_row(&self, row: usize) -> Option<(RecordingEpochs<'_>, usize)> {
    let (selected, epoch) = self.selected_at(row)?;

    Some((self.recording(selected)?, epoch))
  }

  /// The view's index of the epoch at row `row` of the artifact's epochs table: the inverse of [`row`](Self::row).
  ///
  /// `None` for a row past the table, or of a recording the view does not select.
  ///
  /// # Examples
  ///
  /// See [`at_row`](Self::at_row).
  #[must_use]
  pub fn index_of(&self, row: usize) -> Option<usize> {
    let (selected, epoch) = self.selected_at(row)?;

    Some(self.offsets[selected] + epoch)
  }
}
