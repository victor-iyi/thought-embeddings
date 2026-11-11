//! A [`View`]: one dataset's recordings, optionally narrowed to some tasks, from which every view is made.

use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use the_ir::{Capability, Dataset, EventKind, IrError, Recording, RecordingEntry, StreamKind};
use the_store::{Determinism, Key, Outcome, Recipe, Store, apart, producer};

use crate::epochs::{EPOCHS_VERSION, Epoch, RecordingEpochs, Tables, write};
use crate::error::ViewError;
use crate::splits::UnitTable;

/// One dataset in a store, narrowed to the recordings a study uses; views are made from it.
///
/// Each selected recording is opened (mapped and checked) once per `View`, when a view first needs it, and kept while
/// the `View` lives; two `View`s of one dataset open their recordings separately.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, View, testing};
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::trials(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// assert_eq!(epochs.len(), epochs.recordings().iter().map(|r| r.len()).sum::<usize>());
/// assert_eq!(epochs.locate(11), Some((1, 0)), "the second recording's first epoch");
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct View<'s> {
  /// The store holding the dataset and receiving the views.
  store: &'s Store,
  /// The dataset index artifact's key.
  key: Key,
  /// The dataset, opened.
  dataset: Dataset,
  /// The selected recordings, as positions in the dataset index.
  selected: Vec<usize>,
  /// Each recording of the index, once opened; a slot's lock is held while it opens, so it opens once.
  opened: Vec<Mutex<Option<Arc<Recording>>>>,
  /// The split units of each unit kind, once opened and checked.
  pub(crate) split_units: Mutex<Vec<(EventKind, Arc<UnitTable>)>>,
}

impl<'s> View<'s> {
  /// The dataset pinned as `dataset` in `store`, every recording selected.
  ///
  /// # Arguments
  ///
  /// * `store` - the store holding the built dataset.
  /// * `dataset` - its id.
  ///
  /// # Errors
  ///
  /// [`ViewError::NotBuilt`] if no such dataset is pinned, [`ViewError::Ir`] if its index is lost or does not read.
  ///
  /// # Examples
  ///
  /// See [`View`].
  pub fn open(store: &'s Store, dataset: &str) -> Result<Self, ViewError> {
    let (key, dataset) = Dataset::pinned(store, dataset)?.ok_or_else(|| ViewError::NotBuilt(dataset.to_owned()))?;

    Ok(Self::new(store, key, dataset))
  }

  /// A view of `dataset` (the index artifact `key` in `store`), every recording selected.
  ///
  /// # Arguments
  ///
  /// * `store` - the store holding the dataset's recordings.
  /// * `key` - the dataset index artifact's key.
  /// * `dataset` - the dataset, opened.
  #[must_use]
  pub fn new(store: &'s Store, key: Key, dataset: Dataset) -> Self {
    let count = dataset.index().recordings.len();

    Self {
      store,
      key,
      dataset,
      selected: (0..count).collect(),
      opened: (0..count).map(|_| Mutex::new(None)).collect(),
      split_units: Mutex::new(Vec::new()),
    }
  }

  /// The same view narrowed to recordings of `tasks`.
  ///
  /// # Arguments
  ///
  /// * `tasks` - task names as the dataset's index lists them.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] naming any task the dataset does not have.
  pub fn tasks(mut self, tasks: &[&str]) -> Result<Self, ViewError> {
    let known = &self.dataset.index().tasks;

    let unknown: Vec<&str> = tasks
      .iter()
      .copied()
      .filter(|task| !known.iter().any(|k| k == task))
      .collect();

    if !unknown.is_empty() {
      return Err(ViewError::Request(format!(
        "dataset {} has no task {}; its tasks are {}",
        self.dataset.index().card.id,
        unknown.join(", "),
        known.join(", ")
      )));
    }

    let recordings = &self.dataset.index().recordings;

    self
      .selected
      .retain(|&index| tasks.contains(&recordings[index].id.task.as_str()));

    Ok(self)
  }

  /// The dataset index artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// The dataset.
  #[must_use]
  pub fn dataset(&self) -> &Dataset {
    &self.dataset
  }

  /// The selected recordings, in index order.
  pub fn recordings(&self) -> impl Iterator<Item = &RecordingEntry> {
    self
      .selected
      .iter()
      .map(|&index| &self.dataset.index().recordings[index])
  }

  /// Recording `position` of the index, opened on first use and kept.
  ///
  /// # Arguments
  ///
  /// * `position` - its position in the dataset index.
  ///
  /// # Errors
  ///
  /// As [`Dataset::recording`].
  fn recording(&self, position: usize) -> Result<Arc<Recording>, ViewError> {
    // A panic while opening leaves the slot empty, so a poisoned lock holds nothing wrong.
    let mut slot = self.opened[position].lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(recording) = slot.as_ref() {
      return Ok(Arc::clone(recording));
    }

    // Opened under the slot's lock, so once (on a store with stale stamps an open re-hashes the recording), and apart:
    // this thread then takes no job that could ask for the slot while the open's parallel checks run.
    let entry = &self.dataset.index().recordings[position];

    let opened =
      apart(|| self.dataset.recording(self.store, entry)).map_err(|source| IrError::io(self.dataset.dir(), source))?;

    let recording = Arc::new(opened?);
    *slot = Some(Arc::clone(&recording));

    Ok(recording)
  }

  /// Every recording of the index, opened on all cores, for a build: the selected ones are kept with the `View`, the
  /// others dropped with the returned vector.
  ///
  /// # Errors
  ///
  /// As [`Dataset::recording`].
  pub(crate) fn every_recording(&self) -> Result<Vec<Arc<Recording>>, ViewError> {
    let index = self.dataset.index();
    let mut selected = vec![false; index.recordings.len()];

    for &position in &self.selected {
      selected[position] = true;
    }

    (0..index.recordings.len())
      .into_par_iter()
      .map(|position| {
        if selected[position] {
          self.recording(position)
        } else {
          Ok(Arc::new(
            self.dataset.recording(self.store, &index.recordings[position])?,
          ))
        }
      })
      .collect()
  }

  /// The store the view reads and writes.
  #[must_use]
  pub fn store(&self) -> &'s Store {
    self.store
  }

  /// The selected recordings' positions in the dataset index.
  pub(crate) fn selected(&self) -> &[usize] {
    &self.selected
  }

  // One artifact per (spec, dataset) rather than per recording: publishing is a durable commit (several full flushes),
  // which per recording dominated the cold build; a task-narrowed view reads its recordings' rows of the same tables.
  // The key names every recording's key, not the index's, so editing a dataset's card recomputes nothing.
  /// The epochs `spec` describes over the selected recordings, from one store artifact per (spec, dataset) built over
  /// every recording on all cores the first time and mapped after.
  ///
  /// # Arguments
  ///
  /// * `spec` - what an epoch is.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Unmet`] if `spec` reads a neural stream and the dataset lacks the matching
  /// `neural.*` capability, and [`ViewError::NoStream`] listing the selected recordings without the stream. Then as
  /// the store and the IR fail.
  ///
  /// # Examples
  ///
  /// See [`View`].
  pub fn epochs(&self, spec: &Epoch) -> Result<Epochs, ViewError> {
    let index = self.dataset.index();

    let lacking: Vec<String> = self
      .recordings()
      .filter(|entry| !entry.streams.iter().any(|stream| stream.name == spec.stream))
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
      .any(|stream| stream.name == spec.stream && stream.kind == StreamKind::Neural);

    if let Some(capability) = neural_capability(spec.anchor).filter(|&capability| neural && !index.has(capability)) {
      return Err(ViewError::Unmet {
        dataset: index.card.id.clone(),
        missing: vec![capability],
      });
    }

    let recipe = index
      .recordings
      .iter()
      .fold(
        Recipe::new("view.epochs", producer!("the-view/epochs", EPOCHS_VERSION)),
        |recipe, entry| recipe.input(entry.key),
      )
      .params(spec)?;

    let (artifact, outcome) = self.store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      write(&self.every_recording()?, spec, dir).map_err(Into::into)
    })?;

    let tables = Tables::open(&artifact.dir, index.recordings.len(), &self.selected)?;

    let recordings = self
      .selected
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
      outcome,
      tables,
      recordings,
      offsets,
    })
  }
}

/// The capability saying a dataset has neural samples for `anchor` events, if one exists for that kind.
///
/// # Arguments
///
/// * `anchor` - the anchor event kind.
fn neural_capability(anchor: EventKind) -> Option<Capability> {
  match anchor {
    EventKind::Sentence => Some(Capability::NeuralSentence),
    EventKind::Fixation => Some(Capability::NeuralFixation),
    EventKind::WordOnset => Some(Capability::NeuralWordOnset),
    EventKind::Trial => Some(Capability::NeuralTrial),
    EventKind::Word => None,
  }
}

/// A dataset's epochs over the selected recordings: the mapped tables, the recordings they index, and a global epoch
/// numbering (selected recordings in index order, each recording's epochs in table order).
#[derive(Debug)]
pub struct Epochs {
  /// The spec they were made from.
  spec: Epoch,
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The dataset-wide tables.
  tables: Tables,
  /// The selected recordings: position in the index, stream index, the recording.
  recordings: Vec<(usize, usize, Arc<Recording>)>,
  /// Global epoch offsets: selected recording `i`'s epochs are `offsets[i]..offsets[i + 1]`.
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

  /// Whether the artifact was built by this call ([`Outcome::Created`]) or reused ([`Outcome::Hit`], ...).
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// The dataset-wide tables.
  pub(crate) fn tables(&self) -> &Tables {
    &self.tables
  }

  /// Per selected recording, in index order.
  #[must_use]
  pub fn recordings(&self) -> Vec<RecordingEpochs<'_>> {
    self
      .recordings
      .iter()
      .map(|(position, stream, recording)| RecordingEpochs::new(recording, *stream, &self.tables, *position))
      .collect()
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

  /// Global epoch `index` as (selected recording, epoch within it), found by binary search without allocating; `None`
  /// past the end.
  ///
  /// # Arguments
  ///
  /// * `index` - a global epoch index, below [`len`](Self::len).
  ///
  /// # Examples
  ///
  /// See [`View`].
  #[must_use]
  pub fn locate(&self, index: usize) -> Option<(usize, usize)> {
    if index >= self.len() {
      return None;
    }

    let recording = self.offsets.partition_point(|&offset| offset <= index) - 1;

    Some((recording, index - self.offsets[recording]))
  }
}
