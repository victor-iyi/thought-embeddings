//! A [`View`]: one dataset's recordings, optionally narrowed to some tasks, from which every view is made.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use the_ir::{Dataset, DatasetId, EventKind, IrError, Recording, RecordingEntry, StreamKind};
use the_store::{Cancel, Key, Store, apart};

use crate::epochs::Tables;
use crate::error::ViewError;
use crate::masks::MaskTables;
use crate::nan_runs::NanTable;
use crate::splits::UnitTable;

mod prepare;

pub use prepare::Prepared;

// Opening a view's tables maps them and checks every row its accessors rely on, so asking a `View` for the same view
// again (a training loop that asks per step, masks asking for the NaN runs) would walk every row each time. The store
// stays the only cache of what was computed; this holds what is already open, as the recording slots do.
/// Tables a [`View`] has opened and checked, kept by what names them.
///
/// At most [`Opened::KEPT`] are kept. The least recently used is dropped first; it is opened and checked again when
/// next asked for.
#[derive(Debug)]
pub(crate) struct Opened<K, V> {
  /// The kept tables, least recently used first.
  held: Mutex<Vec<(K, Arc<V>)>>,
}

impl<K: PartialEq + Clone, V> Opened<K, V> {
  // Each kept entry holds a few memory maps and its reports; a sweep over hundreds of specs through one `View` must
  // not keep them all mapped.
  /// How many opened tables are kept.
  pub(crate) const KEPT: usize = 16;

  /// An empty set.
  fn new() -> Self {
    Self {
      held: Mutex::new(Vec::new()),
    }
  }

  /// The tables kept for `key`, now the most recently used.
  fn find(&self, key: &K) -> Option<Arc<V>> {
    let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
    let at = held.iter().position(|(kept, _)| kept == key)?;
    let entry = held.remove(at);
    let found = Arc::clone(&entry.1);
    held.push(entry);

    Some(found)
  }

  /// The tables kept for `key`, or those `open` returns, kept from now on.
  ///
  /// `open` runs without the lock, since its checks are parallel and a thread waiting on them may take another job
  /// that asks for the same tables. Two threads may then open one key; the first kept is returned to both.
  ///
  /// # Errors
  ///
  /// As `open`; nothing is kept then.
  pub(crate) fn get_or_open(&self, key: &K, open: impl FnOnce() -> Result<V, ViewError>) -> Result<Arc<V>, ViewError> {
    if let Some(found) = self.find(key) {
      return Ok(found);
    }

    let opened = Arc::new(open()?);
    let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some((_, kept)) = held.iter().find(|(kept, _)| kept == key) {
      return Ok(Arc::clone(kept));
    }

    if held.len() >= Self::KEPT {
      held.remove(0);
    }

    held.push((key.clone(), Arc::clone(&opened)));

    Ok(opened)
  }
}

/// One dataset in a store, narrowed to the recordings a study uses; views are made from it.
///
/// Every recording a build reads is opened (mapped and checked) once per `View`, when a view first needs it, and kept
/// while the `View` lives; two `View`s of one dataset open their recordings separately. The tables of the views it made
/// last are kept open the same way, so asking again for a view costs one store lookup, not a walk over its rows.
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
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// assert_eq!(epochs.len(), epochs.recordings().iter().map(|r| r.len()).sum::<usize>());
///
/// // Epoch 11 over the view is the second recording's first epoch.
/// let (recording, epoch) = epochs.epoch(11).ok_or("in range")?;
/// assert_eq!((recording.recording().meta().id.subject.as_str(), epoch), ("P02", 0));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct View {
  /// The store holding the dataset and receiving the views: a clone, which shares the caller's.
  store: Store,
  /// The dataset index artifact's key.
  key: Key,
  /// The dataset, opened; shared with the views [`View::cancelled_by`] makes.
  dataset: Arc<Dataset>,
  /// The selected recordings, as positions in the dataset index.
  selected: Vec<usize>,
  /// Each recording of the index, once opened; a slot's lock is held while it opens, so it opens once.
  opened: Arc<[Mutex<Option<Arc<Recording>>>]>,
  /// The epochs tables opened last, by artifact key, checked for the selected recordings.
  pub(crate) epochs: Arc<Opened<Key, Tables>>,
  /// The masks tables opened last, by artifact key.
  pub(crate) masks: Arc<Opened<Key, MaskTables>>,
  /// The NaN runs opened last, by stream name.
  pub(crate) nan: Arc<Opened<String, NanTable>>,
  /// The split units of each unit kind, once opened and checked.
  pub(crate) split_units: Arc<Opened<EventKind, UnitTable>>,
  /// Polled by every build the view starts, and handed to the frames it makes.
  cancel: Cancel,
  /// How many recordings this `View` (and those sharing its slots) opened from the store.
  opens: Arc<AtomicUsize>,
  /// How many resampling builds and calls ran at once.
  #[cfg(test)]
  pub(crate) flights: Arc<crate::resample::Flights>,
}

impl View {
  /// The dataset pinned as `dataset` in `store`, every recording selected.
  ///
  /// # Errors
  ///
  /// [`ViewError::NotBuilt`] if no such dataset is pinned, [`ViewError::Ir`] if its index is lost or does not read.
  ///
  /// # Examples
  ///
  /// See [`View`].
  pub fn open(store: &Store, dataset: &str) -> Result<Self, ViewError> {
    let id = DatasetId::try_from(dataset).map_err(IrError::from)?;
    let (key, dataset) = Dataset::pinned(store, &id)?.ok_or_else(|| ViewError::NotBuilt(dataset.to_owned()))?;

    Ok(Self::new(store, key, dataset))
  }

  /// The dataset whose index artifact is `key`, read from `store` or its tier, every recording selected: what a
  /// worker opens a plan's dataset with on a machine that never built it, since only a local pin names a dataset.
  ///
  /// # Errors
  ///
  /// [`ViewError::NotBuilt`] naming the key when neither the store nor its tier holds it, and [`ViewError::Ir`] if
  /// the index does not read.
  pub fn of_index(store: &Store, key: Key) -> Result<Self, ViewError> {
    let artifact = store
      .get(&key)
      .map_err(IrError::from)?
      .ok_or_else(|| ViewError::NotBuilt(format!("with index {key}")))?;
    let dataset = Dataset::open(&artifact.dir)?;

    Ok(Self::new(store, key, dataset))
  }

  /// A view of `dataset`, the index artifact `key` in `store`, every recording selected.
  ///
  /// [`View::open`] does the same for a dataset pinned under its id.
  #[must_use]
  pub fn new(store: &Store, key: Key, dataset: Dataset) -> Self {
    let count = dataset.index().recordings.len();

    Self {
      store: store.clone(),
      key,
      dataset: Arc::new(dataset),
      selected: (0..count).collect(),
      opened: (0..count).map(|_| Mutex::new(None)).collect(),
      epochs: Arc::new(Opened::new()),
      masks: Arc::new(Opened::new()),
      nan: Arc::new(Opened::new()),
      split_units: Arc::new(Opened::new()),
      cancel: Cancel::new(),
      opens: Arc::new(AtomicUsize::new(0)),
      #[cfg(test)]
      flights: Arc::default(),
    }
  }

  /// The same view whose builds stop when `cancel` fires.
  ///
  /// Every build the view starts (epochs, NaN runs, masks, splits, resampling) and every build of a [`Frame`](crate::Frame)
  /// it makes (fits, band power) polls `cancel` between units of work and returns [`ViewError::Cancelled`]. The
  /// artifacts that finished stay in the store, so asking again resumes from them. Without this, nothing is polled.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_store::Cancel;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// let cancel = Cancel::new();
  /// let view = View::open(&store, "trials")?.with_cancel(cancel.clone());
  ///
  /// // A fired token stops a build before it makes anything; the error says so.
  /// cancel.cancel();
  /// let refused = view.epochs(&Epoch::new(EventKind::Trial, "eeg"));
  /// assert!(refused.is_err_and(|error| error.is_cancelled()));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn with_cancel(mut self, cancel: Cancel) -> Self {
    self.cancel = cancel;

    self
  }

  /// The token the view's builds poll.
  #[must_use]
  pub fn cancel(&self) -> &Cancel {
    &self.cancel
  }

  // A fired token stays fired, so a caller that stops one build and goes on (a notebook after Ctrl-C) needs a token
  // per build; opening the dataset again for each would walk its recordings and tables again.
  /// The same view, sharing everything it has opened, whose builds poll `cancel` instead of the view's token.
  ///
  /// Recordings and tables either view opens are kept for both, and the selection is the same.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_store::Cancel;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  /// let view = View::open(&store, "trials")?;
  ///
  /// // A build under a fired token stops; the view's own token, and so the next build, is untouched.
  /// let fired = Cancel::new();
  /// fired.cancel();
  /// let spec = Epoch::new(EventKind::Trial, "eeg");
  ///
  /// assert!(view.cancelled_by(&fired).epochs(&spec).is_err_and(|error| error.is_cancelled()));
  /// assert!(view.cancelled_by(&Cancel::new()).epochs(&spec).is_ok());
  /// assert!(!view.cancel().is_cancelled());
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn cancelled_by(&self, cancel: &Cancel) -> Self {
    Self {
      store: self.store.clone(),
      key: self.key,
      dataset: Arc::clone(&self.dataset),
      selected: self.selected.clone(),
      opened: Arc::clone(&self.opened),
      epochs: Arc::clone(&self.epochs),
      masks: Arc::clone(&self.masks),
      nan: Arc::clone(&self.nan),
      split_units: Arc::clone(&self.split_units),
      cancel: cancel.clone(),
      opens: Arc::clone(&self.opens),
      #[cfg(test)]
      flights: Arc::clone(&self.flights),
    }
  }

  /// The same view narrowed to recordings of `tasks`, named as the dataset's index lists them.
  ///
  /// Views made from the narrowed view read the same artifacts as the whole dataset's: narrowing selects rows, it
  /// builds nothing again.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] naming any task the dataset does not have.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_view::{View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// // Two subjects did `cued`, a third `overt`.
  /// let overt = View::open(&store, "trials")?.tasks(&["overt"])?;
  /// assert_eq!(overt.recordings().map(|entry| entry.id.subject.as_str()).collect::<Vec<_>>(), ["P03"]);
  /// assert!(View::open(&store, "trials")?.tasks(&["listen"]).is_err(), "no such task");
  /// # Ok(())
  /// # }
  /// ```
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

  // Datasets name their streams themselves (`eeg`, `meg`, `gaze`), so a caller that hard-codes a name names a dataset.
  /// The name of the one stream of `kind` that the selected recordings have.
  ///
  /// It is the name [`Epoch::new`](crate::Epoch::new) and [`View::nan`] take, so a caller need not know what a
  /// dataset calls its streams.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] if the selected recordings have no stream of that kind, or streams of that kind under
  /// several names (the message lists them; pick one).
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::StreamKind;
  /// use the_view::{View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// let view = View::open(&store, "reading")?;
  /// assert_eq!((view.stream(StreamKind::Neural)?, view.stream(StreamKind::Gaze)?), ("eeg", "gaze"));
  /// # Ok(())
  /// # }
  /// ```
  pub fn stream(&self, kind: StreamKind) -> Result<&str, ViewError> {
    let names: BTreeSet<&str> = self
      .recordings()
      .flat_map(|entry| &entry.streams)
      .filter(|stream| stream.kind == kind)
      .map(|stream| stream.name.as_str())
      .collect();

    let mut found = names.iter().copied();

    match (found.next(), found.next()) {
      (Some(name), None) => Ok(name),
      (None, _) => Err(ViewError::Request(format!(
        "dataset {} has no {} stream in the selected recordings",
        self.dataset.index().card.id,
        format!("{kind:?}").to_lowercase()
      ))),
      (Some(_), Some(_)) => Err(ViewError::Request(format!(
        "dataset {} has {} streams under several names: {}",
        self.dataset.index().card.id,
        format!("{kind:?}").to_lowercase(),
        names.into_iter().collect::<Vec<_>>().join(", ")
      ))),
    }
  }

  /// Recording `position` of the index, opened on first use and kept.
  ///
  /// # Errors
  ///
  /// As [`Dataset::recording`].
  pub(crate) fn recording(&self, position: usize) -> Result<Arc<Recording>, ViewError> {
    // A panic while opening leaves the slot empty, so a poisoned lock holds nothing wrong.
    let mut slot = self.opened[position].lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(recording) = slot.as_ref() {
      return Ok(Arc::clone(recording));
    }

    // Opened under the slot's lock, so once (on a store with stale stamps an open re-hashes the recording, on all
    // cores), and apart: this thread then takes no job that could ask for the slot while that hashing runs.
    let entry = &self.dataset.index().recordings[position];
    self.opens.fetch_add(1, Ordering::Relaxed);

    let opened =
      apart(|| self.dataset.recording(&self.store, entry)).map_err(|source| IrError::io(self.dataset.dir(), source))?;

    let recording = Arc::new(opened?);
    *slot = Some(Arc::clone(&recording));

    Ok(recording)
  }

  /// The positions in the index of every recording a cold build reads: the epochs, masks, NaN runs and split units
  /// builds read them all, and a frame reads the selected ones among them.
  pub(crate) fn build_positions(&self) -> Range<usize> {
    0..self.dataset.index().recordings.len()
  }

  /// Every recording of [`View::build_positions`], opened on all cores and kept with the `View`, for a build.
  ///
  /// # Errors
  ///
  /// As [`Dataset::recording`]: the error of the lowest position that failed.
  pub(crate) fn every_recording(&self) -> Result<Vec<Arc<Recording>>, ViewError> {
    let opened: Vec<Result<Arc<Recording>, ViewError>> = self
      .build_positions()
      .into_par_iter()
      .map(|position| {
        self.cancel.check()?;

        self.recording(position)
      })
      .collect();

    opened.into_iter().collect()
  }

  /// The number of recordings this `View` has opened from the store.
  #[cfg(feature = "testing")]
  #[must_use]
  pub fn recording_opens(&self) -> usize {
    self.opens.load(Ordering::Relaxed)
  }

  /// The store the view reads and writes.
  #[must_use]
  pub fn store(&self) -> &Store {
    &self.store
  }

  /// The selected recordings' positions in the dataset index, rising.
  pub(crate) fn selected(&self) -> &[usize] {
    &self.selected
  }

  /// Whether each recording of the index is selected.
  pub(crate) fn selection(&self) -> Vec<bool> {
    let mut selected = vec![false; self.dataset.index().recordings.len()];

    for &position in &self.selected {
      selected[position] = true;
    }

    selected
  }
}

#[cfg(test)]
mod tests;
