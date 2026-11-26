//! The engine's tests' adapter: the demo dataset, told which files each unit reads, and watched as its units start.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use the_adapter::{Adapter, IngestError, Job, Lowering, Remote, RemoteFile, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{FileEntry, Producer, Store};

use super::Ready;
use crate::testing::Demo;

/// What a unit's lowering saw as it started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Start {
  /// The unit's name.
  pub(super) name: String,
  /// Whether its own files were marked in place.
  pub(super) marked: bool,
  /// Whether every file was in place (the set closed).
  pub(super) closed: bool,
  /// Whether the store held every one of its files' fingerprints.
  pub(super) fingerprinted: bool,
}

/// A gate a test opens once: whoever waits on it is let through, or gives up after a while.
#[derive(Debug, Default)]
pub(super) struct Gate {
  /// Whether it is open.
  open: Mutex<bool>,
  /// Notified when it opens.
  opened: Condvar,
}

impl Gate {
  /// Opens it for every waiter, now and later.
  pub(super) fn open(&self) {
    *self.open.lock().unwrap_or_else(PoisonError::into_inner) = true;
    self.opened.notify_all();
  }

  /// Waits until it is open or `limit` passes; whether it opened.
  pub(super) fn wait(&self, limit: Duration) -> bool {
    let open = self.open.lock().unwrap_or_else(PoisonError::into_inner);

    let (open, _) = self
      .opened
      .wait_timeout_while(open, limit, |open| !*open)
      .unwrap_or_else(PoisonError::into_inner);

    *open
  }
}

/// The demo dataset, its units' files named or not, its lowerings logged.
#[derive(Default)]
pub(super) struct Arriving {
  /// Whether [`Adapter::unit_sources`] names each unit's files (else it says nothing).
  pub(super) names_files: bool,
  /// What it publishes, if anything.
  pub(super) remote: Option<Vec<RemoteFile>>,
  /// The set its lowerings look at, if any.
  pub(super) ready: Option<Arc<Ready>>,
  /// The store whose fingerprints its lowerings look for, if any.
  pub(super) store: Option<Store>,
  /// Opened by the first lowering of the unit named here.
  pub(super) gate: Option<(String, Arc<Gate>)>,
  /// Fetches started, counted by every call of [`Adapter::remote`] (a fetch asks it first), shared by several
  /// adapters; the gate opens once the count reaches the number given.
  pub(super) fetches: Option<(Arc<AtomicUsize>, usize, Arc<Gate>)>,
  /// The unit whose lowering panics, if any.
  pub(super) panics: Option<String>,
  /// Every lowering's start, in order.
  pub(super) starts: Mutex<Vec<Start>>,
  /// Calls of [`Adapter::discover`].
  pub(super) discoveries: AtomicUsize,
}

impl Arriving {
  /// The starts logged so far.
  pub(super) fn starts(&self) -> Vec<Start> {
    self.starts.lock().unwrap_or_else(PoisonError::into_inner).clone()
  }
}

impl Adapter for Arriving {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(Demo::ID) }
  }

  fn card(&self) -> DatasetCard {
    Demo::default().card()
  }

  fn remote(&self) -> Option<Remote> {
    if let Some((count, all, gate)) = &self.fetches
      && count.fetch_add(1, Ordering::AcqRel) + 1 == *all
    {
      gate.open();
    }

    self.remote.clone().map(Remote::Files)
  }

  fn expected(&self) -> &'static str {
    Demo::default().expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    self.discoveries.fetch_add(1, Ordering::AcqRel);

    Demo::default().discover(root)
  }

  fn lowering(&self) -> Producer {
    Demo::default().lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let unit = input.unit;

    let start = Start {
      name: unit.name.clone(),
      marked: self
        .ready
        .as_ref()
        .is_none_or(|ready| unit.files.iter().all(|file| ready.is_marked(file))),
      closed: self.ready.as_ref().is_none_or(|ready| ready.is_closed()),
      fingerprinted: self.store.as_ref().is_none_or(|store| {
        sources
          .iter()
          .all(|source| store.cached_fingerprint(source.path()).is_ok_and(|key| key.is_some()))
      }),
    };

    self.starts.lock().unwrap_or_else(PoisonError::into_inner).push(start);

    if let Some((name, gate)) = &self.gate
      && *name == unit.name
    {
      gate.open();
    }

    assert!(
      self.panics.as_ref() != Some(&unit.name),
      "the lowering of {} panics, as the test asked",
      unit.name
    );

    Demo::default().lower(input, sources, dir, job)
  }

  fn unit_sources(&self, unit: &Unit) -> Vec<String> {
    if self.names_files {
      unit.files.clone()
    } else {
      Vec::new()
    }
  }
}
