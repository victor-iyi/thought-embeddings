//! [`Arenas`]: the resident arenas one worker shares between the runs it trains, at most one per slot.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use the_compute::Compute;
use the_store::Cancel;

use super::MatrixError;
use crate::error::TrainError;
use crate::feed::{Arena, ArenaId, FeedSource};

/// What a build left in a pooled entry: the arena, or why it could not be built.
type Built = Result<Arc<Arena>, Failure>;

/// A build that failed, as the runs that waited for it are told.
#[derive(Clone, Debug)]
struct Failure {
  /// Whether it was stopped rather than failed.
  cancelled: bool,
  /// What went wrong.
  reason: String,
}

impl From<Failure> for TrainError {
  fn from(failure: Failure) -> Self {
    if failure.cancelled {
      return Self::Cancelled;
    }

    MatrixError::SharedArena { reason: failure.reason }.into()
  }
}

/// One pooled arena: its identity and the cell its one build fills.
#[derive(Debug)]
struct Entry {
  /// What it holds.
  id: ArenaId,
  /// Filled once by the first run that asked for it; the others wait on it.
  cell: Arc<OnceLock<Built>>,
}

impl Entry {
  /// Whether a run holds or waits for this arena: anything beyond the pool's own share.
  fn in_use(&self) -> bool {
    Arc::strong_count(&self.cell) > 1 || matches!(self.cell.get(), Some(Ok(arena)) if Arc::strong_count(arena) > 1)
  }
}

/// Where a run's arena comes from.
enum Place {
  /// The pool's cell for it, and the cell of the arena dropped to make room for it, if one was.
  Pooled(Arc<OnceLock<Built>>, Option<Arc<OnceLock<Built>>>),
  /// Nowhere in the pool: it is full and every arena in it is in use.
  Unshared,
}

/// How a worker's arenas were had: built, shared, built unshared, and the most it held at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaTally {
  /// Arenas built and uploaded, pooled or not.
  pub built: u64,
  /// Runs handed an arena another run built.
  pub shared: u64,
  /// Arenas built for one run alone, because every pooled one was in use.
  pub unshared: u64,
  /// The most arenas the pool held at once.
  pub most_held: usize,
}

/// The resident arenas one worker holds for its lifetime, shared between the runs it starts: one per identity
/// ([`ArenaId`]), at most `bound` of them (the worker's slots), so device memory never holds more arenas than the
/// slots would each with its own.
///
/// A run asks with [`lease`](Self::lease) once, when its feed first starts, and holds the `Arc` until it ends; the
/// pool's lock is never taken on the training path. Two runs that ask for the same arena at once get one build: the
/// second waits for it, and takes its error when it fails (the pool then holds nothing for it). When the pool is full
/// an arena no run holds is dropped first; when every one is held, the run builds its own, unshared.
///
/// Dropping an arena frees device memory on the thread that drops the last `Arc`: the backend's buffers are freed
/// through its thread-safe memory manager, which the slots already share.
#[derive(Debug)]
pub struct Arenas {
  /// The most arenas held at once: raised with the worker's slots, never lowered.
  bound: AtomicUsize,
  /// The pooled arenas, at most `bound`.
  held: Mutex<Vec<Entry>>,
  /// What happened so far.
  tally: Mutex<ArenaTally>,
  /// How long each build waits before it starts: zero, unless a test widens the window two runs can meet in.
  pause: Duration,
  /// The most host bytes one run's feed held: what `slots = "auto"` counts against unified memory.
  host_peak: AtomicU64,
}

impl Arenas {
  /// A pool of at most `bound` arenas (0 is taken as 1).
  #[must_use]
  pub fn new(bound: usize) -> Self {
    Self {
      bound: AtomicUsize::new(bound.max(1)),
      held: Mutex::new(Vec::new()),
      tally: Mutex::new(ArenaTally::default()),
      pause: Duration::ZERO,
      host_peak: AtomicU64::new(0),
    }
  }

  /// The most arenas the pool holds at once.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::matrix::Arenas;
  ///
  /// assert_eq!(Arenas::new(0).bound(), 1, "0 is taken as 1");
  /// ```
  #[must_use]
  pub fn bound(&self) -> usize {
    self.bound.load(Ordering::Acquire)
  }

  /// Lets the pool hold `bound` arenas, one per slot of a worker that just added slots; a lower bound changes nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::matrix::Arenas;
  ///
  /// let arenas = Arenas::new(1);
  ///
  /// arenas.raise(3);
  /// arenas.raise(2);
  /// assert_eq!(arenas.bound(), 3, "raised, never lowered");
  /// ```
  pub fn raise(&self, bound: usize) {
    self.bound.fetch_max(bound, Ordering::AcqRel);
  }

  /// The same pool, whose every build first waits `pause`: so a test can start two runs inside one build.
  #[cfg(feature = "testing")]
  #[must_use]
  pub const fn pausing(mut self, pause: Duration) -> Self {
    self.pause = pause;

    self
  }

  /// The resident arena of `source` on the device of `compute`: the pooled one, or one built now (pooled when there
  /// is room, else unshared). Packing runs on the current rayon pool; `cancel` stops it between two chunks.
  ///
  /// # Errors
  ///
  /// The errors of [`Arena::build`]; [`MatrixError::SharedArena`], or [`TrainError::Cancelled`], when the build
  /// another run started for the same arena failed, or stopped.
  pub fn lease(&self, source: &FeedSource, compute: &Compute, cancel: &Cancel) -> Result<Arc<Arena>, TrainError> {
    // The identity is computed once, with the source, and read here for the pool, the build and the feed's check.
    let id = source.arena_id(compute);
    let make = || -> Result<Arena, TrainError> {
      if !self.pause.is_zero() {
        std::thread::sleep(self.pause);
      }

      let arena = Arena::build_as(source.frame(), id.clone(), compute, cancel)?;
      self.counts().built += 1;

      Ok(arena)
    };

    let Place::Pooled(cell, evicted) = self.place(&id) else {
      tracing::info!(
        bound = self.bound(),
        "every pooled arena is in use: this run builds its own"
      );

      let arena = make()?;
      self.counts().unshared += 1;

      return Ok(Arc::new(arena));
    };

    // Off the lock: the evicted arena frees its device memory here, if nothing else holds it.
    drop(evicted);

    // The first run to get here builds; one that arrives during the build waits for it.
    let mut own = None;
    let mut made_here = false;
    let filled = cell.get_or_init(|| {
      made_here = true;

      make().map(Arc::new).map_err(|failed| {
        let failure = Failure {
          cancelled: failed.is_cancelled(),
          reason: the_store::WithCauses(&failed).to_string(),
        };
        own = Some(failed);

        failure
      })
    });

    match filled {
      Ok(arena) => {
        if !made_here {
          self.counts().shared += 1;
        }

        Ok(Arc::clone(arena))
      }
      Err(failure) => {
        let failure = failure.clone();
        self.entries().retain(|entry| !Arc::ptr_eq(&entry.cell, &cell));

        Err(own.unwrap_or_else(|| failure.into()))
      }
    }
  }

  /// Where the arena `id` comes from: its pooled cell, filled or to fill (with the cell dropped to make room for it,
  /// to be let go off the lock), or nowhere when the pool is full and every arena in it is in use.
  fn place(&self, id: &ArenaId) -> Place {
    let mut held = self.entries();

    if let Some(entry) = held.iter().find(|entry| entry.id == *id) {
      return Place::Pooled(Arc::clone(&entry.cell), None);
    }

    let evicted = if held.len() >= self.bound() {
      let Some(at) = held.iter().position(|entry| !entry.in_use()) else {
        return Place::Unshared;
      };

      Some(held.swap_remove(at).cell)
    } else {
      None
    };

    let cell = Arc::new(OnceLock::new());
    held.push(Entry {
      id: id.clone(),
      cell: Arc::clone(&cell),
    });

    let count = held.len();
    let mut counts = self.counts();
    counts.most_held = counts.most_held.max(count);

    Place::Pooled(cell, evicted)
  }

  /// Arenas the pool holds now.
  #[must_use]
  pub fn held(&self) -> usize {
    self.entries().len()
  }

  /// Pooled arenas a run holds or waits for now.
  #[must_use]
  pub fn in_use(&self) -> usize {
    self.entries().iter().filter(|entry| entry.in_use()).count()
  }

  /// Notes that a run's feed held `bytes` on the host; the pool keeps the most any run noted.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::matrix::Arenas;
  ///
  /// let arenas = Arenas::new(1);
  /// arenas.note_host(3 << 20);
  /// arenas.note_host(1 << 20);
  ///
  /// assert_eq!(arenas.host_peak(), 3 << 20, "the most, never lowered");
  /// ```
  pub fn note_host(&self, bytes: usize) {
    self
      .host_peak
      .fetch_max(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::AcqRel);
  }

  /// The most host bytes any run's feed noted with [`note_host`](Self::note_host); 0 before one did.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::matrix::Arenas;
  ///
  /// assert_eq!(Arenas::new(1).host_peak(), 0);
  /// ```
  #[must_use]
  pub fn host_peak(&self) -> u64 {
    self.host_peak.load(Ordering::Acquire)
  }

  /// What happened so far.
  #[must_use]
  pub fn tally(&self) -> ArenaTally {
    *self.counts()
  }

  /// Drops every pooled arena, returning how many there were; one a run still holds lives on until that run lets it
  /// go.
  pub fn clear(&self) -> usize {
    let dropped = std::mem::take(&mut *self.entries());

    dropped.len()
  }

  /// The pooled entries, whoever panicked while holding them.
  fn entries(&self) -> MutexGuard<'_, Vec<Entry>> {
    self.held.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// The tally, whoever panicked while holding it.
  fn counts(&self) -> MutexGuard<'_, ArenaTally> {
    self.tally.lock().unwrap_or_else(PoisonError::into_inner)
  }
}
