//! Following a run while it is live: every line once, read past what was read before, until no trainer holds it.

use std::time::{Duration, Instant};

use the_store::{Cancel, Key, Store};

use super::wake::{self, Signal};
use super::{ReadLine, ReadOptions, RunReader};
use crate::error::RunsError;
use crate::live::State;

// Lines another process writes are seen at this read; a writer of this process wakes the wait at once.
/// How long [`RunFollower::wait`] lets pass between two reads of a run that wrote nothing new.
pub const FOLLOW_EVERY: Duration = Duration::from_millis(500);

// A writer of this process wakes a waiting follower once per batch it writes: without a gap, a fast writer costs one
// read per batch. Lines still arrive far within what a person notices, and a burst of batches becomes one read.
/// The least time [`RunFollower::wait`] lets pass between two reads of a live run.
pub const FOLLOW_GAP: Duration = Duration::from_millis(10);

/// Whether a followed run can still write lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Following {
  /// A trainer holds the run: more lines may come.
  Live,
  /// No trainer holds the run: every line it wrote has been returned. The state is [`State::Finished`] once its
  /// record exists, else what its live folder says ([`State::Stale`] when there is none).
  Ended(State),
}

/// What a follower returns: the lines new since its last return, by sequence number, and whether more may come.
#[derive(Clone, Debug)]
pub struct Followed {
  /// The new lines.
  pub lines: Vec<ReadLine>,
  /// Whether the run goes on.
  pub following: Following,
}

/// A run followed while it is live, over one [`RunReader`] brought up to date with
/// [`refresh`](RunReader::refresh): each read costs what was written since, not the run's length.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// use the_runs::reader::{Following, RunFollower};
/// use the_runs::testing::{self, Synthetic};
/// use the_store::{Cancel, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let run = testing::run(&store, &Synthetic::default())?;
///
/// let mut follower = RunFollower::open(&store, &run)?;
/// let first = follower.wait(Duration::from_secs(1), &Cancel::new())?;
///
/// assert!(!first.lines.is_empty(), "every line the run holds comes first");
/// assert_eq!(first.following, Following::Ended(the_runs::list::State::Finished));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct RunFollower {
  /// The store the run is read from.
  store: Store,
  /// The reader, brought up to date at each read.
  reader: RunReader,
  /// Whether the lines the reader opened with were returned.
  started: bool,
  /// Set once the run ended: nothing more is read.
  ended: Option<State>,
  /// The longest wait between two reads while nothing is new: [`FOLLOW_EVERY`].
  tick: Duration,
  /// When the last read began, so a wait reads no sooner than [`FOLLOW_GAP`] after it.
  read_at: Option<Instant>,
  /// The [`RunReader::refresh`] calls made so far.
  #[cfg(feature = "testing")]
  reads: u64,
}

impl RunFollower {
  /// Opens `run` in `store` to follow it; the first [`poll`](Self::poll) returns every line it holds.
  ///
  /// # Errors
  ///
  /// [`RunsError::NoEpoch`] when nothing here says under which numerics epoch the run was keyed, and the errors of
  /// [`RunReader::open`].
  pub fn open(store: &Store, run: &Key) -> Result<Self, RunsError> {
    Self::open_with(store, run, ReadOptions::default())
  }

  /// Opens `run` to follow it as [`open`](Self::open) does, reading only what `options` asks for.
  ///
  /// A follower that never shows system samples passes `ReadOptions { system: false }`, so no poll parses them.
  ///
  /// # Errors
  ///
  /// As [`open`](Self::open), with [`RunReader::open_with`] in place of [`RunReader::open`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_runs::ReadOptions;
  /// use the_runs::reader::RunFollower;
  /// use the_store::{Key, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let run: Key = "0".repeat(64).parse()?;
  ///
  /// let opened = RunFollower::open_with(&store, &run, ReadOptions { system: false });
  ///
  /// assert!(opened.is_err(), "no run is in an empty store");
  /// # Ok(())
  /// # }
  /// ```
  pub fn open_with(store: &Store, run: &Key, options: ReadOptions) -> Result<Self, RunsError> {
    let epoch = crate::list::epoch(store, run)?;
    let reader = RunReader::open_with(store, run, &epoch, options)?;

    Ok(Self {
      store: store.clone(),
      reader,
      started: false,
      ended: None,
      tick: FOLLOW_EVERY,
      read_at: None,
      #[cfg(feature = "testing")]
      reads: 0,
    })
  }

  /// The [`RunReader::refresh`] calls this follower made: what following a run cost in reads.
  #[cfg(feature = "testing")]
  #[must_use]
  pub fn reads(&self) -> u64 {
    self.reads
  }

  /// The same follower, waiting at most `tick` between two reads while nothing is new.
  #[cfg(test)]
  pub(crate) fn with_tick(self, tick: Duration) -> Self {
    Self { tick, ..self }
  }

  /// The reader, as of the last read.
  #[must_use]
  pub fn reader(&self) -> &RunReader {
    &self.reader
  }

  /// Reads what is new, without waiting: the lines not returned before, and whether the run goes on.
  ///
  /// # Errors
  ///
  /// The errors of [`RunReader::refresh`].
  pub fn poll(&mut self) -> Result<Followed, RunsError> {
    if let Some(state) = self.ended {
      return Ok(Followed {
        lines: Vec::new(),
        following: Following::Ended(state),
      });
    }

    let mut lines = Vec::new();

    // The open's own look at the lock came after its walk of the chain: an end is believed only from a refresh, which
    // looks first and reads after.
    if !self.started {
      self.started = true;
      lines = self.reader.lines().to_vec();

      if live(&self.reader) {
        return Ok(Followed {
          lines,
          following: Following::Live,
        });
      }
    }

    #[cfg(feature = "testing")]
    {
      self.reads += 1;
    }

    self.read_at = Some(Instant::now());
    lines.extend(self.reader.refresh(&self.store)?.added);
    lines.sort_by_key(|line| line.line.seq);

    let following = if live(&self.reader) {
      Following::Live
    } else {
      let state = ended(&self.reader);
      self.ended = Some(state);

      Following::Ended(state)
    };

    Ok(Followed { lines, following })
  }

  /// Waits for new lines: returns as soon as there are some, the run ends, `limit` passes or `cancel` is set (the
  /// last two with no lines and [`Following::Live`]).
  ///
  /// While nothing is new it reads again when a journal writer of this process writes to the run, and every
  /// [`FOLLOW_EVERY`] for a writer in another process; a cancel ends the wait at once. It never reads sooner than
  /// [`FOLLOW_GAP`] after its previous read, so a writer's burst of batches is read once.
  ///
  /// # Errors
  ///
  /// The errors of [`RunReader::refresh`].
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread: it blocks.
  pub fn wait(&mut self, limit: Duration, cancel: &Cancel) -> Result<Followed, RunsError> {
    debug_assert!(
      !the_store::io::on_runtime(),
      "`RunFollower::wait` blocks, and this is an async runtime thread"
    );

    let deadline = Instant::now().checked_add(limit);
    let wake = wake::wake(&self.reader.run);

    loop {
      // Read before the pause and the poll: a line written after it moves the counter, so the wait below cannot sleep
      // through it.
      let seen = wake.seen(Signal::Journal);

      if self.pause(deadline, cancel) {
        return Ok(Followed {
          lines: Vec::new(),
          following: Following::Live,
        });
      }

      let followed = self.poll()?;

      if !followed.lines.is_empty() || followed.following != Following::Live {
        return Ok(followed);
      }

      let left = deadline.map_or(Duration::MAX, |deadline| {
        deadline.saturating_duration_since(Instant::now())
      });

      if left.is_zero() || cancel.is_cancelled() {
        return Ok(followed);
      }

      wake.wait(Signal::Journal, seen, self.tick.min(left), cancel);

      if cancel.is_cancelled() {
        return Ok(followed);
      }
    }
  }

  /// Waits out what is left of [`FOLLOW_GAP`] since the last read of a live run, never past `deadline`; whether
  /// `cancel` was set meanwhile.
  fn pause(&self, deadline: Option<Instant>, cancel: &Cancel) -> bool {
    let Some(read_at) = self.read_at.filter(|_| self.ended.is_none()) else {
      return cancel.is_cancelled();
    };

    let mut left = FOLLOW_GAP.saturating_sub(read_at.elapsed());

    if let Some(deadline) = deadline {
      left = left.min(deadline.saturating_duration_since(Instant::now()));
    }

    if left.is_zero() {
      return cancel.is_cancelled();
    }

    cancel.wait_timeout(left)
  }

  /// [`open`](Self::open), for a run a trainer is about to take: while `taking` holds, a run with no log yet is
  /// opened again every [`FOLLOW_EVERY`]. `None` once `cancel` is set.
  ///
  /// # Errors
  ///
  /// The errors of [`open`](Self::open) once `taking` no longer holds.
  pub fn open_taken(
    store: &Store,
    run: &Key,
    cancel: &Cancel,
    taking: impl Fn() -> bool,
  ) -> Result<Option<Self>, RunsError> {
    loop {
      if cancel.is_cancelled() {
        return Ok(None);
      }

      match Self::open(store, run) {
        Ok(follower) => return Ok(Some(follower)),
        Err(_) if taking() => {
          if cancel.wait_timeout(FOLLOW_EVERY) {
            return Ok(None);
          }
        }
        Err(error) => return Err(error),
      }
    }
  }

  /// [`wait`](Self::wait), for a run a trainer may take again while `taking` holds (a resumed run that ended before
  /// the new attempt opened): an end is then not final and reads as [`Following::Live`].
  ///
  /// Once the run ended, only its lock is looked at, every [`FOLLOW_EVERY`]; when a trainer holds it again, or `taking`
  /// stops holding, the same reader is brought up to date ([`RunReader::refresh`], which reads the new attempt once)
  /// and returns only the lines it had not returned.
  ///
  /// # Errors
  ///
  /// The errors of [`RunReader::refresh`] and of reading the run's lock.
  pub fn wait_taken(
    &mut self,
    limit: Duration,
    cancel: &Cancel,
    taking: impl Fn() -> bool,
  ) -> Result<Followed, RunsError> {
    let deadline = Instant::now() + limit;

    loop {
      let mut followed = self.wait(deadline.saturating_duration_since(Instant::now()), cancel)?;

      if followed.following == Following::Live || !taking() {
        return Ok(followed);
      }

      followed.following = Following::Live;

      if !followed.lines.is_empty() {
        return Ok(followed);
      }

      loop {
        if cancel.wait_timeout(FOLLOW_EVERY.min(deadline.saturating_duration_since(Instant::now())))
          || Instant::now() >= deadline
        {
          return Ok(followed);
        }

        let held = crate::live::observe(&self.store, &self.reader.run)?.is_some_and(|observed| observed.live);

        if held || !taking() {
          break;
        }
      }

      self.ended = None;
    }
  }
}

/// Whether a trainer held the run when the reader last looked.
fn live(reader: &RunReader) -> bool {
  reader.observed().is_some_and(|observed| observed.live)
}

/// The state of a run no trainer holds: finished once its record exists, else what its live folder says.
fn ended(reader: &RunReader) -> State {
  if reader.record().is_some() {
    return State::Finished;
  }

  reader.observed().map_or(State::Stale, |observed| observed.state)
}

#[cfg(test)]
mod tests;
