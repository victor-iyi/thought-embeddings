//! Following a run while it is live: every line once, read past what was read before, until no trainer holds it.

use std::time::{Duration, Instant};

use the_store::{Cancel, Key, Store};

use super::{ReadLine, RunReader};
use crate::error::RunsError;
use crate::live::State;

/// How long [`RunFollower::wait`] lets pass between two reads of a run that wrote nothing new.
pub const FOLLOW_EVERY: Duration = Duration::from_millis(500);

// The cancel is a flag with nothing to block on: a wait looks at it this often, so a cancel ends it this soon.
/// How often a wait between two reads looks at its cancel.
const CANCEL_EVERY: Duration = Duration::from_millis(10);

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
}

impl RunFollower {
  /// Opens `run` in `store` to follow it; the first [`poll`](Self::poll) returns every line it holds.
  ///
  /// # Errors
  ///
  /// [`RunsError::NoEpoch`] when nothing here says under which numerics epoch the run was keyed, and the errors of
  /// [`RunReader::open`].
  pub fn open(store: &Store, run: &Key) -> Result<Self, RunsError> {
    let epoch = crate::list::epoch(store, run)?;
    let reader = RunReader::open(store, run, &epoch)?;

    Ok(Self {
      store: store.clone(),
      reader,
      started: false,
      ended: None,
    })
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
  /// last two with no lines and [`Following::Live`]). Reads every [`FOLLOW_EVERY`] while nothing is new, and looks
  /// at `cancel` in between.
  ///
  /// # Errors
  ///
  /// The errors of [`RunReader::refresh`].
  pub fn wait(&mut self, limit: Duration, cancel: &Cancel) -> Result<Followed, RunsError> {
    let deadline = Instant::now() + limit;

    loop {
      let followed = self.poll()?;

      if !followed.lines.is_empty() || followed.following != Following::Live {
        return Ok(followed);
      }

      let next = (Instant::now() + FOLLOW_EVERY).min(deadline);

      while Instant::now() < next {
        if cancel.is_cancelled() {
          return Ok(followed);
        }

        std::thread::sleep(CANCEL_EVERY.min(next.saturating_duration_since(Instant::now())));
      }

      if cancel.is_cancelled() || Instant::now() >= deadline {
        return Ok(followed);
      }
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
