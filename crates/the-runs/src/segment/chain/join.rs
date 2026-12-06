//! Steps 3 and 4 of a start: the newest state that verifies, and the attempt that joins after the head.

use the_store::{Artifact, Key, Store};

use super::{Attempt, Chain, Link};
use crate::AttemptId;
use crate::error::RunsError;
use crate::event::{Event, Parent, Same};
use crate::journal::{list, parse_lines_skipping, read_or_empty};
use crate::live::{Live, host_name, read_open};
use crate::segment::Ref;
use crate::segment::publish::segment_ref;

/// The state an attempt restores, found by [`restorable`].
#[derive(Clone, Debug)]
pub struct Restore {
  /// The ordinal of the segment that names it.
  pub ordinal: u64,
  /// That segment's key.
  pub segment: Key,
  /// The state, verified.
  pub state: Artifact,
  /// The best state the segment names, verified.
  pub best: Option<Artifact>,
  /// The unit the state holds.
  pub unit: u64,
}

impl Restore {
  /// What the attempt's events and segments say it restored.
  #[must_use]
  pub fn parent(&self) -> Parent {
    Parent {
      segment: self.segment,
      ordinal: self.ordinal,
      state: self.state.manifest.key,
      unit: self.unit,
    }
  }
}

/// An attempt that joined a chain: who it is, where its first segment goes, and what it will do again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joined {
  /// The run's key.
  pub run: Key,
  /// The attempt: number, id, and what it restored.
  pub attempt: Attempt,
  /// The ordinal of the next segment it seals.
  pub ordinal: u64,
  /// The segment before that one: the head at the start, then each segment the attempt sealed.
  pub previous: Option<Ref>,
  /// The head the attempt joined after; `None` for an empty chain.
  pub after: Option<Key>,
  /// The `seq` of the attempt's first event.
  pub next_seq: u64,
  /// The last `seq` the chain holds at the start.
  pub head_seq: Option<u64>,
  /// The units that will be done again.
  pub lost_units: u64,
  /// The attempt whose journal tail may be in the live folder.
  pub tail_attempt: u32,
}

impl Joined {
  /// Moves on after `segment`, sealed by this attempt: it is the predecessor of the next one.
  pub fn advance(&mut self, segment: &Artifact) {
    self.previous = Some(segment_ref(segment));
    self.ordinal += 1;
  }

  /// The `resume` event of this attempt.
  #[must_use]
  pub fn resume(&self, same: Same) -> Event {
    Event::Resume {
      attempt: self.attempt.number,
      id: self.attempt.id,
      after: self.after,
      restored: self.attempt.restored,
      lost_units: self.lost_units,
      same,
    }
  }
}

/// Step 3: the newest link whose state, and the best state it names, verify. `None`: start from the beginning.
///
/// A state is had with [`Store::get`] (local, else fetched from the tier and verified) and must hold the output hash
/// the segment states.
///
/// # Errors
///
/// The store's errors.
pub fn restorable(store: &Store, chain: &Chain) -> Result<Option<Restore>, RunsError> {
  // From the head backwards, stopping at the first that verifies: older links are read only when newer fail.
  for link in chain.links.iter().rev() {
    let Some(state) = link.state() else { continue };
    let Some(had) = verified(store, &state.key, &state.output)? else {
      continue;
    };

    let best = match link.best() {
      None => None,
      Some(best) => match verified(store, &best.key, &best.output)? {
        Some(had) => Some(had),
        None => continue,
      },
    };

    return Ok(Some(Restore {
      ordinal: link.ordinal,
      segment: link.key,
      state: had,
      best,
      unit: state.unit,
    }));
  }

  Ok(None)
}

/// Step 4: the attempt's number and id, the ordinal after the head, the head as predecessor, the next sequence
/// number, and the units that will be done again.
///
/// The number is one more than the largest in the chain and in the live folder's `open.json`. The id is the first
/// 16 hex digits of BLAKE3 over the run key, the host name, the process id and the start time in nanoseconds. The
/// units done again are the head's last unit, or the journal tail's when it is later, minus the restored unit.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if `open.json` cannot be read, and [`RunsError::Io`] if a stretch file of
/// the live folder cannot be read.
pub fn join(chain: &Chain, restore: Option<&Restore>, live: &Live) -> Result<Joined, RunsError> {
  let run = *live.run();
  let open = read_open(live.dir())?.map(|open| open.attempt);

  let in_chain = chain
    .links
    .iter()
    .filter_map(|link| link.attempt().map(|attempt| attempt.number))
    .max();
  let number = in_chain.max(open).unwrap_or(0) + 1;

  let head = chain.head();
  let head_seq = chain.links.iter().rev().find_map(Link::seq).map(|(_, last)| last);
  let head_units = chain
    .links
    .iter()
    .rev()
    .find_map(Link::units)
    .map_or(0, |(_, last)| last);
  let tail_units = tail_units(live, head_seq)?;

  let restored = restore.map(Restore::parent);
  let done = head_units.max(tail_units);

  Ok(Joined {
    run,
    attempt: Attempt {
      number,
      id: attempt_id(&run),
      restored,
    },
    ordinal: head.map_or(0, |head| head.ordinal + 1),
    previous: head.map(|head| Ref {
      key: head.key,
      output: head.output,
    }),
    after: head.map(|head| head.key),
    next_seq: head_seq.map_or(0, |last| last + 1),
    head_seq,
    lost_units: done.saturating_sub(restored.map_or(0, |parent| parent.unit)),
    tail_attempt: open.unwrap_or(number - 1),
  })
}

/// The most units a line of the live folder's journal carries past `head_seq`: work done since the head. A whole line
/// that is not an event is skipped.
///
/// # Errors
///
/// [`RunsError::Io`] if a stretch file cannot be read.
fn tail_units(live: &Live, head_seq: Option<u64>) -> Result<u64, RunsError> {
  let files = list(live.dir())?;
  let mut most = 0;

  for path in files.events.iter().chain(files.lost.iter().map(|(_, path)| path)) {
    let bytes = read_or_empty(path)?;

    for line in parse_lines_skipping(&bytes, path) {
      if head_seq.is_none_or(|head| line.seq > head) {
        most = most.max(line.u);
      }
    }
  }

  Ok(most)
}

/// 16 hex digits of BLAKE3 over the run key, the host name, the process id and the start time in nanoseconds.
fn attempt_id(run: &Key) -> AttemptId {
  let nanos = std::time::SystemTime::now()
    .duration_since(std::time::UNIX_EPOCH)
    .map_or(0, |elapsed| elapsed.as_nanos());

  let mut hasher = blake3::Hasher::new();
  hasher.update(run.as_bytes());
  hasher.update(host_name().as_bytes());
  hasher.update(&std::process::id().to_le_bytes());
  hasher.update(&nanos.to_le_bytes());

  // A digest has 32 bytes, so its first eight are always there.
  AttemptId::from_bytes(
    hasher
      .finalize()
      .as_bytes()
      .first_chunk::<8>()
      .copied()
      .unwrap_or_default(),
  )
}

/// `key`'s artifact when the store can have it with `output`.
///
/// # Errors
///
/// The store's errors.
fn verified(store: &Store, key: &Key, output: &Key) -> Result<Option<Artifact>, RunsError> {
  Ok(store.get(key)?.filter(|artifact| artifact.manifest.output == *output))
}
