//! The uploader's queue: segments in chain order, a few states (a stop or end state is never dropped, a pause state
//! only for a newer pause state), the end's record and report, and what the thread has found so far.

use std::collections::{BTreeSet, VecDeque};

use serde::Serialize;
use the_store::Key;

use super::{StateKind, Superseded};
use crate::event::Event;

// A segment is never dropped from the middle of the queue: the tier must never hold one without those before it. A
// queue this long means the tier has failed for weeks; later segments are then left for the next attempt's walk.
/// The most segments that wait at once.
pub(super) const SEGMENTS_QUEUED: usize = 1 << 10;

/// The most states that wait at once, the one being pushed included, unless a pause, stop or end state arrives.
pub(super) const STATES_QUEUED: usize = 2;

// Never enforced by dropping a state: pause and cadence states never hold more than `STATES_QUEUED` places, and an
// attempt publishes at most one stop state and one end state, since either one closes it (a pause parks it, and a
// parked run continues). Past this the lifecycle broke its order: it is said in a warning, and the segment queue's
// bound, which every state rides on, still holds.
/// The most states that wait at once when the lifecycle keeps its order.
pub(super) const STATES_HELD: usize = 4;

/// The most warnings kept until the lifecycle takes them; later ones are counted only.
pub(super) const WARNINGS_KEPT: usize = 64;

/// A state waiting to be pushed after the segment that names it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Waiting {
  /// The state.
  pub(super) state: Key,
  /// Why it was published.
  pub(super) kind: StateKind,
  /// The best state it names, pushed before it once.
  pub(super) best: Option<Key>,
}

/// One push the thread makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Item {
  /// A segment.
  Segment(Key),
  /// A best state, before the state that names it.
  Best(Key),
  /// A state.
  State(Key),
  /// The record.
  Record(Key),
  /// The report.
  Report(Key),
}

/// What the uploader did, by count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
  /// Artifacts the tier lacked and now holds.
  pub uploaded: u64,
  /// Artifacts the tier already held with our output.
  pub same: u64,
  /// Pushes that failed and wait for a retry.
  pub failed: u64,
  /// Cadence states not pushed: `tier_every` passed them over, or two states waited already.
  pub passed_over: u64,
  /// Queued states taken out of the queue for a newer one.
  pub replaced: u64,
  /// States the tier holds with another output: corruption, since a state's key holds its attempt.
  pub corrupt: u64,
  /// Segments not queued because the queue was full or one before them could not be pushed; the next attempt's walk
  /// hands them over again.
  pub deferred: u64,
}

/// Everything the lifecycle's calls and the thread share.
#[expect(
  clippy::struct_excessive_bools,
  reason = "each flag is one independent fact the thread and the lifecycle read under one lock"
)]
#[derive(Debug, Default)]
pub(super) struct Queue {
  /// Segments to push, in chain order; the first may be a retry.
  pub(super) segments: VecDeque<Key>,
  /// States to push, oldest first.
  pub(super) states: VecDeque<Waiting>,
  /// The record and the report, pushed once everything before is.
  pub(super) finish: Option<(Key, Option<Key>)>,
  /// Whether the record went up.
  pub(super) record_done: bool,
  /// The push that failed last, tried first next time.
  pub(super) retry: Option<Item>,
  /// The push in progress.
  pub(super) in_flight: Option<Item>,
  /// Something arrived since the thread last stopped.
  pub(super) fresh: bool,
  /// The thread waits with nothing it can do.
  pub(super) idle: bool,
  /// The uploader is closing: one last try, then the thread leaves.
  pub(super) closing: bool,
  /// A segment could not be queued: later ones are not queued either.
  pub(super) deferring: bool,
  /// Cadence states seen, for `tier_every`.
  pub(super) cadence: u32,
  /// Best states already pushed.
  pub(super) bests: BTreeSet<Key>,
  /// Set once another worker published a segment or the record first.
  pub(super) superseded: Option<Superseded>,
  /// Counts.
  pub(super) counts: Counts,
  /// Warnings the lifecycle has not taken yet.
  pub(super) warnings: VecDeque<Event>,
}

impl Queue {
  /// The next push: a retry first, then segments in order, then a state (its best first), then the record and the
  /// report. `None` when nothing is left or the run was superseded.
  pub(super) fn next(&self) -> Option<Item> {
    if self.superseded.is_some() {
      return None;
    }

    if let Some(retry) = self.retry {
      return Some(retry);
    }

    if let Some(segment) = self.segments.front() {
      return Some(Item::Segment(*segment));
    }

    if let Some(waiting) = self.states.front() {
      return Some(match waiting.best {
        Some(best) if !self.bests.contains(&best) => Item::Best(best),
        _ => Item::State(waiting.state),
      });
    }

    match self.finish {
      Some((record, _)) if !self.record_done => Some(Item::Record(record)),
      Some((_, Some(report))) => Some(Item::Report(report)),
      _ => None,
    }
  }

  /// Takes `item` off the queue once it is done (pushed, or given up).
  pub(super) fn done(&mut self, item: Item) {
    if self.retry == Some(item) {
      self.retry = None;
    }

    match item {
      Item::Segment(key) => {
        if self.segments.front() == Some(&key) {
          self.segments.pop_front();
        }
      }
      Item::Best(key) => {
        self.bests.insert(key);
      }
      Item::State(key) => self.states.retain(|waiting| waiting.state != key),
      Item::Record(_) => self.record_done = true,
      Item::Report(_) => {
        if let Some((_, report)) = &mut self.finish {
          *report = None;
        }
      }
    }
  }

  /// Queues a state. Past [`STATES_QUEUED`], any state first replaces the oldest queued cadence state; a cadence state
  /// that finds none is passed over, a pause state replaces the oldest queued pause state (the newer one supersedes it
  /// for resuming), and a stop or end state is never dropped. The state being pushed or retried stays.
  pub(super) fn enqueue(&mut self, waiting: Waiting) {
    if self.states.len() < STATES_QUEUED {
      self.states.push_back(waiting);
      return;
    }

    let pinned = [self.in_flight, self.retry];
    let movable = |queued: &Waiting, kind: StateKind| {
      queued.kind == kind
        && !pinned.contains(&Some(Item::State(queued.state)))
        && !pinned.contains(&Some(Item::Best(queued.state)))
    };

    if let Some(at) = self
      .states
      .iter()
      .position(|queued| movable(queued, StateKind::Cadence))
    {
      self.replace(at);
      self.states.push_back(waiting);

      return;
    }

    match waiting.kind {
      StateKind::Cadence => {
        self.counts.passed_over += 1;
        self.warn(
          "state_not_pushed",
          format!(
            "cadence state {} was not pushed: no queued state can make way for it",
            waiting.state
          ),
        );

        return;
      }
      StateKind::Pause => {
        if let Some(at) = self.states.iter().position(|queued| movable(queued, StateKind::Pause)) {
          self.replace(at);
        }
      }
      StateKind::Stop | StateKind::End => {}
    }

    self.states.push_back(waiting);

    if self.states.len() > STATES_HELD {
      self.warn(
        "states_held",
        format!(
          "{} states wait for the tier, more than the {STATES_HELD} one attempt publishes in order",
          self.states.len()
        ),
      );
    }
  }

  /// Takes the queued state at `at` out for a newer one, counting and saying so.
  fn replace(&mut self, at: usize) {
    if let Some(gone) = self.states.remove(at) {
      self.counts.replaced += 1;
      self.warn(
        "state_not_pushed",
        format!(
          "state {} was not pushed: a newer state replaced it in the queue",
          gone.state
        ),
      );
    }
  }

  /// Keeps a warning for the lifecycle's journal, while there is room.
  pub(super) fn warn(&mut self, code: &str, text: String) {
    tracing::warn!(code, %text, "uploader");

    if self.warnings.len() < WARNINGS_KEPT {
      self.warnings.push_back(Event::Warn {
        code: format!("upload_{code}"),
        text,
      });
    }
  }
}

#[cfg(test)]
mod tests;
