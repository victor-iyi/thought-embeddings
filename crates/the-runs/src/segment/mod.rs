//! Segments: the commit records of a run. Each closes one stretch of the journal, names the state published just
//! before it and the segment before it, and is found by key alone ([`chain`]).
//!
//! ```text
//! train.segment/
//!   segment.json              ordinal, attempt, sequence numbers, units, the state and best state by key and output
//!                             hash, the segment before by key and output hash, why
//!   events.jsonl.zst          the journal stretch it closes
//!   system.jsonl.zst          device samples of the same span
//!   lost/attempt-N.jsonl.zst  the journal's tail of an attempt before, kept as lost work
//! ```

pub mod chain;
mod publish;

use serde::{Deserialize, Serialize};
use the_store::Key;

pub use chain::{Joined, Restore};
pub use publish::publish_segment;

use crate::artifacts::StatePart;
use crate::event::Why;
use chain::Attempt;

/// The schema of `segment.json`.
pub const SEGMENT_SCHEMA: &str = "the.segment/1";

/// The description file of a segment.
pub const SEGMENT_JSON: &str = "segment.json";

/// A segment's events file.
pub const EVENTS: &str = "events.jsonl.zst";

/// A segment's system file.
pub const SYSTEM: &str = "system.jsonl.zst";

/// The folder of the lost tails a segment keeps.
pub const LOST_DIR: &str = "lost";

/// The path of attempt `number`'s lost tail inside a segment.
#[must_use]
pub fn lost_path(number: u32) -> String {
  format!("{LOST_DIR}/attempt-{number}.jsonl.zst")
}

/// An artifact named by key and output hash: a link checks both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ref {
  /// The key.
  pub key: Key,
  /// The output hash it held.
  pub output: Key,
}

/// A state a segment names: by key and output hash, with the unit it holds and its part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateRef {
  /// The state's key.
  pub key: Key,
  /// Its output hash.
  pub output: Key,
  /// The unit it holds.
  pub unit: u64,
  /// Its part.
  pub part: StatePart,
}

/// `segment.json`: what a segment closes and what it names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentFile {
  /// [`SEGMENT_SCHEMA`].
  pub schema: String,
  /// The run's key.
  pub run: Key,
  /// Its place in the chain.
  pub ordinal: u64,
  /// The attempt that sealed it, and what that attempt restored.
  pub attempt: Attempt,
  /// The first and last sequence numbers of its events.
  pub seq: (u64, u64),
  /// The fewest and most units its events carry.
  pub units: (u64, u64),
  /// The state published just before it, if any.
  pub state: Option<StateRef>,
  /// The best state that rode along, if any.
  pub best: Option<StateRef>,
  /// The segment before it; `None` at ordinal 0.
  pub previous: Option<Ref>,
  /// Why it was sealed.
  pub why: Why,
  /// The attempts whose lost tails it keeps under `lost/`.
  pub lost: Vec<u32>,
}
