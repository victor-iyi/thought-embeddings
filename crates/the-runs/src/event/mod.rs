//! The event schema of a run's stream (`the.run.events/1`): one JSON object per line, every line with its kind,
//! sequence number, time and units done.
//!
//! The stream is honest by type. [`Event::Score`] is the only variant that holds a scorecard, it holds Verdict's
//! JSON as it arrived with the scorecard's key beside it, and the journal writes it only through
//! [`EventSink::score`](crate::journal::EventSink::score). Scalar names are a closed set ([`ScalarName`]). A score's
//! role has one value, [`ScoreRole::Validation`]: held-out numbers are never in a run's stream.

mod line;
mod open;
mod scalar;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_store::{Closed, Key};

pub use line::{LINE_LIMIT, Line};
pub use open::{Fold, Host, Open};
pub use scalar::ScalarName;

use crate::AttemptId;
use crate::artifacts::StatePart;
use crate::control::Request;
use crate::live::State;

/// The schema name every `open` event carries; it changes on a breaking change.
pub const SCHEMA: &str = "the.run.events/1";

/// One event of a run's stream. The kind is the line's `k` field.
///
/// Read lines with [`Line::parse`], never with `serde_json` alone: a score's card is kept as the bytes Verdict wrote,
/// which only [`Line::parse`] can hand back.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "k", rename_all = "snake_case")]
pub enum Event {
  /// The run opened: who, what, on which build and device. The first line of a first attempt.
  Open(Box<Open>),
  /// The run entered a phase; `detail` holds what that phase reports (shapes planned, cached, tuned).
  Phase {
    /// Which phase.
    phase: Phase,
    /// What the phase reports, as it reports it.
    #[serde(flatten)]
    detail: serde_json::Map<String, serde_json::Value>,
  },
  /// Training diagnostics at this unit. A non-finite value is written as `null` and read back as NaN.
  Scalars {
    /// The epoch, when the program has one.
    epoch: Option<u64>,
    /// The values, by name.
    #[serde(with = "nullable")]
    v: BTreeMap<ScalarName, f64>,
  },
  /// Counts since the run started, by name.
  Counter {
    /// The counts.
    v: BTreeMap<String, u64>,
  },
  /// A whole Verdict scorecard with its key: the only way a score enters the stream.
  Score {
    /// Always validation.
    role: ScoreRole,
    /// Why it was computed.
    purpose: Purpose,
    /// What was scored, as the program names it.
    label: String,
    /// The scorecard artifact's key.
    scorecard: Key,
    /// The JSON Verdict serialised, byte for byte.
    card: Box<RawValue>,
  },
  /// The selection rule saw a score: the score event it points at, that scorecard's key, its selection value and
  /// the metric that value is.
  Selection {
    /// The `seq` of the score event.
    of: u64,
    /// The scorecard's key; the value is never written without it.
    scorecard: Key,
    /// The selection scalar.
    value: f64,
    /// Whether it is the best so far.
    best: bool,
    /// The card's metric the value was read from, as Verdict names it (`{"metric": "rank_percentile"}`). A line
    /// written before the field existed has none, and is written back the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    metric: Option<serde_json::Value>,
  },
  /// A state was published.
  State {
    /// The state's key.
    state: Key,
    /// Its output hash.
    output: Key,
    /// The weights digest of the model it holds.
    weights: Key,
    /// The unit it holds (a best holds an earlier unit than the line's `u`).
    unit: u64,
    /// Which part it holds.
    part: StatePart,
    /// Its size on disk.
    bytes: u64,
    /// How long the publish took.
    wall_ms: u64,
    /// Why it was published.
    why: Why,
  },
  /// A segment was sealed: its ordinal, the last `seq` it holds, its key and output hash.
  Sealed {
    /// The segment's ordinal.
    ordinal: u64,
    /// The last sequence number it holds.
    upto: u64,
    /// Its key.
    segment: Key,
    /// Its output hash.
    output: Key,
  },
  /// A control request was answered.
  Control {
    /// What was asked.
    request: Request,
    /// Who asked.
    from: Origin,
    /// The run's state once it was answered.
    state: State,
  },
  /// A new attempt joined the chain: after which segment it seals, and what it restored (`None`: the beginning).
  Resume {
    /// The attempt's number.
    attempt: u32,
    /// The attempt's id.
    id: AttemptId,
    /// The head it seals after; `None` for an empty chain.
    after: Option<Key>,
    /// What it restored; `None` for the beginning.
    restored: Option<Parent>,
    /// The units that will be done again.
    lost_units: u64,
    /// What stayed the same since the attempt before.
    same: Same,
  },
  /// Selection was frozen: the best state and the packed counts before selection.
  Frozen {
    /// The state selection chose.
    best: Best,
    /// Readings packed by role before selection.
    packed_before_selection: [u64; 4],
  },
  /// Something a reader should know, by code.
  Warn {
    /// A short stable code.
    code: String,
    /// The text for people.
    text: String,
  },
  /// A free note.
  Note {
    /// The note.
    text: String,
  },
  /// One aggregated line of a program with many small steps. A non-finite value is written as `null`.
  Episode {
    /// The values, by name.
    #[serde(with = "nullable")]
    v: BTreeMap<String, f64>,
  },
  /// The run ended.
  End {
    /// How it ended.
    state: State,
    /// The record's key, once published.
    run: Option<Key>,
    /// The record's output hash.
    output: Option<Key>,
    /// The error, when it failed.
    error: Option<String>,
  },
}

impl Event {
  /// The kind written as the line's `k`.
  #[must_use]
  pub const fn kind(&self) -> EventKind {
    match self {
      Event::Open(_) => EventKind::Open,
      Event::Phase { .. } => EventKind::Phase,
      Event::Scalars { .. } => EventKind::Scalars,
      Event::Counter { .. } => EventKind::Counter,
      Event::Score { .. } => EventKind::Score,
      Event::Selection { .. } => EventKind::Selection,
      Event::State { .. } => EventKind::State,
      Event::Sealed { .. } => EventKind::Sealed,
      Event::Control { .. } => EventKind::Control,
      Event::Resume { .. } => EventKind::Resume,
      Event::Frozen { .. } => EventKind::Frozen,
      Event::Warn { .. } => EventKind::Warn,
      Event::Note { .. } => EventKind::Note,
      Event::Episode { .. } => EventKind::Episode,
      Event::End { .. } => EventKind::End,
    }
  }
}

/// The kind of an [`Event`], named as a line's `k` names it (`open`, `scalars`, ...), in the order of [`Event`]'s
/// variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
#[closed(kind = "event kind")]
pub enum EventKind {
  /// [`Event::Open`].
  Open,
  /// [`Event::Phase`].
  Phase,
  /// [`Event::Scalars`].
  Scalars,
  /// [`Event::Counter`].
  Counter,
  /// [`Event::Score`].
  Score,
  /// [`Event::Selection`].
  Selection,
  /// [`Event::State`].
  State,
  /// [`Event::Sealed`].
  Sealed,
  /// [`Event::Control`].
  Control,
  /// [`Event::Resume`].
  Resume,
  /// [`Event::Frozen`].
  Frozen,
  /// [`Event::Warn`].
  Warn,
  /// [`Event::Note`].
  Note,
  /// [`Event::Episode`].
  Episode,
  /// [`Event::End`].
  End,
}

/// Every kind this version reads, as a line names it; a line of any other kind is skipped.
pub const KINDS: [&str; EventKind::ALL.len()] = EventKind::NAMES;

/// The phases of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
  /// Inputs are prepared.
  Prepare,
  /// Kernels are compiled and tuned.
  Warm,
  /// Updates run.
  Train,
  /// A validation evaluation runs.
  Evaluate,
  /// Selection is frozen and the record is written.
  Finish,
}

/// The only role a score in a run's stream can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreRole {
  /// Scored on the validation subjects.
  Validation,
}

/// Why a score was computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
  /// It feeds the selection rule.
  Selection,
  /// It is drawn for people and feeds nothing.
  Monitor,
}

/// Why a state was published.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
  /// The checkpoint cadence passed.
  Cadence,
  /// Someone asked to seal now.
  Request,
  /// The run pauses.
  Pause,
  /// The run stops.
  Stop,
  /// The run ended.
  End,
  /// A new best, weights only; always followed by the full state it rode with.
  Best,
}

/// Who sent a control request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
  /// The `the` binary.
  Cli,
  /// The Python package.
  Python,
  /// The dashboard.
  Dashboard,
  /// A request left on the tier for a claim.
  Tier,
  /// An interrupt.
  Signal,
}

/// What an attempt restored: the segment, its ordinal, the state it names and that state's unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent {
  /// The segment's key.
  pub segment: Key,
  /// Its ordinal.
  pub ordinal: u64,
  /// The state restored.
  pub state: Key,
  /// The unit that state holds.
  pub unit: u64,
}

/// What stayed the same between an attempt and the one before.
#[expect(
  clippy::struct_excessive_bools,
  reason = "the event writes four independent flags, by name"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Same {
  /// The same machine.
  pub machine: bool,
  /// The same build.
  pub build: bool,
  /// The same device.
  pub device: bool,
  /// The same tuning state.
  pub tuning: bool,
}

/// The state selection chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Best {
  /// The unit it holds.
  pub unit: u64,
  /// Its key.
  pub state: Key,
}

/// Writes a map of floats with every non-finite value as `null`, and reads `null` back as NaN.
mod nullable {
  use std::collections::BTreeMap;

  use serde::{Deserialize, Deserializer, Serialize, Serializer};

  /// Writes `values`, a non-finite one as `null`.
  pub(super) fn serialize<K: Serialize + Ord, S: Serializer>(
    values: &BTreeMap<K, f64>,
    serializer: S,
  ) -> Result<S::Ok, S::Error> {
    serializer.collect_map(
      values
        .iter()
        .map(|(name, value)| (name, value.is_finite().then_some(*value))),
    )
  }

  /// Reads a map whose `null` values are NaN.
  pub(super) fn deserialize<'de, K: Deserialize<'de> + Ord, D: Deserializer<'de>>(
    deserializer: D,
  ) -> Result<BTreeMap<K, f64>, D::Error> {
    let values = BTreeMap::<K, Option<f64>>::deserialize(deserializer)?;

    Ok(
      values
        .into_iter()
        .map(|(name, value)| (name, value.unwrap_or(f64::NAN)))
        .collect(),
    )
  }
}
