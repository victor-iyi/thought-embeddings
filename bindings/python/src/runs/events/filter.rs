//! The kinds of event a run writes, and the filter that picks which of them an iterator yields.
//!
//! # Examples
//!
//! Shown in use by `tests/runs/test_runs.py::test_events_read_in_order_and_filtered_by_kind`.

use the::runs::event::EventKind;
use the::runs::reader::ReadLine;

use crate::choice::Choice;

/// The kinds of event a run writes, in the schema's order.
pub(super) const EVENT_KINDS: [&str; the::runs::event::KINDS.len()] = the::runs::event::KINDS;

// `Events.table` holds each kind as its index into `EVENT_KINDS`, one byte.
const _: () = assert!(
  EVENT_KINDS.len() <= u8::MAX as usize,
  "an event kind's code must fit in one byte"
);

/// Which events an iterator yields: those after a sequence number, of some kinds.
#[derive(Clone)]
pub(crate) struct EventFilter {
  /// Only events with a larger sequence number; `None` for all.
  after: Option<u64>,
  /// Only these kinds; `None` for all.
  kinds: Option<Vec<EventKind>>,
}

impl EventFilter {
  /// The filter for `after` (negative for all) and `kinds`, each already read as an [`EventKind`] at the boundary.
  pub(crate) fn new(after: i64, kinds: Option<Vec<Choice<EventKind>>>) -> Self {
    Self {
      after: u64::try_from(after).ok(),
      kinds: kinds.map(|kinds| kinds.into_iter().map(|Choice(kind)| kind).collect()),
    }
  }

  /// Whether `line` passes.
  pub(super) fn admits(&self, line: &ReadLine) -> bool {
    self.after.is_none_or(|after| line.line.seq > after)
      && self
        .kinds
        .as_ref()
        .is_none_or(|kinds| kinds.contains(&line.line.event.kind()))
  }
}
