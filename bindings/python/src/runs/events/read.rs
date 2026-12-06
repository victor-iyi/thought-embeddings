//! One event read off the log, owned, and the columns of a list of them.
//!
//! # Examples
//!
//! Shown in use by `tests/runtime/test_aio.py::test_events_table_columns_equal_the_iterated_events`.

use serde_json::Value;
use the::runs::reader::{ReadLine, Source};

use super::filter::EVENT_KINDS;

/// One event, read off the run's log, owned so it can cross threads.
#[derive(Clone)]
pub(super) struct Read {
  /// The sequence number.
  pub(super) seq: u64,
  /// Unix seconds.
  pub(super) t: f64,
  /// Units done.
  pub(super) u: u64,
  /// The kind.
  pub(super) kind: &'static str,
  /// The line as the journal holds it.
  pub(super) data: Value,
  /// The attempt that wrote it.
  pub(super) attempt: u32,
  /// Whether a later attempt did its work again.
  pub(super) lost: bool,
  /// Where it was read: an artifact's key, or `journal`.
  pub(super) source: String,
}

/// `line` as an owned event.
///
/// # Errors
///
/// A line that does not encode, as a message.
pub(super) fn read(line: &ReadLine) -> Result<Read, String> {
  let bytes = line.line.encode().map_err(|error| crate::error::with_causes(&error))?;
  let data = serde_json::from_slice(&bytes).map_err(|error| crate::error::with_causes(&error))?;

  Ok(Read {
    seq: line.line.seq,
    t: line.line.t,
    u: line.line.u,
    kind: line.line.event.kind().name(),
    data,
    attempt: line.attempt,
    lost: line.lost,
    source: match line.source {
      Source::Artifact(key) => key.to_hex(),
      Source::Journal => "journal".to_owned(),
    },
  })
}

/// The columns of `Events.table`.
pub(super) struct Columns {
  /// Sequence numbers.
  pub(super) seq: Vec<u64>,
  /// Unix seconds.
  pub(super) t: Vec<f64>,
  /// Units done.
  pub(super) u: Vec<u64>,
  /// Kinds, as indices into `EVENT_KINDS`.
  pub(super) kind: Vec<u8>,
  /// Attempts.
  pub(super) attempt: Vec<u32>,
  /// 1 where a later attempt did the work again.
  pub(super) lost: Vec<u8>,
}

/// The columns of `reads`, in order.
pub(super) fn columns<'a>(reads: impl ExactSizeIterator<Item = &'a Read>) -> Columns {
  let count = reads.len();
  let mut columns = Columns {
    seq: Vec::with_capacity(count),
    t: Vec::with_capacity(count),
    u: Vec::with_capacity(count),
    kind: Vec::with_capacity(count),
    attempt: Vec::with_capacity(count),
    lost: Vec::with_capacity(count),
  };

  for read in reads {
    let code = EVENT_KINDS.iter().position(|kind| *kind == read.kind).unwrap_or(0);

    columns.seq.push(read.seq);
    columns.t.push(read.t);
    columns.u.push(read.u);
    columns.kind.push(u8::try_from(code).unwrap_or(u8::MAX));
    columns.attempt.push(read.attempt);
    columns.lost.push(u8::from(read.lost));
  }

  columns
}
