//! A line of the stream: an event with its sequence number, time and units, written as one JSON object.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::value::RawValue;
use the_store::Key;

use super::{Event, EventKind, Purpose, ScoreRole};
use crate::error::RunsError;

// Big enough for a scorecard with per-query rows of a few thousand queries; small enough that a reader never
// holds an unbounded line.
/// The most bytes one line may take, newline included.
pub const LINE_LIMIT: usize = 8 << 20;

/// A line: the event and where it sits.
#[derive(Clone, Debug)]
pub struct Line {
  /// Dense from 0 per run, across attempts and segments.
  pub seq: u64,
  /// Unix seconds.
  pub t: f64,
  /// Units done.
  pub u: u64,
  /// The event.
  pub event: Event,
}

// A second, typed pass reads the event. One pass through `#[serde(flatten)]` would buffer the whole line into
// serde's intermediate tree first, which costs more than this pass's scan, which allocates nothing.
/// The four fields every line carries.
#[derive(Deserialize)]
struct Head<'a> {
  /// The kind, borrowed from the line (a kind holds no escape).
  #[serde(borrow)]
  k: Cow<'a, str>,
  /// The sequence number.
  seq: u64,
  /// Unix seconds.
  t: f64,
  /// Units done.
  u: u64,
}

/// A score line's own fields, its card kept as the bytes it holds.
#[derive(Deserialize)]
struct ScoreFields<'a> {
  /// Always validation.
  role: ScoreRole,
  /// Why it was computed.
  purpose: Purpose,
  /// What was scored.
  label: String,
  /// The scorecard's key.
  scorecard: Key,
  /// Verdict's JSON.
  #[serde(borrow)]
  card: &'a RawValue,
}

impl Line {
  /// The line as written to the journal: one JSON object, `k`, `seq`, `t` and `u` first, and a newline.
  ///
  /// # Errors
  ///
  /// [`RunsError::Encode`] if the event does not serialise, and [`RunsError::LineTooLong`] past [`LINE_LIMIT`].
  pub fn encode(&self) -> Result<Vec<u8>, RunsError> {
    let body = serde_json::to_vec(&self.event).map_err(RunsError::Encode)?;
    let t = serde_json::to_string(&self.t).map_err(RunsError::Encode)?;
    let head = format!(r#","seq":{},"t":{t},"u":{}"#, self.seq, self.u);

    // `{"k":"<kind>"` opens every event, and a kind holds no quote: the fields go right after it.
    let tag = format!(r#"{{"k":"{}""#, self.event.kind());
    let Some(rest) = body.strip_prefix(tag.as_bytes()) else {
      return Err(RunsError::Writer(format!(
        "an event of kind {} did not open with its tag",
        self.event.kind()
      )));
    };

    let mut line = Vec::with_capacity(body.len() + head.len() + 1);
    line.extend_from_slice(tag.as_bytes());
    line.extend_from_slice(head.as_bytes());
    line.extend_from_slice(rest);
    line.push(b'\n');

    if line.len() > LINE_LIMIT {
      return Err(RunsError::LineTooLong {
        bytes: line.len(),
        limit: LINE_LIMIT,
      });
    }

    Ok(line)
  }

  /// Reads one line (without its newline); `None` for a kind this version does not know, which a reader skips.
  ///
  /// A score's card is handed back as the bytes the line holds.
  ///
  /// # Errors
  ///
  /// The parser's error for a line that is not a well-formed event of a known kind.
  pub fn parse(text: &str) -> Result<Option<Line>, serde_json::Error> {
    let head: Head<'_> = serde_json::from_str(text)?;

    let Some(kind) = EventKind::from_name(&head.k) else {
      return Ok(None);
    };

    let event = if kind == EventKind::Score {
      let fields: ScoreFields<'_> = serde_json::from_str(text)?;

      Event::Score {
        role: fields.role,
        purpose: fields.purpose,
        label: fields.label,
        scorecard: fields.scorecard,
        card: fields.card.to_owned(),
      }
    } else {
      let mut event: Event = serde_json::from_str(text)?;

      // A phase keeps every field it does not name, the line's own four among them.
      if let Event::Phase { detail, .. } = &mut event {
        for field in ["seq", "t", "u"] {
          detail.remove(field);
        }
      }

      event
    };

    Ok(Some(Line {
      seq: head.seq,
      t: head.t,
      u: head.u,
      event,
    }))
  }
}
