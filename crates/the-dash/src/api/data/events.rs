//! An events read: every event with samples in one stream whose extent overlaps a range, placed on the stream's clock,
//! with the text it presents (a word's word, a sentence's sentence, a trial's label).

use serde_json::{Value, json};
use the_ir::layout::{NO_TEXT, event, event_text, extent};
use the_ir::{ContentId, EventKind, Recording};

use super::timeline::Timeline;
use crate::error::DashError;

// A page shows a few hundred events across its lanes; ten minutes of natural reading holds a few thousand.
/// The most events one read sends; the reply says when it stopped there.
pub(crate) const MAX_EVENTS: usize = 5000;

/// The events of stream `stream` overlapping `[t0, t1)`, by onset, at most [`MAX_EVENTS`]; only `kinds` when given.
///
/// # Errors
///
/// The IR's errors for tables that do not read.
pub(super) fn read(
  recording: &Recording,
  stream: usize,
  clock: &Timeline,
  (t0, t1): (f64, f64),
  kinds: Option<&[EventKind]>,
) -> Result<Value, DashError> {
  let (events, texts, extents) = (recording.events()?, recording.event_texts()?, recording.extents()?);

  #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
  let mut found: Vec<(f64, f64, usize)> = extents
    .iter()
    .filter(|row| extent::stream(row) == stream)
    .filter(|row| {
      kinds.is_none_or(|kinds| {
        events
          .get(extent::event(row))
          .and_then(event::kind)
          .is_some_and(|kind| kinds.contains(&kind))
      })
    })
    .filter_map(|row| {
      let onset = clock.time(extent::span(row), row[extent::ONSET] as f64)?;
      let duration = row[extent::DURATION] as f64 / clock.rate_hz;

      (onset < t1 && onset + duration > t0).then_some((onset, duration, extent::event(row)))
    })
    .collect();

  found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));

  let total = found.len();
  let text = |id: u64| {
    (id != NO_TEXT)
      .then(|| recording.texts().get(ContentId(id)).map(|(_, text)| text))
      .flatten()
  };

  let listed: Vec<Value> = found
    .into_iter()
    .take(MAX_EVENTS)
    .filter_map(|(onset, duration, row)| {
      let kind = event::kind(events.get(row)?)?;
      let named = texts.get(row).copied().unwrap_or([NO_TEXT; event_text::WIDTH]);

      // A word-level event shows its word; anything else the text it presents.
      let shown = match kind {
        EventKind::Word | EventKind::Fixation | EventKind::WordOnset => {
          text(named[event_text::WORD]).or_else(|| text(named[event_text::TEXT]))
        }
        EventKind::Sentence | EventKind::Trial => text(named[event_text::TEXT]),
      };

      Some(
        json!({ "event": row, "kind": kind, "t": onset, "duration": duration, "text": shown,
        "parent": event::parent(events.get(row)?) }),
      )
    })
    .collect();

  Ok(json!({ "t0": t0, "t1": t1, "events": listed, "total": total, "truncated": total > MAX_EVENTS }))
}
