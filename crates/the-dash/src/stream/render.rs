//! A stream's messages rendered as the event-stream format writes them, into frames cut only between messages. A line
//! the tail read is rendered once for every stream that carries its run; each stream adds only its own `id:` field.

use std::io::Write as _;

use axum::body::Bytes;
use the_store::Key;

use super::{BATCH_BYTES, Message, Positions};
use crate::api::Source;

/// Messages rendered into frames of at most [`BATCH_BYTES`], cut only between messages.
#[derive(Debug, Default)]
pub(super) struct Batch {
  /// The frames cut so far.
  frames: Vec<Bytes>,
  /// The frame being filled.
  current: Vec<u8>,
}

impl Batch {
  /// Renders one message with `render`; when it takes the frame past [`BATCH_BYTES`], what came before it is cut
  /// off as a frame first.
  pub(super) fn push(&mut self, render: impl FnOnce(&mut Vec<u8>)) {
    let at = self.current.len();
    render(&mut self.current);

    if self.current.len() > BATCH_BYTES && at > 0 {
      let rest = self.current.split_off(at);
      self
        .frames
        .push(Bytes::from(std::mem::replace(&mut self.current, rest)));
    }
  }

  /// Every frame, the last one included.
  pub(super) fn finish(mut self) -> Vec<Bytes> {
    if !self.current.is_empty() {
      self.frames.push(Bytes::from(self.current));
    }

    self.frames
  }
}

/// The id of a stream's message: each run's short id and the newest `seq` sent of it.
#[cfg(test)]
pub(super) fn event_id(positions: &Positions) -> String {
  positions
    .iter()
    .filter_map(|(run, at)| at.map(|seq| format!("{}:{seq}", the_runs::pins::id(run))))
    .collect::<Vec<_>>()
    .join(",")
}

/// Renders one line of `run` as a `line` message.
pub(super) fn write_line(buffer: &mut Vec<u8>, positions: &Positions, run: Key, seq: u64, source: &Source, text: &str) {
  write_id(buffer, positions);
  write_line_body(buffer, run, seq, source, text);
}

/// What every stream sends alike of one line of `run`: its `line` message but the `id:` field, rendered once for all
/// the streams that carry `run`.
pub(super) fn line_body(run: Key, seq: u64, source: &Source, text: &str) -> Bytes {
  let mut body = Vec::new();
  write_line_body(&mut body, run, seq, source, text);

  Bytes::from(body)
}

/// Renders one line's `line` message from `body`, its [`line_body`]: the stream's own `id:` field, then the bytes
/// every stream shares.
pub(super) fn write_shared_line(buffer: &mut Vec<u8>, positions: &Positions, body: &[u8]) {
  write_id(buffer, positions);
  buffer.extend_from_slice(body);
}

/// Renders the `id:` field of a stream's message: [`event_id`], written straight into `buffer`.
fn write_id(buffer: &mut Vec<u8>, positions: &Positions) {
  buffer.extend_from_slice(b"id: ");

  for (at, (run, seq)) in positions
    .iter()
    .filter_map(|(run, at)| at.map(|seq| (run, seq)))
    .enumerate()
  {
    if at > 0 {
      buffer.push(b',');
    }

    // Writing into a vector cannot fail.
    let _ = write!(buffer, "{}:{seq}", the_runs::pins::id(run));
  }

  buffer.push(b'\n');
}

/// Renders what follows a `line` message's `id:` field.
fn write_line_body(buffer: &mut Vec<u8>, run: Key, seq: u64, source: &Source, text: &str) {
  let source = serde_json::to_string(source).unwrap_or_else(|_| "null".to_owned());
  let data = format!(r#"{{"run":"{run}","seq":{seq},"source":{source},"line":{text}}}"#);

  buffer.extend_from_slice(b"event: line\n");
  write_data(buffer, &data);
}

/// Renders a `runs`, `now`, `jobs` or `job-log` message.
pub(super) fn write_message(buffer: &mut Vec<u8>, message: &Message) {
  let (event, data) = match message {
    Message::Runs(data) => ("runs", data),
    Message::Now(data) => ("now", data),
    Message::Jobs(data) => ("jobs", data),
    Message::JobLog(data) => ("job-log", data),
    Message::Line { .. } => return,
  };

  buffer.extend_from_slice(format!("event: {event}\n").as_bytes());
  write_data(buffer, data);
}

/// Renders `data` as one `data:` field per line and ends the message. A browser joins the fields with line breaks,
/// which in JSON only ever stand between tokens, so the JSON reads back whole.
fn write_data(buffer: &mut Vec<u8>, data: &str) {
  for line in data.split('\n') {
    buffer.extend_from_slice(b"data: ");
    buffer.extend_from_slice(line.trim_end_matches('\r').as_bytes());
    buffer.push(b'\n');
  }

  buffer.push(b'\n');
}
