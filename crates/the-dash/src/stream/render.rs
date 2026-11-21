//! A stream's messages rendered as the event-stream format writes them, into frames cut only between messages.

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
pub(super) fn event_id(positions: &Positions) -> String {
  positions
    .iter()
    .filter_map(|(run, at)| at.map(|seq| format!("{}:{seq}", the_runs::pins::id(run))))
    .collect::<Vec<_>>()
    .join(",")
}

/// Renders one line of `run` as a `line` message.
pub(super) fn write_line(buffer: &mut Vec<u8>, positions: &Positions, run: Key, seq: u64, source: &Source, text: &str) {
  let source = serde_json::to_string(source).unwrap_or_else(|_| "null".to_owned());
  let data = format!(r#"{{"run":"{run}","seq":{seq},"source":{source},"line":{text}}}"#);

  buffer.extend_from_slice(format!("id: {}\nevent: line\n", event_id(positions)).as_bytes());
  write_data(buffer, &data);
}

/// Renders a `runs` or `now` message.
pub(super) fn write_message(buffer: &mut Vec<u8>, message: &Message) {
  let (event, data) = match message {
    Message::Runs(data) => ("runs", data),
    Message::Now(data) => ("now", data),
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
