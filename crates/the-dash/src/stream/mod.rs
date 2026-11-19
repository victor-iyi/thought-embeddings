//! The event stream: one per browser tab, carrying every run the tab shows. The tailer reads each open journal four
//! times a second and fans whole new lines out to the streams that carry their run, each through a bounded queue (a
//! slow stream is dropped and reconnects); once a second it scans the live area and the run pins and sends what
//! changed as `runs` and `now` messages, so the page never polls. Each line's message id names the newest line sent of
//! every run, `run:seq`, so a reconnect resumes exactly from `Last-Event-ID`.

mod claims;
mod hub;
mod tail;

pub(crate) use claims::ClaimsCache;
pub(crate) use hub::{Hub, Message};
pub(crate) use tail::{Tailer, stretch_ends};

use std::collections::BTreeMap;
use std::io::Write;
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use the_runs::event::Line;
use the_store::Key;

use crate::api::Source;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::{Response, write_stream_head};

/// The errors of the `stream` module.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
  /// The tailer's thread could not start or did not end cleanly.
  #[error("the tailer failed: {0}")]
  Tailer(String),
}

/// How long a quiet stream waits before it sends a keep-alive comment.
const KEEP_ALIVE: Duration = Duration::from_secs(15);

/// How long a browser waits before it reconnects a dropped stream, in milliseconds.
const RETRY_MS: u64 = 2000;

/// Where each run of a stream stands: the newest `seq` sent, by run.
type Positions = BTreeMap<Key, Option<u64>>;

/// `GET /api/stream?runs=a,b`: holds the connection and writes events until the client leaves or the server stops.
pub(crate) fn serve_stream(shared: &Shared, request: &Request, mut stream: TcpStream) {
  let mut positions = match positions(shared, request) {
    Ok(positions) => positions,
    Err(refusal) => {
      let _ = refusal.write_to(&mut stream, true);
      let _ = stream.shutdown(Shutdown::Both);

      return;
    }
  };

  let Some((id, receiver)) = shared.hub.subscribe(positions.keys().copied().collect()) else {
    let _ = Response::error(503, "the server is stopping").write_to(&mut stream, true);
    return;
  };

  // No timeout while the stream is held: the server writes, and a dead client fails a write.
  let _ = stream.set_read_timeout(None);
  let opened = write_stream_head(&mut stream)
    .and_then(|()| write!(stream, "retry: {RETRY_MS}\n\n"))
    .and_then(|()| send_latest(shared, &mut stream))
    .and_then(|()| backfill(shared, &mut stream, &mut positions));

  if opened.is_ok() {
    pump(shared, &mut stream, &receiver, &mut positions);
  }

  shared.hub.unsubscribe(id);
  let _ = stream.shutdown(Shutdown::Both);
}

/// The runs a stream carries and where each resumes: `runs` resolved, at most the server's bound, and positions from
/// `Last-Event-ID` or the `after` parameter.
fn positions(shared: &Shared, request: &Request) -> Result<Positions, Response> {
  let ids = crate::api::list_runs_param(request);

  if ids.len() > shared.limits.stream_runs {
    return Err(Response::error(
      400,
      &format!("one stream carries at most {} runs", shared.limits.stream_runs),
    ));
  }

  let mut positions = Positions::new();

  for id in ids {
    let run = the_runs::list::resolve(&shared.store, id).map_err(|error| crate::api::refusal(&error.into()))?;
    positions.insert(run, None);
  }

  let resume = request
    .header("last-event-id")
    .or_else(|| request.param("after"))
    .unwrap_or_default();

  for pair in resume.split(',') {
    let Some((short, seq)) = pair.split_once(':') else {
      continue;
    };
    let Ok(seq) = seq.parse::<u64>() else { continue };

    for (run, at) in &mut positions {
      if !short.is_empty() && run.to_hex().starts_with(short) {
        *at = Some(seq);
      }
    }
  }

  Ok(positions)
}

/// Sends the newest `runs` and `now` messages the tailer made, so a new stream starts from what is true now.
fn send_latest(shared: &Shared, stream: &mut TcpStream) -> std::io::Result<()> {
  for message in shared.hub.latest() {
    write_message(stream, &message)?;
  }

  Ok(())
}

/// Sends every line after each run's position, read with the one reader: what a reconnecting client missed.
fn backfill(shared: &Shared, stream: &mut TcpStream, positions: &mut Positions) -> std::io::Result<()> {
  let runs: Vec<(Key, u64)> = positions
    .iter()
    .filter_map(|(run, at)| at.map(|at| (*run, at)))
    .collect();

  for (run, after) in runs {
    send_range(shared, stream, positions, run, after, u64::MAX)?;
  }

  Ok(())
}

/// Sends `run`'s lines with `seq` in `(after, before)` that the reader holds and no later attempt did again.
fn send_range(
  shared: &Shared,
  stream: &mut TcpStream,
  positions: &mut Positions,
  run: Key,
  after: u64,
  before: u64,
) -> std::io::Result<()> {
  let reader = match the_runs::open(&shared.store, &run.to_hex()) {
    Ok(reader) => reader,
    Err(error) => {
      tracing::warn!(%run, %error, "a stream could not read the lines it missed");
      return Ok(());
    }
  };

  for line in reader.lines() {
    let seq = line.line.seq;

    if line.lost || seq <= after || seq >= before {
      continue;
    }

    let Ok(text) = crate::api::encoded(&line.line) else {
      continue;
    };
    let source = Source::of_line(&run, line.source, seq);

    positions.insert(run, Some(seq));
    write_line(stream, positions, run, seq, source, text.get())?;
  }

  Ok(())
}

/// Writes messages as they come until the client leaves, the stream is dropped as slow, or the server stops.
fn pump(
  shared: &Shared,
  stream: &mut TcpStream,
  receiver: &std::sync::mpsc::Receiver<Message>,
  positions: &mut Positions,
) {
  loop {
    let message = match receiver.recv_timeout(KEEP_ALIVE) {
      Ok(message) => message,
      Err(RecvTimeoutError::Timeout) => {
        if stream.write_all(b": keep-alive\n\n").is_err() {
          return;
        }

        continue;
      }
      Err(RecvTimeoutError::Disconnected) => return,
    };

    let written = match &message {
      Message::Line { run, seq, text } => {
        let last = positions.get(run).copied().flatten();

        // Sent already; or, past a gap, the missed lines first, read from where they are now (a segment, after a
        // seal removed the stretch they were in).
        if last.is_some_and(|last| *seq <= last) {
          continue;
        }

        let filled = match last {
          Some(last) if *seq > last + 1 => send_range(shared, stream, positions, *run, last, *seq),
          _ => Ok(()),
        };

        filled.and_then(|()| {
          positions.insert(*run, Some(*seq));
          write_line(stream, positions, *run, *seq, Source::journal_line(*run, *seq), text)
        })
      }
      other => write_message(stream, other),
    };

    if written.is_err() {
      return;
    }
  }
}

/// The id of a stream's message: each run's short id and the newest `seq` sent of it.
fn event_id(positions: &Positions) -> String {
  positions
    .iter()
    .filter_map(|(run, at)| at.map(|seq| format!("{}:{seq}", the_runs::pins::id(run))))
    .collect::<Vec<_>>()
    .join(",")
}

/// Writes one line of `run` as a `line` message.
fn write_line(
  stream: &mut TcpStream,
  positions: &Positions,
  run: Key,
  seq: u64,
  source: Source,
  text: &str,
) -> std::io::Result<()> {
  let source = serde_json::to_string(&source).unwrap_or_else(|_| "null".to_owned());
  let data = format!(r#"{{"run":"{run}","seq":{seq},"source":{source},"line":{text}}}"#);

  write!(stream, "id: {}\nevent: line\n", event_id(positions))?;
  write_data(stream, &data)
}

/// Writes a `runs` or `now` message.
fn write_message(stream: &mut TcpStream, message: &Message) -> std::io::Result<()> {
  let (event, data) = match message {
    Message::Runs(data) => ("runs", data),
    Message::Now(data) => ("now", data),
    Message::Line { .. } => return Ok(()),
  };

  writeln!(stream, "event: {event}")?;
  write_data(stream, data)
}

/// Writes `data` as one `data:` field per line and ends the message. A browser joins the fields with line breaks,
/// which in JSON only ever stand between tokens, so the JSON reads back whole.
fn write_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
  for line in data.split('\n') {
    writeln!(stream, "data: {}", line.trim_end_matches('\r'))?;
  }

  stream.write_all(b"\n")?;
  stream.flush()
}

/// A journal line read as an event; `None` for a line that is not one, or of a kind this version does not know.
pub(crate) fn line_of(text: &str) -> Option<Line> {
  Line::parse(text).ok().flatten()
}
