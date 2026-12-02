//! The stream's body: a backfill and a burst each go out in as few frames as their bytes need, the frames hold
//! today's bytes, a slow stream is dropped and resumes, a stream that goes is let go at once, no thread waits per
//! stream, and a stop ends every stream.

use std::collections::BTreeSet;
use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use futures_util::StreamExt as _;
use the_runs::reader;
use the_runs::testing::{self, Synthetic};
use the_store::{Cancel, Key, Store};

use super::{BATCH_BYTES, Batch, Frames, Message, Positions, counts, serve_stream};
use crate::api::Source;
use crate::http::request::from_parts;
use crate::http::{DashOptions, Limits, Shared};
use support::{Checked, Events, Failure, PATIENCE, in_child, options, serve};

// The integration tests' helpers, compiled here too: these tests reach the crate's own counters and hub.
#[path = "../../tests/support/mod.rs"]
#[expect(
  clippy::duplicate_mod,
  reason = "the claims tests compile the same helpers; each test module keeps its own copy"
)]
mod support;

/// Lines of the run a backfill sends.
const BACKFILL_LINES: u64 = 5_000;

/// Messages of a queued burst, and of the rendering compared message by message.
const MESSAGES: usize = 100;

/// Streams open at once while the threads are counted.
const STREAMS: usize = 20;

/// The variable naming the test a child process of this binary runs.
const CHILD: &str = "THE_DASH_STREAM_CHILD";

/// What a server over `store` with `limits` shares, with no listener and no scan thread behind it.
fn shared_over(store: &Store, limits: Limits) -> Result<Arc<Shared>, Failure> {
  let options = DashOptions { limits, ..options() };

  Ok(Arc::new(crate::http::shared(
    store,
    support::host(),
    &options,
    SocketAddr::from(([127, 0, 0, 1], 0)),
  )?))
}

/// Opens `GET {target}` on `shared` as the router does, with `Last-Event-ID: last` when given: the answer's head and
/// the stream's frames.
fn open(shared: &Arc<Shared>, target: &str, last: Option<&str>) -> Result<(u16, Option<Frames>), Failure> {
  let headers = last.map_or_default(|last| vec![("last-event-id".to_owned(), last.to_owned())]);
  let request = from_parts("GET", target, headers, Vec::new())?;
  let shared = Arc::clone(shared);
  let (head, body) = the_io::block_on(async move { serve_stream(&shared, request).await }, &Cancel::new())?;

  Ok((head.status, body.map(|body| body.0)))
}

/// The next frame of `frames` within `within`: `Ok(None)` when the body ended, an error when none came in time.
fn next_frame(frames: Frames, within: Duration) -> Result<(Option<Bytes>, Frames), Failure> {
  let (next, frames) = the_io::block_on(
    async move {
      let mut frames = frames;
      let next = tokio::time::timeout(within, frames.next()).await;

      (next, frames)
    },
    &Cancel::new(),
  )?;

  match next {
    Ok(frame) => Ok((frame.map(|frame| frame.unwrap_or_else(|never| match never {})), frames)),
    Err(_) => Err("no frame came in time".into()),
  }
}

/// Every frame of `frames` until the body ends.
fn every_frame(mut frames: Frames) -> Result<Vec<Bytes>, Failure> {
  let mut all = Vec::new();

  loop {
    let (frame, rest) = next_frame(frames, PATIENCE)?;

    let Some(frame) = frame else {
      return Ok(all);
    };

    all.push(frame);
    frames = rest;
  }
}

/// The `seq` of every `line` message in `text`, by the `id:` field that names it.
fn line_seqs(text: &str) -> Vec<u64> {
  text
    .split("\n\n")
    .filter(|message| message.contains("event: line"))
    .filter_map(|message| {
      let data = message.lines().find_map(|line| line.strip_prefix("data: "))?;
      let value: serde_json::Value = serde_json::from_str(data).ok()?;

      value["seq"].as_u64()
    })
    .collect()
}

#[test]
fn a_backfill_of_5000_lines_is_one_write() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(
    &store,
    &Synthetic {
      seed: 1701,
      segments: 5,
      units: BACKFILL_LINES / 5,
      ..Synthetic::default()
    },
  )?;
  let last = the_runs::open(&store, &run.to_hex())?
    .lines()
    .last()
    .map(|line| line.line.seq)
    .ok_or("the run holds lines")?;
  let (dashboard, address) = serve(&store, &options())?;
  let id = &run.to_hex()[..16];

  let mut client = TcpStream::connect(&address)?;
  client.set_read_timeout(Some(Duration::from_millis(200)))?;
  client.write_all(format!("GET /api/stream?runs={id}&after={id}:0 HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes())?;

  // Read until the last line's id has come.
  let wanted = format!("id: {id}:{last}\n");
  let deadline = Instant::now() + PATIENCE;
  let mut bytes = Vec::new();
  let mut chunk = vec![0_u8; 1 << 16];

  while !String::from_utf8_lossy(&bytes).contains(&wanted) && Instant::now() < deadline {
    match client.read(&mut chunk) {
      Ok(0) => break,
      Ok(read) => bytes.extend_from_slice(&chunk[..read]),
      Err(_) => {}
    }
  }

  assert!(
    String::from_utf8_lossy(&bytes).contains(&wanted),
    "the backfill came whole"
  );

  let runs = BTreeSet::from([run]);
  let mut writes = counts::writes_of(&runs);

  while writes.iter().any(|writes| !writes.opened) && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(10));
    writes = counts::writes_of(&runs);
  }

  let [writes] = writes.as_slice() else {
    return Err(format!("one subscriber carried the run: {writes:?}").into());
  };
  let frames = writes.opening_bytes.div_ceil(BATCH_BYTES as u64);

  println!(
    "a backfill of {BACKFILL_LINES} lines (to seq {last}): {} write calls, {} bytes in its opening",
    writes.opening, writes.opening_bytes
  );
  assert_eq!(
    writes.opening, frames,
    "the opening is as many frames as its bytes need of {BATCH_BYTES} each"
  );

  drop(client);
  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_queued_burst_goes_out_in_one_write() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_over(&store, options().limits)?;

  let (status, frames) = open(&shared, "/api/stream?runs=", None)?;
  assert_eq!(status, 200);
  let (opening, frames) = next_frame(frames.ok_or("a body")?, PATIENCE)?;
  assert_eq!(opening.as_deref(), Some(&b"retry: 2000\n\n"[..]), "the opening");

  let burst: Vec<Message> = (0..MESSAGES)
    .map(|index| Message::Now(Arc::from(format!("{{\"n\":{index}}}"))))
    .collect();
  shared.hub.send_batch(None, &burst);

  let (frame, frames) = next_frame(frames, PATIENCE)?;
  let frame = frame.ok_or("a frame")?;
  let text = String::from_utf8_lossy(&frame);

  assert_eq!(
    text.matches("event: now\n").count(),
    MESSAGES,
    "the whole burst in one frame"
  );
  assert!(text.ends_with("data: {\"n\":99}\n\n"), "in order");

  shared.hub.close();
  let (end, _) = next_frame(frames, PATIENCE)?;
  assert!(end.is_none(), "a closed hub ends the body");

  Ok(())
}

/// Today's rendering, one message at a time onto a writer: what the batched frames must equal byte for byte.
mod message_by_message {
  use std::io::Write;

  use the_store::Key;

  use super::super::render::event_id;
  use super::super::{Message, Positions};
  use crate::api::Source;

  /// Writes one line of `run` as a `line` message.
  pub(super) fn write_line(
    stream: &mut impl Write,
    positions: &Positions,
    run: Key,
    seq: u64,
    source: &Source,
    text: &str,
  ) -> std::io::Result<()> {
    let source = serde_json::to_string(source).unwrap_or_else(|_| "null".to_owned());
    let data = format!(r#"{{"run":"{run}","seq":{seq},"source":{source},"line":{text}}}"#);

    write!(stream, "id: {}\nevent: line\n", event_id(positions))?;
    write_data(stream, &data)
  }

  /// Writes a `runs`, `now`, `jobs` or `job-log` message.
  pub(super) fn write_message(stream: &mut impl Write, message: &Message) -> std::io::Result<()> {
    let (event, data) = match message {
      Message::Runs(data) => ("runs", data),
      Message::Now(data) => ("now", data),
      Message::Jobs(data) => ("jobs", data),
      Message::JobLog(data) => ("job-log", data),
      Message::Line { .. } => return Ok(()),
    };

    writeln!(stream, "event: {event}")?;
    write_data(stream, data)
  }

  /// Writes `data` as one `data:` field per line and ends the message.
  fn write_data(stream: &mut impl Write, data: &str) -> std::io::Result<()> {
    for line in data.split('\n') {
      writeln!(stream, "data: {}", line.trim_end_matches('\r'))?;
    }

    stream.write_all(b"\n")?;
    stream.flush()
  }
}

#[test]
fn batched_bytes_equal_message_by_message_bytes() -> Checked {
  let [run, other, segment] = [11, 12, 13].map(|byte| Key::from_bytes([byte; 32]));
  let mut positions = Positions::from([(run, None), (other, Some(4))]);
  let mut batch = Batch::default();
  let mut expected: Vec<u8> = Vec::new();

  for index in 0..MESSAGES as u64 {
    match index % 4 {
      0 => {
        let message = Message::Runs(Arc::from(format!("{{\"changed\":[{index}],\r\n\"removed\":[]}}")));
        batch.push(|buffer| super::write_message(buffer, &message));
        message_by_message::write_message(&mut expected, &message)?;
      }
      1 => {
        let message = Message::Now(Arc::from(format!("{{\"n\":\n{index}}}")));
        batch.push(|buffer| super::write_message(buffer, &message));
        message_by_message::write_message(&mut expected, &message)?;
      }
      _ => {
        let (at, source) = if index % 4 == 2 {
          (run, Source::journal_line(run, index))
        } else {
          (other, Source::of_line(&other, reader::Source::Artifact(segment), index))
        };
        let text = format!("{{\"seq\":{index},\"k\":\"scalars\"}}");
        positions.insert(at, Some(index));

        batch.push(|buffer| super::write_line(buffer, &positions, at, index, &source, &text));
        message_by_message::write_line(&mut expected, &positions, at, index, &source, &text)?;
      }
    }
  }

  let frames = batch.finish();
  let joined: Vec<u8> = frames.iter().flat_map(|frame| frame.iter().copied()).collect();

  assert_eq!(frames.len(), 1, "{MESSAGES} small messages are one frame");
  assert_eq!(
    String::from_utf8_lossy(&joined),
    String::from_utf8_lossy(&expected),
    "the same bytes"
  );

  // Past the bound, frames are cut between messages and their bytes are still the same.
  let big = "x".repeat(BATCH_BYTES / 3);
  let mut batch = Batch::default();
  let mut expected: Vec<u8> = Vec::new();

  for _ in 0..7 {
    let message = Message::Now(Arc::from(big.as_str()));
    batch.push(|buffer| super::write_message(buffer, &message));
    message_by_message::write_message(&mut expected, &message)?;
  }

  let frames = batch.finish();

  assert_eq!(frames.len(), 4, "two messages a frame, the seventh alone");
  assert!(
    frames
      .iter()
      .all(|frame| frame.ends_with(b"\n\n") && frame.starts_with(b"event: now\n"))
  );
  assert_eq!(frames.concat(), expected);

  Ok(())
}

#[test]
fn two_streams_of_one_run_get_the_same_bytes_of_each_line() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(
    &store,
    &Synthetic {
      seed: 1731,
      units: 20,
      ..Synthetic::default()
    },
  )?;
  let reader = the_runs::open(&store, &run.to_hex())?;
  let lines: Vec<_> = reader.lines().iter().filter(|line| !line.lost).collect();
  let shared = shared_over(&store, options().limits)?;
  let short = &run.to_hex()[..16];

  // Two streams of the run, each past its opening.
  let mut bodies = Vec::new();

  for _ in 0..2 {
    let (status, frames) = open(&shared, &format!("/api/stream?runs={short}"), None)?;
    assert_eq!(status, 200);
    let (_, frames) = next_frame(frames.ok_or("a body")?, PATIENCE)?;
    bodies.push(frames);
  }

  // Each line is rendered once, and both streams are sent the same message.
  let mut messages = Vec::new();
  let mut expected = Vec::new();
  let mut positions = Positions::from([(run, None)]);

  for line in &lines {
    let (seq, text) = (line.line.seq, crate::api::encoded(&line.line)?);
    messages.push(Message::line(run, seq, line.source, text.get()));

    positions.insert(run, Some(seq));
    let source = Source::of_line(&run, line.source, seq);
    message_by_message::write_line(&mut expected, &positions, run, seq, &source, text.get())?;
  }

  shared.hub.send_batch(Some(&run), &messages);

  let mut sent = Vec::new();

  for frames in bodies {
    let (frame, _) = next_frame(frames, PATIENCE)?;
    sent.push(frame.ok_or("a frame")?);
  }

  assert_eq!(sent[0], sent[1], "the same bytes to both streams");
  assert_eq!(
    String::from_utf8_lossy(&sent[0]),
    String::from_utf8_lossy(&expected),
    "today's bytes, line by line"
  );
  assert_eq!(line_seqs(&String::from_utf8_lossy(&sent[0])).len(), lines.len());

  Ok(())
}

#[test]
fn a_full_queue_drops_the_stream_and_its_client_resumes_from_last_event_id() -> Checked {
  /// Messages one stream holds before it is dropped.
  const QUEUE: usize = 4;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(
    &store,
    &Synthetic {
      seed: 1721,
      units: 20,
      ..Synthetic::default()
    },
  )?;
  let lines: Vec<(u64, Message)> = the_runs::open(&store, &run.to_hex())?
    .lines()
    .iter()
    .filter(|line| !line.lost)
    .map(|line| -> Result<_, Failure> {
      let text = crate::api::encoded(&line.line)?;
      let message = Message::line(run, line.line.seq, line.source, text.get());

      Ok((line.line.seq, message))
    })
    .collect::<Result<_, _>>()?;
  let shared = shared_over(
    &store,
    Limits {
      stream_queue: QUEUE,
      ..options().limits
    },
  )?;
  let short = &run.to_hex()[..16];

  // The stream opens, and the tail sends more lines than its queue holds before the body reads any.
  let (status, frames) = open(&shared, &format!("/api/stream?runs={short}"), None)?;
  assert_eq!(status, 200);
  let messages: Vec<Message> = lines.iter().map(|(_, message)| message.clone()).collect();
  shared.hub.send_batch(Some(&run), &messages);

  assert!(!shared.hub.subscribed(), "the slow stream was dropped");

  let first = String::from_utf8(every_frame(frames.ok_or("a body")?)?.concat())?;
  let sent = line_seqs(&first);
  let last_id = first
    .lines()
    .filter_map(|line| line.strip_prefix("id: "))
    .next_back()
    .ok_or("an id came")?
    .to_owned();

  assert_eq!(sent.len(), QUEUE, "what its queue held went out, and the body ended");

  // The client reconnects from its last id and gets every other line, from the run's reader.
  let (status, frames) = open(&shared, &format!("/api/stream?runs={short}"), Some(&last_id))?;
  assert_eq!(status, 200);
  let (opening, _) = next_frame(frames.ok_or("a body")?, PATIENCE)?;
  let resumed = line_seqs(&String::from_utf8(opening.ok_or("an opening")?.to_vec())?);

  let got: Vec<u64> = sent.into_iter().chain(resumed).collect();
  let expected: Vec<u64> = lines.iter().map(|(seq, _)| *seq).collect();

  assert_eq!(got, expected, "every line once, in order");

  Ok(())
}

#[test]
fn a_closed_client_is_pruned_without_a_lock_held_across_an_await() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_over(&store, options().limits)?;

  let (_, frames) = open(&shared, "/api/stream?runs=", None)?;
  let (_, frames) = next_frame(frames.ok_or("a body")?, PATIENCE)?;

  // The body waits on its queue in a task; the hub answers at once meanwhile.
  let waiting = the_io::runtime().spawn(async move {
    let mut frames = frames;
    let _ = frames.next().await;

    frames
  });
  std::thread::sleep(Duration::from_millis(50));

  let started = Instant::now();
  assert!(shared.hub.subscribed(), "the stream is open");
  assert!(shared.hub.wanted().is_empty());
  assert!(
    started.elapsed() < Duration::from_millis(100),
    "the hub's lock is not held"
  );

  // The client leaves: hyper drops the body, and with it the stream's place in the hub.
  waiting.abort();
  let deadline = Instant::now() + Duration::from_millis(250);

  while shared.hub.subscribed() && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(5));
  }

  assert!(!shared.hub.subscribed(), "let go within one tick");

  // A receiver that goes without its body's guard is pruned by the next look all the same.
  let (_, receiver) = shared.hub.subscribe(BTreeSet::new()).ok_or("subscribed")?;
  drop(receiver);
  assert!(!shared.hub.subscribed(), "a closed queue is pruned");

  Ok(())
}

/// The threads of this process, where the system lists them.
fn threads() -> Option<usize> {
  if let Ok(tasks) = std::fs::read_dir("/proc/self/task") {
    return Some(tasks.count());
  }

  // macOS lists one line per thread, after a header.
  let listed = std::process::Command::new("ps")
    .args(["-M", "-p", &std::process::id().to_string()])
    .output()
    .ok()?;

  listed.status.success().then(|| {
    String::from_utf8_lossy(&listed.stdout)
      .lines()
      .count()
      .saturating_sub(1)
  })
}

#[test]
fn no_thread_waits_per_stream() -> Checked {
  in_child(CHILD, "stream::tests::no_thread_waits_per_stream", &[], || {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let options = DashOptions {
      limits: Limits {
        connections: STREAMS + 1,
        ..options().limits
      },
      ..options()
    };
    let (dashboard, address) = serve(&store, &options)?;

    // The runtime, the lanes and the scan thread are up before the count; this stream stays open throughout.
    let _warm = Events::open(&address, "runs=", None)?;
    std::thread::sleep(Duration::from_millis(300));
    let before = threads();

    let streams = (0..STREAMS)
      .map(|_| Events::open(&address, "runs=", None))
      .collect::<Result<Vec<_>, _>>()?;
    let after = threads();

    if let (Some(before), Some(after)) = (before, after) {
      assert!(
        after < before + STREAMS / 4,
        "{STREAMS} streams took threads: {before} before, {after} after"
      );
    }

    assert!(
      Events::open(&address, "runs=", None).is_err(),
      "the streams hold every connection the server allows"
    );

    // The streams end with their clients: each connection's count falls once its body notices, at its next write.
    drop(streams);
    let deadline = Instant::now() + PATIENCE;
    let mut again = Vec::new();
    let mut seed = 1730;

    while again.len() < STREAMS && Instant::now() < deadline {
      // A run that appears is a `runs` message on every stream: a write that fails where its client left.
      testing::run(
        &store,
        &Synthetic {
          seed,
          ..Synthetic::default()
        },
      )?;
      seed += 1;
      std::thread::sleep(Duration::from_millis(1100));

      // A refused stream is closed by the server at once and holds no place; an open one is kept.
      while again.len() < STREAMS {
        match Events::open(&address, "runs=", None) {
          Ok(events) => again.push(events),
          Err(_) => break,
        }
      }
    }

    assert_eq!(
      again.len(),
      STREAMS,
      "every connection's count fell when its stream ended"
    );

    drop(again);
    dashboard.stop()?;

    Ok(())
  })
}

#[test]
fn stop_ends_every_stream() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut streams = (0..3)
    .map(|_| Events::open(&address, "runs=", None))
    .collect::<Result<Vec<_>, _>>()?;

  let started = Instant::now();
  dashboard.stop()?;

  for events in &mut streams {
    let _ = events.until(Instant::now() + PATIENCE, |_| false);
  }

  assert!(
    started.elapsed() < PATIENCE / 2,
    "every stream ended with the server: {:?}",
    started.elapsed()
  );

  Ok(())
}
