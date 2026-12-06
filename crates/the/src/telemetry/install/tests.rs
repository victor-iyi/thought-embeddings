//! Tests of the telemetry installer: the progress template, the log files it opens and the queue behind them.

use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use super::super::log_writer::{LOG_BUFFER, QUEUE_LINES};
use super::*;

#[test]
fn the_progress_template_parses() {
  assert!(ProgressStyle::with_template(PROGRESS_TEMPLATE).is_ok());
}

#[test]
fn opening_for_append_creates_the_parents_and_keeps_earlier_lines() -> Result<(), Box<dyn std::error::Error>> {
  use std::io::Write as _;

  let dir = tempfile::tempdir()?;
  let path = dir.path().join("a").join("b").join("run.jsonl");

  writeln!(open_for_append(&path)?, "first")?;
  writeln!(open_for_append(&path)?, "second")?;

  assert_eq!(std::fs::read_to_string(&path)?, "first\nsecond\n");

  Ok(())
}

#[test]
fn creating_a_trace_creates_the_parents_and_replaces_an_earlier_trace() -> Result<(), Box<dyn std::error::Error>> {
  use std::io::Write as _;

  let dir = tempfile::tempdir()?;
  let path = dir.path().join("a").join("b").join("trace.json");

  write!(create_truncated(&path)?, "an earlier, longer trace")?;
  write!(create_truncated(&path)?, "[]")?;

  assert_eq!(std::fs::read_to_string(&path)?, "[]");

  Ok(())
}

#[test]
fn opening_under_a_file_fails_naming_the_path() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let blocker = dir.path().join("file");
  std::fs::write(&blocker, "")?;

  let path = blocker.join("run.jsonl");

  for opened in [open_for_append(&path), create_truncated(&path)] {
    match opened {
      Err(TelemetryError::Open { path: named, .. }) => assert_eq!(named, path),
      other => return Err(format!("expected Open, got {other:?}").into()),
    }
  }

  Ok(())
}

/// How long a test waits for the writer thread before it gives up.
const PATIENCE: Duration = Duration::from_secs(60);

/// What reached a [`Gated`] sink: whether its gate is open, every byte in order, and how many writes carried them.
#[derive(Default)]
struct Received {
  /// Whether writes may proceed.
  open: bool,
  /// How many times the sink was written to.
  writes: usize,
  /// Every byte written, in order.
  bytes: Vec<u8>,
}

/// A sink shared with the writer thread: its writes wait until [`Gate::open`], then are recorded.
#[derive(Default)]
struct Gate {
  /// What has been received so far.
  received: Mutex<Received>,
  /// Signalled when the gate opens and after every write.
  changed: Condvar,
}

impl Gate {
  /// Lets the waiting write, and every later one, through.
  fn open(&self) {
    self.received.lock().unwrap_or_else(PoisonError::into_inner).open = true;
    self.changed.notify_all();
  }

  /// Waits until `bytes` bytes have been received, and returns them with the number of writes that carried them.
  fn wait_for(&self, bytes: usize) -> Result<(Vec<u8>, usize), Box<dyn std::error::Error>> {
    let received = self.received.lock().unwrap_or_else(PoisonError::into_inner);

    let (received, wait) = self
      .changed
      .wait_timeout_while(received, PATIENCE, |received| received.bytes.len() < bytes)
      .unwrap_or_else(PoisonError::into_inner);

    if wait.timed_out() {
      return Err(format!("{} of {bytes} bytes arrived", received.bytes.len()).into());
    }

    Ok((received.bytes.clone(), received.writes))
  }
}

/// The writer thread's end of a [`Gate`].
struct Gated(Arc<Gate>);

impl Write for Gated {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    let received = self.0.received.lock().unwrap_or_else(PoisonError::into_inner);

    let (mut received, wait) = self
      .0
      .changed
      .wait_timeout_while(received, PATIENCE, |received| !received.open)
      .unwrap_or_else(PoisonError::into_inner);

    if wait.timed_out() {
      return Err(io::ErrorKind::TimedOut.into());
    }

    received.writes += 1;
    received.bytes.extend_from_slice(buf);
    self.0.changed.notify_all();

    Ok(buf.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn queued_lines_reach_the_sink_in_whole_blocks_and_in_order() -> Result<(), Box<dyn std::error::Error>> {
  /// Fewer than the queue holds, so every line is queued while the gate is shut; enough to fill several blocks.
  const LINES: usize = QUEUE_LINES - 1;

  let line = |n: usize| format!("{{\"n\":{n:>8},\"message\":\"one event of a burst, about as long as most\"}}\n");
  let expected: String = (0..LINES).map(line).collect();

  let gate = Arc::new(Gate::default());
  let (mut log, guard) = log_writer(Gated(Arc::clone(&gate)))?;

  // The sink holds its first write at the gate, so the writer thread finds every other line already queued.
  for n in 0..LINES {
    log.write_all(line(n).as_bytes())?;
  }

  gate.open();
  drop(guard);

  let (bytes, writes) = gate.wait_for(expected.len())?;

  assert!(
    bytes == expected.as_bytes(),
    "every line arrived whole, once and in order"
  );

  // The write held at the gate and the last, partial block; every other write is a buffer too full for one more
  // line.
  let blocks = expected.len().div_ceil(LOG_BUFFER - line(0).len());

  assert!(
    writes <= blocks + 2,
    "{LINES} lines reached the sink in {writes} writes, not in at most {} blocks",
    blocks + 2
  );

  Ok(())
}

#[test]
fn a_lone_line_is_written_without_waiting_for_a_block_to_fill() -> Result<(), Box<dyn std::error::Error>> {
  let gate = Arc::new(Gate::default());
  gate.open();

  // Held to the end: the line must arrive while the writer is still running, not because it was shut down.
  let (mut log, _guard) = log_writer(Gated(Arc::clone(&gate)))?;
  log.write_all(b"{\"message\":\"interrupted\"}\n")?;

  let (bytes, writes) = gate.wait_for(1)?;

  assert_eq!(bytes, b"{\"message\":\"interrupted\"}\n");
  assert_eq!(writes, 1);

  Ok(())
}

#[test]
fn a_guard_shows_which_writers_it_holds() {
  assert_eq!(
    format!("{:?}", Guard::default()),
    "Guard { json: false, chrome: false }"
  );
}
