//! Tests of the log writer: whole ordered blocks, a lone line and the guard that waits for a slow sink.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::*;

/// A sink that takes `delay` for every block it is handed, and keeps what it was given.
struct Slow {
  /// Everything written so far.
  written: Arc<Mutex<Vec<u8>>>,
  /// How long each write sleeps.
  delay: Duration,
}

impl Write for Slow {
  fn write(&mut self, block: &[u8]) -> io::Result<usize> {
    std::thread::sleep(self.delay);

    if let Ok(mut written) = self.written.lock() {
      written.extend_from_slice(block);
    }

    Ok(block.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn dropping_the_guard_waits_for_a_sink_slower_than_any_deadline() -> io::Result<()> {
  let written = Arc::new(Mutex::new(Vec::new()));

  let sink = Slow {
    written: Arc::clone(&written),
    delay: Duration::from_millis(150),
  };

  let (mut writer, guard) = log_writer(sink)?;

  // Each line fills the write buffer, so each costs the sink one slow write: 2.4 s for the backlog.
  let line = vec![b'x'; LOG_BUFFER];
  let lines = 16;

  for _ in 0..lines {
    writer.write_all(&line)?;
  }

  drop(guard);

  let total = written.lock().map_or(0, |written| written.len());
  assert_eq!(
    total,
    lines * LOG_BUFFER,
    "every queued line was written before the drop returned"
  );

  Ok(())
}

/// A sink whose every write waits until the test lets go of it, as a pipe nobody reads would for ever.
struct Stalled(Receiver<()>);

impl Write for Stalled {
  fn write(&mut self, block: &[u8]) -> io::Result<usize> {
    let _released = self.0.recv();

    Ok(block.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn a_bounded_stop_gives_up_on_a_stalled_sink_and_still_waits_for_a_working_one() -> io::Result<()> {
  let (release, held) = sync_channel::<()>(0);
  let (mut writer, guard) = log_writer(Stalled(held))?;

  // The first line is as large as the write buffer, so it goes straight to the sink and the thread stalls there
  // with exactly that line taken. The lines after it then fill the queue to its last place: the stop message
  // finds no room, which is the worst case for a bounded stop.
  writer.write_all(&vec![b'x'; LOG_BUFFER])?;

  for _ in 0..QUEUE_LINES {
    writer.write_all(b"queued\n")?;
  }

  let started = Instant::now();
  let finished = guard.stop_within(Duration::from_millis(200));
  let waited = started.elapsed();

  assert!(!finished, "the sink never took a line");
  assert!(waited >= Duration::from_millis(200), "it waited the time it was given");
  assert!(
    waited < Duration::from_secs(20),
    "and gave up, where a plain drop would wait for ever"
  );

  // The abandoned thread ends once its sink lets go.
  drop(release);

  let written = Arc::new(Mutex::new(Vec::new()));

  let sink = Slow {
    written: Arc::clone(&written),
    delay: Duration::from_millis(20),
  };

  let (mut writer, guard) = log_writer(sink)?;
  writer.write_all(b"last words\n")?;

  assert!(
    guard.stop_within(Duration::from_secs(30)),
    "a slow sink finishes in time"
  );
  assert_eq!(written.lock().map_or(0, |written| written.len()), b"last words\n".len());

  Ok(())
}

#[test]
fn a_line_sent_after_the_guard_is_dropped_is_ignored_without_an_error() -> io::Result<()> {
  let (mut writer, guard) = log_writer(io::sink())?;
  drop(guard);

  writer.write_all(b"late\n")
}
