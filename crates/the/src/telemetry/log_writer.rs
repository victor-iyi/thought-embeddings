//! The JSON log's writer: emitters queue whole lines, one thread writes them, and stopping it waits for every line.

use std::io::{self, BufWriter, Write};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tracing_subscriber::fmt::MakeWriter;

/// The write buffer in front of the log file, in bytes: queued lines reach the file a block at a time.
pub(super) const LOG_BUFFER: usize = 1 << 16;

// Bounded so a burst cannot grow the queue without limit: a full queue blocks the emitter until the writer thread
// catches up, and never drops a line. A longer queue would not help a sink that cannot keep up: it would only hold
// more lines in memory before the same wait.
/// The most lines that wait for the writer thread at once.
pub(super) const QUEUE_LINES: usize = 1 << 10;

/// How often a bounded stop looks again for room in a full queue.
const STOP_POLL: Duration = Duration::from_millis(1);

/// What an emitter or the guard sends the writer thread.
enum Message {
  /// One whole log line, newline included.
  Line(Vec<u8>),
  /// Write what is queued before this message, flush, and stop.
  Stop,
}

/// The emitters' end of the JSON log: every write queues one line for the writer thread.
#[derive(Clone)]
pub(super) struct LogWriter {
  /// The queue the writer thread reads.
  lines: SyncSender<Message>,
}

impl Write for LogWriter {
  fn write(&mut self, line: &[u8]) -> io::Result<usize> {
    // A send fails only once the thread has stopped, which is after the guard was dropped: the log is closed, and a
    // late event has nowhere to go.
    let _closed = self.lines.send(Message::Line(line.to_vec()));

    Ok(line.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

impl<'a> MakeWriter<'a> for LogWriter {
  type Writer = Self;

  fn make_writer(&'a self) -> Self::Writer {
    self.clone()
  }
}

// The wait has no deadline on purpose. A deadline turns a slow disk or a busy machine into lost log lines, and the
// lines lost are the last ones: the ones that say how a run ended.
/// Stops the writer thread when dropped, after the thread has written every line queued before the drop.
///
/// [`LogGuard::stop_within`] is the one stop with a deadline, for a process that must exit now.
pub(super) struct LogGuard {
  /// The queue, to send the stop message through.
  lines: SyncSender<Message>,
  /// Closed by the writer thread when it has written its last line.
  done: Receiver<()>,
  /// The writer thread, taken when it is joined or left behind.
  thread: Option<JoinHandle<()>>,
}

impl LogGuard {
  // For a forced exit only. A sink that stalls for ever (a pipe nobody reads, a hung mount) would otherwise hold
  // the exit for ever too; here it costs the lines still queued, and no more than `wait`.
  /// Stops the writer thread, waiting at most `wait` for it to write what is queued.
  ///
  /// Returns whether the thread finished in time. If it did not, it is left running: the lines it has not written
  /// are lost when the process exits.
  pub(super) fn stop_within(mut self, wait: Duration) -> bool {
    let deadline = Instant::now() + wait;
    let Some(thread) = self.thread.take() else {
      return true;
    };

    // A full queue has no room for the stop message until the thread writes a line.
    loop {
      match self.lines.try_send(Message::Stop) {
        Ok(()) | Err(TrySendError::Disconnected(_)) => break,
        Err(TrySendError::Full(_)) if Instant::now() >= deadline => return false,
        Err(TrySendError::Full(_)) => std::thread::sleep(STOP_POLL),
      }
    }

    // The thread drops its end of `done` as it returns, which reads here as a closed channel; only a timeout means
    // it is still writing.
    let finished = self
      .done
      .recv_timeout(deadline.saturating_duration_since(Instant::now()))
      != Err(std::sync::mpsc::RecvTimeoutError::Timeout);

    if finished {
      let _panicked = thread.join();
    }

    finished
  }
}

impl Drop for LogGuard {
  fn drop(&mut self) {
    // Taken already by a bounded stop: the thread was stopped, or given up on, there.
    let Some(thread) = self.thread.take() else {
      return;
    };

    // The stop message queues behind every line already sent, so the thread writes those first.
    let _stopped = self.lines.send(Message::Stop);
    let _panicked = thread.join();
  }
}

/// Starts the writer thread in front of `sink` and returns the emitters' end and the guard that stops the thread.
///
/// # Errors
///
/// The error of spawning the thread.
pub(super) fn log_writer<W: Write + Send + 'static>(sink: W) -> io::Result<(LogWriter, LogGuard)> {
  let (lines, queue) = sync_channel(QUEUE_LINES);
  let sink = BufWriter::with_capacity(LOG_BUFFER, sink);

  let (finished, done) = sync_channel::<()>(0);

  let thread = std::thread::Builder::new()
    .name("the-json-log".to_owned())
    .spawn(move || {
      // Held for the life of the thread and dropped as it returns, by any path: that closes `done`.
      let _finished = finished;

      drain(&queue, sink);
    })?;

  let guard = LogGuard {
    lines: lines.clone(),
    done,
    thread: Some(thread),
  };

  Ok((LogWriter { lines }, guard))
}

// A log must never take the process down, so a failed write is dropped and the next line is tried: a full disk
// loses lines but the run goes on.
/// The writer thread: writes each queued line to `sink`, flushing whenever it has caught up with the queue.
fn drain<W: Write>(queue: &Receiver<Message>, mut sink: W) {
  loop {
    // Caught up: flush so a lone line reaches the file at once, then sleep until the next one.
    let message = match queue.try_recv() {
      Ok(message) => message,
      Err(TryRecvError::Disconnected) => break,
      Err(TryRecvError::Empty) => {
        let _failed = sink.flush();

        match queue.recv() {
          Ok(message) => message,
          Err(_) => break,
        }
      }
    };

    match message {
      Message::Line(line) => {
        let _failed = sink.write_all(&line);
      }
      Message::Stop => break,
    }
  }

  let _failed = sink.flush();
}

#[cfg(test)]
mod tests {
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
}
