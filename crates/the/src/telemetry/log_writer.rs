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
mod tests;
