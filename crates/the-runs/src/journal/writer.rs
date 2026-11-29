//! The journal's writer thread: emitters queue whole lines, one thread writes them with one `write` call per batch
//! of whole lines, and a seal rotates the stretch files behind every line queued before it.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use the_store::Key;

use super::QUEUE_LINES;
use super::stretch::{create_stretch, events_name, system_name};
use crate::reader::wake::{Signal, notify};

/// What an emitter or a seal sends the writer thread.
pub(super) enum Message {
  /// One whole event line, newline included.
  Event(Vec<u8>),
  /// One whole system line, newline included.
  System(Vec<u8>),
  /// Close the open stretch and open the one of `ordinal`; answer once done.
  Rotate {
    /// The new stretch's ordinal.
    ordinal: u64,
    /// Where the answer goes: `Err` with what failed.
    done: SyncSender<Result<(), String>>,
  },
  /// Answer once every line queued before has been written.
  Barrier(SyncSender<Result<(), String>>),
  /// Write what is queued before this message, and stop.
  Stop,
}

/// The first failure of the writer, read by every emitter.
pub(super) type Failure = Arc<Mutex<Option<String>>>;

/// The writer thread's state: the open stretch files and where its failures go.
pub(super) struct Writer {
  /// The run whose journal it writes: its waiters in this process are woken after each write.
  pub(super) run: Key,
  /// The live folder.
  pub(super) dir: PathBuf,
  /// The open events file.
  pub(super) events: File,
  /// The open system file.
  pub(super) system: File,
  /// The first failure, shared with the emitters.
  pub(super) failure: Failure,
  /// The `write` calls made to the stretch files.
  #[cfg(test)]
  pub(super) writes: Arc<std::sync::atomic::AtomicUsize>,
}

/// Which stretch file a batch of lines goes to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
  /// The events file.
  Event,
  /// The system file.
  System,
}

impl Writer {
  /// Writes every queued line until a stop, or until every sender is gone.
  pub(super) fn drain(mut self, queue: &Receiver<Message>) {
    let mut batch = Vec::new();
    let mut next = None;

    loop {
      let Some(message) = next.take().or_else(|| queue.recv().ok()) else {
        break;
      };

      match message {
        Message::Event(line) => {
          next = gather(queue, Kind::Event, &line, &mut batch);
          self.write(Kind::Event, &batch);
        }
        Message::System(line) => {
          next = gather(queue, Kind::System, &line, &mut batch);
          self.write(Kind::System, &batch);
        }
        Message::Rotate { ordinal, done } => {
          let rotated = self.rotate(ordinal);

          if let Err(error) = &rotated {
            self.fail(error.clone());
          }

          notify(&self.run, Signal::Journal);
          let _gone = done.send(rotated.and_then(|()| self.failed()));
        }
        Message::Barrier(done) => {
          let _gone = done.send(self.failed());
        }
        Message::Stop => break,
      }
    }

    notify(&self.run, Signal::Journal);
  }

  /// Writes `batch`, whole lines of `kind`, with one `write_all`, then wakes the run's waiters.
  fn write(&mut self, kind: Kind, batch: &[u8]) {
    // One call per batch, on an unbuffered file: the lines reach the file as they are written, and a reader that meets
    // a torn last line leaves it alone. After a failure nothing more is written: a line appended to a torn fragment
    // would make one whole line that is not JSON.
    if self.failed().is_err() {
      return;
    }

    let (file, what) = match kind {
      Kind::Event => (&mut self.events, "an event line"),
      Kind::System => (&mut self.system, "a system line"),
    };

    #[cfg(test)]
    self.writes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    if let Err(error) = file.write_all(batch) {
      self.fail(format!("writing {what}: {error}"));
    }

    notify(&self.run, Signal::Journal);
  }

  /// Opens the stretch files of `ordinal` in place of the open ones.
  fn rotate(&mut self, ordinal: u64) -> Result<(), String> {
    let text = |error: crate::RunsError| the_store::WithCauses(&error).to_string();
    let events = create_stretch(&self.dir.join(events_name(ordinal))).map_err(text)?;
    let system = create_stretch(&self.dir.join(system_name(ordinal))).map_err(text)?;

    self.events = events;
    self.system = system;

    Ok(())
  }

  /// Records `error` as the writer's failure unless an earlier one is there.
  fn fail(&self, error: String) {
    tracing::warn!(%error, dir = %self.dir.display(), "the journal's writer failed");

    if let Ok(mut failure) = self.failure.lock()
      && failure.is_none()
    {
      *failure = Some(error);
    }
  }

  /// `Err` with the first failure, if there was one.
  fn failed(&self) -> Result<(), String> {
    match self.failure.lock() {
      Ok(failure) => failure.clone().map_or(Ok(()), Err),
      Err(_) => Err("the journal's failure record was poisoned".to_owned()),
    }
  }
}

/// Fills `batch` with `first` and the lines of `kind` queued behind it, up to [`QUEUE_LINES`] in all; returns the
/// first other message met, which is handled next, in its place.
fn gather(queue: &Receiver<Message>, kind: Kind, first: &[u8], batch: &mut Vec<u8>) -> Option<Message> {
  batch.clear();
  batch.extend_from_slice(first);

  for _ in 1..QUEUE_LINES {
    match (queue.try_recv(), kind) {
      (Ok(Message::Event(line)), Kind::Event) | (Ok(Message::System(line)), Kind::System) => {
        batch.extend_from_slice(&line);
      }
      (Ok(other), _) => return Some(other),
      (Err(_), _) => return None,
    }
  }

  None
}

#[cfg(test)]
mod tests;
