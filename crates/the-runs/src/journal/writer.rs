//! The journal's writer thread: emitters queue whole lines, one thread writes each with one `write` call, and a
//! seal rotates the stretch files behind every line queued before it.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use super::stretch::{create_stretch, events_name, system_name};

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
  /// The live folder.
  pub(super) dir: PathBuf,
  /// The open events file.
  pub(super) events: File,
  /// The open system file.
  pub(super) system: File,
  /// The first failure, shared with the emitters.
  pub(super) failure: Failure,
}

impl Writer {
  /// Writes every queued line until a stop, or until every sender is gone.
  pub(super) fn drain(mut self, queue: &Receiver<Message>) {
    while let Ok(message) = queue.recv() {
      match message {
        // One `write_all` per line, on an unbuffered file: a line reaches the file as it is written, and a reader
        // that meets a torn last line leaves it alone. After a failure nothing more is written: a line appended to a
        // torn fragment would make one whole line that is not JSON.
        Message::Event(line) => {
          if self.failed().is_ok()
            && let Err(error) = self.events.write_all(&line)
          {
            self.fail(format!("writing an event line: {error}"));
          }
        }
        Message::System(line) => {
          if self.failed().is_ok()
            && let Err(error) = self.system.write_all(&line)
          {
            self.fail(format!("writing a system line: {error}"));
          }
        }
        Message::Rotate { ordinal, done } => {
          let rotated = self.rotate(ordinal);

          if let Err(error) = &rotated {
            self.fail(error.clone());
          }

          let _gone = done.send(rotated.and_then(|()| self.failed()));
        }
        Message::Barrier(done) => {
          let _gone = done.send(self.failed());
        }
        Message::Stop => break,
      }
    }
  }

  /// Opens the stretch files of `ordinal` in place of the open ones.
  fn rotate(&mut self, ordinal: u64) -> Result<(), String> {
    let events = create_stretch(&self.dir.join(events_name(ordinal))).map_err(|error| error.to_string())?;
    let system = create_stretch(&self.dir.join(system_name(ordinal))).map_err(|error| error.to_string())?;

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
