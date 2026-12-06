//! One attempt's bytes on their way from the socket to the partial file: a few recycled buffers, the socket side that
//! fills them ([`Feed`]), and the writer task that writes and hashes them one at a time on the store's leaf lane.
//!
//! The writer is a task of its own. It holds the download's lock and ticket, so a download dropped in the middle of
//! its body still has every buffer it received written, then a closing checkpoint, before the lock is let go.

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use the_adapter::IngestError;
use the_store::Cancel;
use the_store::io::Lane;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;
use tracing::Span;
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::disk::{self, Writing};
use super::hashes::{CHUNK, Hashes};
use super::lock::Hold;
use crate::net::from_io;

/// Buffers of one stream: the socket fills one while the writer writes another and the rest wait between them.
pub(super) const BUFFERS: usize = 4;

// A full buffer is written and hashed at once. On a slow link a buffer takes long to fill: what arrived is then
// written anyway, so the progress shown does not stand still while bytes keep arriving, and a reader of the partial
// file finds them.
/// The longest a stream holds bytes it received before it hands them to the writer.
pub(super) const WRITE_EVERY: Duration = Duration::from_millis(250);

/// One buffer of a stream: up to [`CHUNK`] bytes.
pub(super) struct Piece {
  /// The bytes.
  bytes: Vec<u8>,
  /// Where the stream goes, for the test's count of live buffers.
  #[cfg(test)]
  path: PathBuf,
}

impl Piece {
  /// An empty buffer of the stream into `path`.
  #[cfg_attr(
    not(test),
    expect(unused_variables, reason = "the path is only counted by the tests")
  )]
  fn new(path: &std::path::Path) -> Self {
    #[cfg(test)]
    super::gauge::rise(path, super::gauge::Kind::Buffers);

    Self {
      bytes: Vec::with_capacity(CHUNK),
      #[cfg(test)]
      path: path.to_path_buf(),
    }
  }
}

impl Deref for Piece {
  type Target = [u8];

  fn deref(&self) -> &[u8] {
    &self.bytes
  }
}

#[cfg(test)]
impl Drop for Piece {
  fn drop(&mut self) {
    super::gauge::fall(&self.path, super::gauge::Kind::Buffers);
  }
}

/// Where a download's progress goes: its own credit, the whole fetch's, the bytes received, and the two bars.
pub(super) struct Credit {
  /// What this file credited to the whole fetch's bar.
  pub(super) file: Arc<AtomicU64>,
  /// What every file credited to it.
  pub(super) all: Arc<AtomicU64>,
  /// Bytes every file received.
  pub(super) transferred: Arc<AtomicU64>,
  /// The whole fetch's bar.
  pub(super) overall: Span,
  /// This file's bar.
  pub(super) span: Span,
}

impl Credit {
  /// Counts `bytes` written, the file now `position` bytes long.
  fn add(&self, bytes: u64, position: u64) {
    self.file.fetch_add(bytes, Ordering::Relaxed);
    self.all.fetch_add(bytes, Ordering::Relaxed);
    self.overall.pb_inc(bytes);
    self.transferred.fetch_add(bytes, Ordering::Relaxed);
    self.span.pb_set_position(position);
  }
}

/// What the writer of one attempt hands back once its queue closed: the hashes of everything the partial file
/// holds, and the first failure, if any.
pub(super) struct Written {
  /// The hashes, `None` if the writer lost them (a write task that panicked).
  pub(super) hashes: Option<Hashes>,
  /// The first failure of a write or a checkpoint.
  pub(super) failed: Option<IngestError>,
}

/// The writer stopped taking buffers: a write failed.
#[derive(Debug)]
pub(super) struct Stopped;

/// The socket side of a stream: fills buffers and hands each, full or due, to the writer.
///
/// Dropped in the middle of a body (a cancel, an aborted task), it hands the buffer it holds to the writer, so what
/// arrived is kept.
pub(super) struct Feed {
  /// Full buffers, to the writer; it holds every buffer there is, so a send never waits.
  full: mpsc::Sender<Piece>,
  /// Written buffers, back from the writer.
  free: mpsc::Receiver<Piece>,
  /// Buffers made so far, at most [`BUFFERS`].
  made: usize,
  /// The buffer being filled.
  current: Option<Piece>,
  /// When bytes were last handed on.
  handed: Instant,
  /// The partial file, to name the buffers.
  path: PathBuf,
}

impl Feed {
  /// Takes `bytes` into buffers, handing each one on as it fills; waits for a free buffer when all are in use.
  ///
  /// # Errors
  ///
  /// [`Stopped`] once the writer stopped taking buffers.
  pub(super) async fn push(&mut self, mut bytes: &[u8]) -> Result<(), Stopped> {
    while !bytes.is_empty() {
      let mut piece = match self.current.take() {
        Some(piece) => piece,
        None => self.free_piece().await?,
      };

      let take = bytes.len().min(CHUNK - piece.bytes.len());
      piece.bytes.extend_from_slice(&bytes[..take]);
      bytes = &bytes[take..];

      self.current = Some(piece);

      if self.current.as_ref().is_some_and(|piece| piece.bytes.len() == CHUNK) {
        self.hand().await?;
      }
    }

    Ok(())
  }

  /// Hands the buffer being filled to the writer, if it holds anything.
  ///
  /// # Errors
  ///
  /// [`Stopped`] once the writer stopped taking buffers.
  pub(super) async fn hand(&mut self) -> Result<(), Stopped> {
    self.handed = Instant::now();

    match self.current.take() {
      Some(piece) if !piece.bytes.is_empty() => self.full.send(piece).await.map_err(|_| Stopped),
      Some(piece) => {
        self.current = Some(piece);

        Ok(())
      }
      None => Ok(()),
    }
  }

  /// When the bytes held must be handed on, if any are held.
  pub(super) fn due(&self) -> Option<Instant> {
    self
      .current
      .as_ref()
      .filter(|piece| !piece.bytes.is_empty())
      .map(|_| self.handed + WRITE_EVERY)
  }

  /// A buffer to fill: a new one while fewer than [`BUFFERS`] exist, else the next one the writer gives back.
  async fn free_piece(&mut self) -> Result<Piece, Stopped> {
    if self.made < BUFFERS {
      self.made += 1;

      return Ok(Piece::new(&self.path));
    }

    self.free.recv().await.ok_or(Stopped)
  }
}

impl Drop for Feed {
  fn drop(&mut self) {
    // The queue holds every buffer there is, so it always has room for this one.
    if let Some(piece) = self.current.take().filter(|piece| !piece.bytes.is_empty()) {
      let _ = self.full.try_send(piece);
    }
  }
}

/// Starts the writer of one attempt on the runtime, writing into `writing`.
///
/// It holds `hold` until its last write and its closing checkpoint are done. Returns the socket side, and where the
/// writer says how it ended.
///
/// # Errors
///
/// [`IngestError::Io`] at the partial file if the runtime cannot start.
pub(super) fn start(
  writing: Writing,
  hold: Arc<Hold>,
  credit: Credit,
) -> Result<(Feed, oneshot::Receiver<Written>), IngestError> {
  let runtime = the_io::try_runtime().map_err(|error| from_io(error, &writing.path))?;

  let (full, queue) = mpsc::channel(BUFFERS);
  let (back, free) = mpsc::channel(BUFFERS);
  let (told, written) = oneshot::channel();
  let path = writing.path.clone();

  runtime.spawn(write_all(writing, queue, back, hold, credit, told));

  let feed = Feed {
    full,
    free,
    made: 0,
    current: None,
    handed: Instant::now(),
    path,
  };

  Ok((feed, written))
}

// The writer runs on its own: an attempt dropped in the middle of its body (a cancel, an aborted task) leaves it to
// write what it was handed, save a closing checkpoint, and let go of the lock after.
/// The writer of one attempt: each buffer written and hashed on the leaf lane, one at a time, then the closing
/// checkpoint; gives `hold` up after them, then tells `told` how it ended.
async fn write_all(
  writing: Writing,
  mut queue: mpsc::Receiver<Piece>,
  back: mpsc::Sender<Piece>,
  hold: Arc<Hold>,
  credit: Credit,
  told: oneshot::Sender<Written>,
) {
  // The writes are the download's own and never cancelled: once handed over, a buffer is written.
  let never = Cancel::new();
  let path = writing.path.clone();
  let mut writing = Some(writing);
  let mut lost = None;

  while let Some(piece) = queue.recv().await {
    let Some(state) = writing.take() else { continue };

    if state.failed.is_some() {
      // Nothing more is written; the socket side sees the queue close at its next send.
      queue.close();
      writing = Some(state);

      continue;
    }

    let bytes = piece.len() as u64;

    match the_io::blocking(Lane::Leaf, &never, move |_| disk::write(state, piece)).await {
      Ok((state, mut piece)) => {
        if state.failed.is_none() {
          credit.add(bytes, state.hashes.bytes);
        }

        writing = Some(state);
        piece.bytes.clear();

        // The socket side may be gone; the buffer then goes with this.
        let _ = back.try_send(piece);
      }
      Err(error) => {
        lost = Some(from_io(error, &path));
        queue.close();
      }
    }
  }

  let written = match writing {
    Some(state) => match the_io::blocking(Lane::Leaf, &never, move |_| disk::close(state)).await {
      Ok(state) => Written {
        failed: state.failed,
        hashes: Some(state.hashes),
      },
      Err(error) => Written {
        hashes: None,
        failed: Some(from_io(error, &path)),
      },
    },
    None => Written {
      hashes: None,
      failed: lost,
    },
  };

  // Given up before the attempt hears of the end: a download that goes on to place its file then holds the last
  // clone, so the lock is free by the time the file is reported.
  drop(hold);

  // The attempt may have been dropped: nobody listens then, and the hashes go.
  let _ = told.send(written);
}
