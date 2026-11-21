//! One file's `.part` download across its attempts: where its bytes go, the hashes of what it holds, how far it ever
//! got, and its share of the whole fetch's progress bar.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use the_adapter::IngestError;
use tracing::Span;
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::PARTIAL;
use super::disk;
use super::download::Fetcher;
use super::hashes::Hashes;
use super::stream::Credit;

/// `<target>.part`: where `target` is written until it is complete and checked.
pub(super) fn partial_path(target: &Path) -> PathBuf {
  let mut name = target.as_os_str().to_owned();
  name.push(PARTIAL);

  PathBuf::from(name)
}

/// The state of one file's `.part` download across its attempts.
pub(super) struct Partial<'a> {
  /// Where the bytes go: `<file>.part`.
  pub(super) path: PathBuf,
  /// The hashes of the bytes in `path`, and how many there are.
  pub(super) hashes: Hashes,
  /// Whether bytes on disk were dropped and the file came again from its start.
  pub(super) restarted: bool,
  /// The most bytes the file ever held: an attempt that gets well past it made progress.
  most: u64,
  /// Bytes this file has credited to the whole fetch's bar, taken back if they are dropped.
  credited: Arc<AtomicU64>,
  /// The fetch the file belongs to, for its progress bar.
  fetcher: &'a Fetcher,
}

impl<'a> Partial<'a> {
  /// The partial download of `target` whose bytes on disk hash to `hashes` (none, for a file not started).
  ///
  /// The bytes on disk are credited to the whole fetch's bar, so the download can resume after them.
  pub(super) fn new(target: &Path, hashes: Hashes, fetcher: &'a Fetcher) -> Self {
    let partial = Self {
      most: hashes.bytes,
      path: partial_path(target),
      hashes,
      restarted: false,
      credited: Arc::new(AtomicU64::new(0)),
      fetcher,
    };

    partial.credit(partial.hashes.bytes);

    partial
  }

  /// Advances the whole fetch's bar by `bytes` of this file.
  pub(super) fn credit(&self, bytes: u64) {
    self.credited.fetch_add(bytes, Ordering::Relaxed);
    self.fetcher.credited.fetch_add(bytes, Ordering::Relaxed);
    self.fetcher.overall.pb_inc(bytes);
  }

  /// Where the writer of an attempt credits the bytes it writes: this file's share, the fetch's, and `span`.
  pub(super) fn credit_to(&self, span: &Span) -> Credit {
    Credit {
      file: Arc::clone(&self.credited),
      all: Arc::clone(&self.fetcher.credited),
      transferred: Arc::clone(&self.fetcher.transferred),
      overall: self.fetcher.overall.clone(),
      span: span.clone(),
    }
  }

  // Without this, a resumed file whose host then refuses the range would count its partial bytes twice: once found on
  // disk, once streamed again.
  /// Drops the bytes on disk, so the next attempt downloads from the first byte.
  ///
  /// Their saved hashes go with them, their credit is taken back off the whole fetch's bar, and the hashes start
  /// anew. The most the file ever held is kept: a host that makes every attempt start over is not making progress.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the file or its saved hashes exist and cannot be removed; [`IngestError::Cancelled`] if
  /// the fetch was cancelled first.
  pub(super) async fn restart(&mut self) -> Result<(), IngestError> {
    self.hashes = Hashes::new();
    self.restarted = true;

    let mine = self.credited.swap(0, Ordering::Relaxed);
    let before = self.fetcher.credited.fetch_sub(mine, Ordering::Relaxed);

    self.fetcher.overall.pb_set_position(before.saturating_sub(mine));

    let path = self.path.clone();

    self.fetcher.leaf(move || disk::drop_partial(&path)).await
  }

  // The bytes dropped were not this file's (the start of an older version of it, say), so they say nothing about how
  // far a download of this file ever got. Kept, they would hide the progress of every attempt that follows: none
  // could get past a mark the file itself never reached.
  /// [`Partial::restart`] for bytes that turned out not to be the start of the file: progress is measured afresh.
  ///
  /// # Errors
  ///
  /// As [`Partial::restart`].
  pub(super) async fn renew(&mut self) -> Result<(), IngestError> {
    self.most = 0;

    self.restart().await
  }

  /// Whether the file now holds at least `step` bytes more than it ever did; remembers the most it held.
  pub(super) fn advanced(&mut self, step: u64) -> bool {
    let held = self.hashes.bytes;
    let advanced = held >= self.most.saturating_add(step);
    self.most = self.most.max(held);

    advanced
  }
}
