//! One file's `.part` download across its attempts: where its bytes go, the hashes of what it holds, how far it ever
//! got, and its share of the whole fetch's progress bar.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use the_adapter::IngestError;
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::PARTIAL;
use super::download::Fetcher;
use super::hashes::Hashes;
use super::state::{discard, hash_partial, save};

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
  credited: u64,
  /// The fetch the file belongs to, for its progress bar.
  fetcher: &'a Fetcher<'a>,
}

impl<'a> Partial<'a> {
  /// The partial download of `target` as an earlier run left it, or an empty one.
  ///
  /// Bytes on disk are hashed (only those their saved hashes do not cover), so the download can resume after them;
  /// they are credited to the whole fetch's bar. A partial file longer than the `published` size, if there is one,
  /// is dropped.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the partial file cannot be read or removed.
  pub(super) fn open(target: &Path, published: Option<u64>, fetcher: &'a Fetcher<'a>) -> Result<Self, IngestError> {
    let path = partial_path(target);
    let hashes = hash_partial(&path, published)?;

    let mut partial = Self {
      most: hashes.bytes,
      hashes,
      path,
      restarted: false,
      credited: 0,
      fetcher,
    };

    partial.credit(partial.hashes.bytes);

    Ok(partial)
  }

  /// Advances the whole fetch's bar by `bytes` of this file.
  pub(super) fn credit(&mut self, bytes: u64) {
    self.credited += bytes;
    self.fetcher.credited.fetch_add(bytes, Ordering::Relaxed);
    self.fetcher.overall.pb_inc(bytes);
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
  /// [`IngestError::Io`] if the file or its saved hashes exist and cannot be removed.
  pub(super) fn restart(&mut self) -> Result<(), IngestError> {
    self.hashes = Hashes::new();
    self.restarted = true;

    let before = self.fetcher.credited.fetch_sub(self.credited, Ordering::Relaxed);

    self
      .fetcher
      .overall
      .pb_set_position(before.saturating_sub(self.credited));

    self.credited = 0;

    discard(&self.path)
  }

  // The bytes dropped were not this file's (the start of an older version of it, say), so they say nothing about how
  // far a download of this file ever got. Kept, they would hide the progress of every attempt that follows: none
  // could get past a mark the file itself never reached.
  /// [`Partial::restart`] for bytes that turned out not to be the start of the file: progress is measured afresh.
  ///
  /// # Errors
  ///
  /// As [`Partial::restart`].
  pub(super) fn renew(&mut self) -> Result<(), IngestError> {
    self.most = 0;

    self.restart()
  }

  /// Whether the file now holds at least `step` bytes more than it ever did; remembers the most it held.
  pub(super) fn advanced(&mut self, step: u64) -> bool {
    let held = self.hashes.bytes;
    let advanced = held >= self.most.saturating_add(step);
    self.most = self.most.max(held);

    advanced
  }

  // The order matters: the hashes are saved only for bytes already flushed, so after a power cut the saved state
  // never covers bytes the disk lost. The state carries the file's stamp after its last write, and is used only
  // while the file keeps it, so it is saved once, when the writing stops: a state saved in the middle of a stream
  // would be out of date at the next write. A process killed outright saves nothing, and the next fetch reads its
  // partial file once in full.
  /// Flushes the file to disk, then saves the hashes of its whole blocks beside it, with its stamp.
  ///
  /// Call it once nothing more is written to `out` in this attempt.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the flush, the file's metadata or the save fails.
  pub(super) fn checkpoint(&self, out: &File) -> Result<(), IngestError> {
    let io = |source| IngestError::io(&self.path, source);

    out.sync_all().map_err(io)?;

    let meta = out.metadata().map_err(io)?;

    save(&self.path, &self.hashes, &meta)
  }
}
