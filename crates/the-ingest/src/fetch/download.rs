//! One file's download: kept if present, else streamed into `<file>.part` (resuming one left by an earlier run),
//! checked against its published size and checksum, and renamed into place.
//!
//! It runs on the async runtime. Its file calls go to the store's lanes ([`disk`]), its bytes to a writer task of
//! their own ([`stream`](super::stream)), and every wait is raced against the fetch's cancel.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use reqwest::header::RANGE;
use the_adapter::{IngestError, RemoteFile};
use the_store::io::Lane;
use the_store::{Cancel, Key, Store};
use tokio::time::{Instant, sleep_until, timeout_at};
use tracing::field::Empty;
use tracing::{Instrument as _, Span, debug, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::disk::{self, Begin, Writing};
use super::hashes::Hashes;
use super::lock::{Hold, LOCK_WAIT_FIRST, LOCK_WAIT_MAX, Writes};
use super::partial::Partial;
use super::retry::{Failure, Retry};
use super::stream::{self, Feed, Stopped};
use super::{Fetched, FetchedFile, TARGET, fetch_error};
use crate::net::{Client, Exchange, from_io, silent};

/// What one fetch shares across its files.
pub(super) struct Fetcher {
  /// Receives each download's fingerprint; a fetch of plain files has no store and records none.
  pub(super) store: Option<Store>,
  /// The HTTP client, with the header the fetch sends.
  pub(super) client: Client,
  /// The source folder.
  pub(super) root: PathBuf,
  /// Raced against every wait.
  pub(super) cancel: Cancel,
  /// How each download retries and how long it waits.
  pub(super) retry: Retry,
  /// The whole fetch's progress bar.
  pub(super) overall: Span,
  /// Bytes every file has credited to `overall`, net of what restarts took back: the bar's true position.
  pub(super) credited: Arc<AtomicU64>,
  /// Bytes every file received from its host, those of a download that was started over included.
  pub(super) transferred: Arc<AtomicU64>,
  /// The downloads of this fetch that may still write.
  pub(super) writes: Writes,
}

/// How one wait of a stream ended.
enum Step {
  /// Bytes arrived.
  Data(bytes::Bytes),
  /// Bytes held long enough are due to be written.
  Due,
  /// The body ended.
  End,
  /// The stream stopped early: a failed read, a silent host, a cancel.
  Stopped(Failure),
}

impl Fetcher {
  /// Obtains one file: kept if present, else downloaded (or resumed), checked, and renamed into place.
  ///
  /// The bytes go to `<file>.part` until they are complete and checked. A resumed file that fails its checksum is
  /// downloaded once more from its first byte: the likeliest cause is a partial file left from an older version of
  /// the published file.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] if the file is there at another size than published; [`IngestError::Checksum`] if
  /// the bytes do not match the published SHA-256; [`IngestError::Fetch`] if the download fails (after retries, for a
  /// transient failure) or does not end at the published size; [`IngestError::Io`] on a filesystem error;
  /// [`IngestError::Cancelled`]; [`IngestError::Store`] if the fingerprint cannot be recorded.
  pub(super) async fn fetch_file(&self, file: &RemoteFile) -> Result<FetchedFile, IngestError> {
    self.obtain(file).await.map(|(fetched, _)| fetched)
  }

  /// As [`Fetcher::fetch_file`], and the BLAKE3 and SHA-256 of the bytes received, hashed as they streamed; `None`
  /// for a file that was already in place (it is kept unread).
  ///
  /// Another fetch writing the same file holds its lock: this one waits for it, trying again after a pause that
  /// doubles from [`LOCK_WAIT_FIRST`] to [`LOCK_WAIT_MAX`], and finds the file placed or resumes what it left.
  ///
  /// # Errors
  ///
  /// As [`Fetcher::fetch_file`].
  pub(super) async fn obtain(&self, file: &RemoteFile) -> Result<(FetchedFile, Option<(Key, String)>), IngestError> {
    let target = self.root.join(&file.path);
    let mut wait = LOCK_WAIT_FIRST;

    let (hold, hashes) = loop {
      let (at, published, writes) = (target.clone(), file.bytes, self.writes.clone());

      match self.leaf(move || disk::begin(&at, published, &writes)).await? {
        Begin::Present(bytes) => return Ok((self.keep(file, target, bytes)?, None)),
        Begin::Ready { hold, hashes } => break (Arc::new(hold), *hashes),
        Begin::Busy => {
          debug!(target: TARGET, file = %file.path, wait_ms = wait.as_millis(), "another fetch is writing it; waiting");

          tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Err(IngestError::Cancelled),
            () = tokio::time::sleep(wait) => {}
          }

          wait = (wait * 2).min(LOCK_WAIT_MAX);
        }
      }
    };

    let span = info_span!(
      target: TARGET,
      parent: &self.overall,
      "download",
      file = %file.path,
      indicatif.pb_show = Empty
    );

    if let Some(bytes) = file.bytes {
      span.pb_set_length(bytes);
    }

    self
      .complete(file, &target, hold, hashes, &span)
      .instrument(span.clone())
      .await
  }

  /// Downloads the rest of `file` into its partial file, whose bytes hash to `hashes`, and places it at `target`.
  ///
  /// # Errors
  ///
  /// As [`Fetcher::fetch_file`].
  async fn complete(
    &self,
    file: &RemoteFile,
    target: &Path,
    hold: Arc<Hold>,
    hashes: Hashes,
    span: &Span,
  ) -> Result<(FetchedFile, Option<(Key, String)>), IngestError> {
    // Bytes on disk from an interrupted run were hashed (only those their saved hashes do not cover); the download
    // resumes after them.
    let mut partial = Partial::new(target, hashes, self);
    let kept = partial.hashes.bytes > 0;

    let (blake3, sha256) = self.receive(file, target, &mut partial, kept, &hold, span).await?;
    let resumed = kept && !partial.restarted;
    let received = partial.hashes.bytes;

    let (store, url, at, from) = (
      self.store.clone(),
      file.url.clone(),
      target.to_path_buf(),
      partial.path.clone(),
    );

    // The rename and the fingerprint are one call-lane task, and the lock is given up in it: the writer gave its own
    // clone up before it reported, so no file is reported fetched while its lock file is still listed beside it.
    the_io::blocking(Lane::Call, &self.cancel, move |_| {
      let placed = disk::place(store.as_ref(), &url, &at, &from, received, blake3);
      drop(hold);

      placed
    })
    .await
    .map_err(|error| from_io(error, target))??;

    info!(target: TARGET, file = %file.path, bytes = received, "downloaded");

    let fetched = FetchedFile {
      path: file.path.clone(),
      bytes: received,
      outcome: if resumed { Fetched::Resumed } else { Fetched::Downloaded },
    };

    Ok((fetched, Some((blake3, sha256))))
  }

  /// A file already in the source folder at `bytes` bytes: kept unread, unless another size is published for it.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] if the published size is another; the file is left alone.
  fn keep(&self, file: &RemoteFile, target: PathBuf, bytes: u64) -> Result<FetchedFile, IngestError> {
    if let Some(published) = file.bytes.filter(|published| *published != bytes) {
      return Err(IngestError::Unrecognised {
        path: target,
        reason: format!("is {bytes} bytes, but the published file is {published}; move it aside to fetch it again"),
      });
    }

    self.credited.fetch_add(bytes, Ordering::Relaxed);
    self.overall.pb_inc(bytes);

    Ok(FetchedFile {
      path: file.path.clone(),
      bytes,
      outcome: Fetched::Present,
    })
  }

  /// Downloads what `partial` lacks and checks the whole against the published checksum; returns the file's BLAKE3
  /// and SHA-256.
  ///
  /// A failed attempt is retried as the fetch's policy says, after a pause in which it holds no network permit.
  ///
  /// # Arguments
  ///
  /// * `target` - where the file will go, to name it in an error.
  /// * `kept` - whether `partial` started from bytes an earlier run left. Such a file gets one more download from
  ///   its first byte if it fails its checksum.
  ///
  /// # Errors
  ///
  /// [`IngestError::Checksum`] if the bytes do not match the published SHA-256 (the partial file is removed), the
  /// download's own error once it is final, [`IngestError::Io`] if a partial file cannot be dropped.
  async fn receive(
    &self,
    file: &RemoteFile,
    target: &Path,
    partial: &mut Partial<'_>,
    kept: bool,
    hold: &Arc<Hold>,
    span: &Span,
  ) -> Result<(Key, String), IngestError> {
    loop {
      let mut tries = self.retry.tries();

      loop {
        let attempt = tries.next();

        // Defensive, unreachable today: every path that writes bytes it then fails to keep fails permanently, so no
        // retry follows it. Kept so a later change cannot resume from hashes that no longer describe the file.
        if attempt > 1 {
          let path = partial.path.clone();
          let on_disk = self.leaf(move || Ok(disk::length(&path))).await?;

          if on_disk != partial.hashes.bytes {
            let (path, published) = (partial.path.clone(), file.bytes);
            partial.hashes = self.leaf(move || disk::rehash(&path, published)).await?;
          }
        }

        match self.download(file, partial, hold, span).await {
          Ok(()) => break,
          Err(failure) => tries.failed(failure, &self.cancel, &file.path).await?,
        }
      }

      // Defensive, unreachable: hashes resumed from a saved state always had the bytes after it fed to them.
      let Some((blake3, sha256)) = partial.hashes.finish() else {
        let path = partial.path.clone();
        let _ = self.leaf(move || disk::drop_partial(&path)).await;

        return Err(fetch_error(&file.url, &"the saved hashes describe no partial file"));
      };

      let Some(expected) = file
        .sha256
        .as_ref()
        .filter(|expected| !expected.eq_ignore_ascii_case(&sha256))
      else {
        return Ok((blake3, sha256));
      };

      if kept && !partial.restarted {
        warn!(
          target: TARGET,
          file = %file.path,
          "the resumed file does not match its published checksum; downloading it once more from the start"
        );

        partial.renew().await?;

        continue;
      }

      let path = partial.path.clone();
      let _ = self.leaf(move || disk::drop_partial(&path)).await;

      return Err(IngestError::Checksum {
        path: target.to_path_buf(),
        algorithm: "SHA-256",
        expected: expected.clone(),
        actual: sha256,
      });
    }
  }

  /// One attempt at the rest of `file`, from byte `partial.hashes.bytes` on.
  ///
  /// The bytes are streamed to a writer that writes and hashes them on the leaf lane. When the stream ends (at the
  /// end of the body, at a broken connection or at a cancellation), the writer writes what it was handed, flushes the
  /// file and saves its hashes.
  ///
  /// # Errors
  ///
  /// A transient [`Failure`] if:
  ///
  /// - the request fails in a way that may pass;
  /// - the host goes silent for longer than [`Retry::stall`];
  /// - the body breaks off, or ends short of the published size.
  ///
  /// What arrived is kept, so the next attempt resumes after it. The attempt counts as progress if the file got far
  /// enough past the most it ever held.
  ///
  /// A permanent [`Failure`] if:
  ///
  /// - the host refuses the file for good;
  /// - it sends more than the published size (the partial file is removed);
  /// - a local write fails;
  /// - the fetch is cancelled (what arrived is kept for the next fetch to resume).
  async fn download(
    &self,
    file: &RemoteFile,
    partial: &mut Partial<'_>,
    hold: &Arc<Hold>,
    span: &Span,
  ) -> Result<(), Failure> {
    if file.bytes.is_some_and(|bytes| partial.hashes.bytes >= bytes) {
      return Ok(());
    }

    let (mut exchange, append) = self.ask(file, partial).await?;

    // A file that starts from its first byte has no saved hashes yet; any left beside it are another download's.
    let (path, fresh) = (partial.path.clone(), partial.hashes.bytes == 0);
    let out = self.leaf(move || disk::open(&path, append, fresh)).await?;

    let hashes = std::mem::replace(&mut partial.hashes, Hashes::new());
    let writing = Writing::new(out, hashes, partial.path.clone());
    let (mut feed, written) = stream::start(writing, Arc::clone(hold), partial.credit_to(span))?;

    let ended = self.stream(file, &mut exchange, &mut feed).await;

    // The network permit goes with the exchange, before the writer is waited for; closing the queue ends the writer.
    drop(exchange);
    drop(feed);

    let written = written.await.map_err(|_| {
      Failure::permanent(IngestError::io(
        &partial.path,
        std::io::Error::other("the writer stopped"),
      ))
    })?;

    let Some(hashes) = written.hashes else {
      let failed = written.failed.unwrap_or(IngestError::Cancelled);

      return Err(Failure::permanent(failed));
    };

    partial.hashes = hashes;

    if let Some(failed) = written.failed {
      return Err(Failure::permanent(failed));
    }

    let received = partial.hashes.bytes;
    let progressed = partial.advanced(self.retry.progress);

    if let Some(failure) = ended {
      return Err(failure.with_progress(progressed));
    }

    match file.bytes {
      Some(bytes) if received < bytes => Err(
        Failure::transient(fetch_error(
          &file.url,
          &format!("the body ended after {received} of {bytes} bytes"),
        ))
        .with_progress(progressed),
      ),
      Some(bytes) if received > bytes => {
        let path = partial.path.clone();
        let _ = self.leaf(move || disk::drop_partial(&path)).await;

        Err(Failure::permanent(fetch_error(
          &file.url,
          &format!("received {received} bytes, more than the published {bytes}"),
        )))
      }
      _ => Ok(()),
    }
  }

  /// Streams the body of `exchange` into `feed`, raced against the cancel, the host's silence and the due time of
  /// the bytes held.
  ///
  /// Returns what ended the stream before the end of the body, if anything did: a transient failure for a read that
  /// failed (a broken connection, a host silent for too long), a permanent one for a cancellation or a writer that
  /// stopped. The bytes that arrived before it are handed to the writer like any others.
  async fn stream(&self, file: &RemoteFile, exchange: &mut Exchange, feed: &mut Feed) -> Option<Failure> {
    let stall = self.retry.stall;
    let mut quiet = Instant::now() + stall;

    loop {
      let due = feed.due();

      let step = tokio::select! {
        biased;
        () = self.cancel.cancelled() => Step::Stopped(Failure::permanent(IngestError::Cancelled)),
        () = sleep_until(due.unwrap_or(quiet)), if due.is_some() => Step::Due,
        read = timeout_at(quiet, exchange.response.chunk()) => match read {
          Ok(Ok(Some(bytes))) => Step::Data(bytes),
          Ok(Ok(None)) => Step::End,
          Ok(Err(error)) => Step::Stopped(Failure::request(&file.url, &error)),
          Err(_) => Step::Stopped(silent(&file.url, stall)),
        },
      };

      let handed = match step {
        Step::Data(bytes) => {
          quiet = Instant::now() + stall;
          feed.push(&bytes).await
        }
        Step::Due => feed.hand().await,
        Step::End => return feed.hand().await.err().map(|stopped| self.stopped(file, &stopped)),
        Step::Stopped(failure) => {
          let _ = feed.hand().await;

          return Some(failure);
        }
      };

      if let Err(stopped) = handed {
        return Some(self.stopped(file, &stopped));
      }
    }
  }

  /// The failure of a stream whose writer stopped taking buffers; the writer's own error replaces it.
  fn stopped(&self, file: &RemoteFile, _: &Stopped) -> Failure {
    debug!(target: TARGET, file = %file.path, root = %self.root.display(), "the writer stopped taking buffers");

    Failure::permanent(fetch_error(&file.url, &"the writer stopped"))
  }

  /// Runs `work`, a file call, on the store's leaf lane; refused once the fetch is cancelled.
  ///
  /// # Errors
  ///
  /// What `work` returns; [`IngestError::Cancelled`] if the fetch was cancelled first; [`from_io`]'s mapping of a
  /// lane that cannot start or a panic.
  pub(super) async fn leaf<T: Send + 'static>(
    &self,
    work: impl FnOnce() -> Result<T, IngestError> + Send + 'static,
  ) -> Result<T, IngestError> {
    the_io::blocking(Lane::Leaf, &self.cancel, move |_| work())
      .await
      .map_err(|error| from_io(error, &self.root))?
  }

  /// The headers a download asks with: the file as it is stored, from byte `have` on.
  pub(super) fn asked(have: u64) -> Vec<(reqwest::header::HeaderName, String)> {
    let mut asked = vec![(reqwest::header::ACCEPT_ENCODING, "identity".to_owned())];

    if have > 0 {
      asked.push((RANGE, format!("bytes={have}-")));
    }

    asked
  }
}
