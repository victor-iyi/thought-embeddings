//! One file's download: kept if present, else streamed into `<file>.part` (resuming one left by an earlier run),
//! checked against its published size and checksum, and renamed into place.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use the_adapter::{IngestError, RemoteFile};
use the_store::{Cancel, Key, Store};
use tracing::field::Empty;
use tracing::{Span, debug, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::hashes::CHUNK;
use super::partial::Partial;
use super::retry::{Failure, Retry};
use super::state::{discard, forget, hash_partial};
use super::{Fetched, FetchedFile, TARGET, fetch_error};

// A full piece is written and hashed at once. On a slow link a piece takes long to fill: what arrived is then written
// anyway, so the progress shown does not stand still while bytes keep arriving.
/// The longest a download gathers the bytes it receives before it writes, hashes and reports them.
const WRITE_EVERY: Duration = Duration::from_millis(250);

/// The start offset of a `Content-Range: bytes <start>-<end>/<total>` header, if it parses.
pub(super) fn range_start(header: &str) -> Option<u64> {
  header
    .trim()
    .strip_prefix("bytes ")?
    .split_once('-')?
    .0
    .trim()
    .parse()
    .ok()
}

/// What one fetch shares across its files.
pub(super) struct Fetcher<'a> {
  /// Receives each download's fingerprint.
  pub(super) store: &'a Store,
  /// The HTTP client.
  pub(super) agent: &'a ureq::Agent,
  /// The source folder.
  pub(super) root: &'a Path,
  /// Checked before every read of a reply and during pauses.
  pub(super) cancel: &'a Cancel,
  /// How each download retries and how long it waits.
  pub(super) retry: &'a Retry,
  /// The whole fetch's progress bar.
  pub(super) overall: &'a Span,
  /// Bytes every file has credited to `overall`, net of what restarts took back: the bar's true position.
  pub(super) credited: &'a AtomicU64,
  /// Bytes every file received from its host, those of a download that was started over included.
  pub(super) transferred: &'a AtomicU64,
}

impl Fetcher<'_> {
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
  pub(super) fn fetch_file(&self, file: &RemoteFile) -> Result<FetchedFile, IngestError> {
    let target = self.root.join(&file.path);

    if let Ok(meta) = fs::metadata(&target) {
      return self.keep(file, target, meta.len());
    }

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(|source| IngestError::io(parent, source))?;
    }

    let span = info_span!(
      target: TARGET,
      parent: self.overall,
      "download",
      file = %file.path,
      indicatif.pb_show = Empty
    );

    if let Some(bytes) = file.bytes {
      span.pb_set_length(bytes);
    }

    let _entered = span.enter();

    // Bytes on disk from an interrupted run are hashed (only those their saved hashes do not cover), then the
    // download resumes after them.
    let mut partial = Partial::open(&target, file.bytes, self)?;
    let kept = partial.hashes.bytes > 0;

    let blake3 = self.receive(file, &target, &mut partial, kept, &span)?;
    let resumed = kept && !partial.restarted;

    self.place(file, &target, &partial.path, partial.hashes.bytes, blake3)?;
    info!(target: TARGET, file = %file.path, bytes = partial.hashes.bytes, "downloaded");

    Ok(FetchedFile {
      path: file.path.clone(),
      bytes: partial.hashes.bytes,
      outcome: if resumed { Fetched::Resumed } else { Fetched::Downloaded },
    })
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

  /// Downloads what `partial` lacks and checks the whole against the published checksum; returns the file's BLAKE3.
  ///
  /// A failed attempt is retried as the fetch's policy says.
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
  fn receive(
    &self,
    file: &RemoteFile,
    target: &Path,
    partial: &mut Partial<'_>,
    kept: bool,
    span: &Span,
  ) -> Result<Key, IngestError> {
    loop {
      self.retry.run(self.cancel, &file.path, |attempt| {
        // Defensive, unreachable today: every path that writes bytes it then fails to keep fails permanently, so no
        // retry follows it. Kept so a later change cannot resume from hashes that no longer describe the file.
        if attempt > 1 && fs::metadata(&partial.path).map_or(0, |meta| meta.len()) != partial.hashes.bytes {
          partial.hashes = hash_partial(&partial.path, file.bytes)?;
        }

        self.download(file, partial, span)
      })?;

      // Defensive, unreachable: hashes resumed from a saved state always had the bytes after it fed to them.
      let Some((blake3, sha256)) = partial.hashes.finish() else {
        let _ = discard(&partial.path);

        return Err(fetch_error(&file.url, &"the saved hashes describe no partial file"));
      };

      let Some(expected) = file
        .sha256
        .as_ref()
        .filter(|expected| !expected.eq_ignore_ascii_case(&sha256))
      else {
        return Ok(blake3);
      };

      if kept && !partial.restarted {
        warn!(
          target: TARGET,
          file = %file.path,
          "the resumed file does not match its published checksum; downloading it once more from the start"
        );

        partial.renew()?;

        continue;
      }

      let _ = discard(&partial.path);

      return Err(IngestError::Checksum {
        path: target.to_path_buf(),
        algorithm: "SHA-256",
        expected: expected.clone(),
        actual: sha256,
      });
    }
  }

  /// Renames the complete, checked `partial` file to `target` and records its fingerprint `blake3` in the store.
  ///
  /// # Arguments
  ///
  /// * `received` - the bytes the hashes cover: what the partial file must hold.
  ///
  /// # Errors
  ///
  /// [`IngestError::Fetch`] if the partial file does not hold exactly the bytes received (it is removed),
  /// [`IngestError::Io`] on a filesystem error, [`IngestError::Store`] if the fingerprint cannot be recorded.
  fn place(
    &self,
    file: &RemoteFile,
    target: &Path,
    partial: &Path,
    received: u64,
    blake3: Key,
  ) -> Result<(), IngestError> {
    // The checksums vouch for the bytes received; the fingerprint is recorded only if the file holds exactly those.
    // Defensive, unreachable unless something else writes to the `.part` file meanwhile.
    let meta = fs::metadata(partial).map_err(|source| IngestError::io(partial, source))?;

    if meta.len() != received {
      let _ = discard(partial);

      return Err(fetch_error(
        &file.url,
        &format!("{} bytes on disk after receiving {received}", meta.len()),
      ));
    }

    // The saved hashes go first, so none is ever left beside a finished file.
    forget(partial)?;
    fs::rename(partial, target).map_err(|source| IngestError::io(target, source))?;

    if let Some(parent) = target.parent() {
      sync_dir(parent);
    }

    let meta = fs::metadata(target).map_err(|source| IngestError::io(target, source))?;

    Ok(self.store.remember_fingerprint(target, &meta, blake3)?)
  }

  /// One attempt at the rest of `file`, from byte `partial.hashes.bytes` on.
  ///
  /// The bytes are streamed into the `.part` file and hashed as they are written. When the stream ends (at the end
  /// of the body, at a broken connection or at a cancellation), the file is flushed and its hashes saved.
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
  /// - the fetch is cancelled (checked before every read; what arrived is kept for the next fetch to resume).
  fn download(&self, file: &RemoteFile, partial: &mut Partial<'_>, span: &Span) -> Result<(), Failure> {
    if file.bytes.is_some_and(|bytes| partial.hashes.bytes >= bytes) {
      return Ok(());
    }

    let (reply, append) = self.ask(file, partial)?;

    // A file that starts from its first byte has no saved hashes yet; any left beside it are another download's.
    if partial.hashes.bytes == 0 {
      forget(&partial.path)?;
    }

    let mut out = OpenOptions::new()
      .create(true)
      .write(true)
      .append(append)
      .truncate(!append)
      .open(&partial.path)
      .map_err(|source| IngestError::io(&partial.path, source))?;

    let ended = self.stream(file, partial, span, reply.into_body().into_reader(), &mut out)?;

    // Flushed and saved however the stream ended, so the next attempt (or the next fetch) resumes after these bytes.
    partial.checkpoint(&out)?;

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
        let _ = discard(&partial.path);

        Err(Failure::permanent(fetch_error(
          &file.url,
          &format!("received {received} bytes, more than the published {bytes}"),
        )))
      }
      _ => Ok(()),
    }
  }

  /// Asks the host for `file` from byte `partial.hashes.bytes` on.
  ///
  /// The file is asked for as it is stored (`Accept-Encoding: identity`), so the offset it resumes from, its size
  /// and its checksum all count the same bytes.
  ///
  /// A host is not trusted to resume if it ignores the range, answers it from another offset, or cannot satisfy it
  /// (`416`, as for a partial file that is already whole when no size is published). The partial file is then
  /// dropped ([`Partial::restart`]) and the file comes again from its start.
  ///
  /// Returns the reply, and whether its body continues the partial file (`false`: it is the file from its first
  /// byte).
  ///
  /// # Errors
  ///
  /// A [`Failure`], transient or permanent as [`Failure::request`] and [`Failure::status`] decide; a transient one
  /// after a range the host answered wrongly or could not satisfy (the next attempt asks for the whole file); a
  /// permanent one if the partial file cannot be dropped.
  fn ask(
    &self,
    file: &RemoteFile,
    partial: &mut Partial<'_>,
  ) -> Result<(ureq::http::Response<ureq::Body>, bool), Failure> {
    let have = partial.hashes.bytes;
    let mut request = self.agent.get(&file.url).header("Accept-Encoding", "identity");

    if have > 0 {
      request = request.header("Range", format!("bytes={have}-"));
    }

    let reply = request
      .config()
      .http_status_as_error(false)
      .build()
      .call()
      .map_err(|error| Failure::request(&file.url, &error))?;

    let status = reply.status().as_u16();

    if status == 416 && have > 0 {
      warn!(
        target: TARGET,
        file = %file.path,
        "the host cannot satisfy the resumed range; downloading from the start"
      );

      partial.restart()?;

      return Err(Failure::transient(fetch_error(&file.url, &"range not satisfiable")));
    }

    if let Some(refused) = Failure::status(&file.url, &reply) {
      return Err(refused);
    }

    if status != 206 {
      if have > 0 {
        warn!(target: TARGET, file = %file.path, status, "the host does not resume; downloading from the start");
        partial.restart()?;
      }

      return Ok((reply, false));
    }

    let start = reply
      .headers()
      .get("content-range")
      .and_then(|value| value.to_str().ok())
      .and_then(range_start);

    if start.is_some_and(|start| start != have) {
      warn!(
        target: TARGET,
        file = %file.path,
        ?start,
        asked = have,
        "the host answered another range; downloading from the start"
      );

      partial.restart()?;

      return Err(Failure::transient(fetch_error(
        &file.url,
        &"the host answered another range",
      )));
    }

    Ok((reply, true))
  }

  /// Streams `body` into `out`, a piece at a time.
  ///
  /// Each piece is written, hashed and credited to the progress bars at once.
  ///
  /// Returns what ended the stream before the end of the body, if anything did: a transient failure for a read that
  /// failed (a broken connection, a host silent for too long), a permanent one for a cancellation. The bytes that
  /// arrived before it are written and hashed like any others.
  ///
  /// # Errors
  ///
  /// A permanent [`Failure`] if a piece cannot be written.
  fn stream(
    &self,
    file: &RemoteFile,
    partial: &mut Partial<'_>,
    span: &Span,
    mut body: impl Read,
    out: &mut File,
  ) -> Result<Option<Failure>, Failure> {
    let mut buffer = vec![0_u8; CHUNK];
    let mut filled = 0;
    let mut written = Instant::now();

    loop {
      // Looked at before every read, so a cancellation waits for one read at most, never for a piece to fill.
      let step = if self.cancel.is_cancelled() {
        Err(Failure::permanent(IngestError::Cancelled))
      } else {
        body
          .read(&mut buffer[filled..])
          .map_err(|error| Failure::transient(fetch_error(&file.url, &error)))
      };

      let (read, stopped) = match step {
        Ok(read) => (read, None),
        Err(failure) => (0, Some(failure)),
      };

      filled += read;

      // One write and one pass of each hash per full piece. Whatever ends the stream (the end of the body, a broken
      // connection, a cancellation), the bytes that arrived before it are kept.
      if filled == buffer.len() || read == 0 || written.elapsed() >= WRITE_EVERY {
        let piece = &buffer[..filled];

        out
          .write_all(piece)
          .map_err(|source| IngestError::io(&partial.path, source))?;

        partial.hashes.update(piece);
        partial.credit(piece.len() as u64);
        self.transferred.fetch_add(piece.len() as u64, Ordering::Relaxed);
        span.pb_set_position(partial.hashes.bytes);

        filled = 0;
        written = Instant::now();
      }

      if read == 0 {
        return Ok(stopped);
      }
    }
  }
}

// A rename is durable once its folder is flushed; until then a power cut can undo it. The file is whole and checked
// either way and the next fetch would only find its partial file again, so a folder that cannot be flushed (or
// opened: not every platform opens folders) is not a failure.
/// Flushes folder `dir` to disk, so a rename into it survives a power cut.
fn sync_dir(dir: &Path) {
  if let Err(error) = File::open(dir).and_then(|folder| folder.sync_all()) {
    debug!(target: TARGET, dir = %dir.display(), %error, "the folder of a downloaded file was not flushed");
  }
}
