//! Downloads a plain list of files into a folder: the fetch engine without an adapter or a store.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use the_adapter::{IngestError, RemoteFile};
use the_store::{Cancel, Key};
use tracing::field::Empty;
use tracing::{info, info_span};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::digest::both_digests;
use super::download::Fetcher;
use super::retry::Retry;
use super::{Fetched, MAX_DOWNLOADS, agent, download_pool, refuse_shared_paths};
use crate::jobs::{Results, run, settle};

/// How [`fetch_files`] sends its requests and how many run at once.
///
/// Its [`Debug`](fmt::Debug) form hides the header's value, so a token cannot reach a log through it.
///
/// # Examples
///
/// ```
/// use the_ingest::FetchOptions;
///
/// let options = FetchOptions {
///   header: Some(("authorization".to_owned(), "Bearer secret".to_owned())),
///   jobs: 2,
/// };
///
/// assert!(!format!("{options:?}").contains("secret"));
/// ```
#[derive(Clone, Default)]
pub struct FetchOptions {
  /// One header sent with every request, name and value (an access token); never logged.
  ///
  /// The HTTP client does not forward an `Authorization` header to another host on a redirect.
  pub header: Option<(String, String)>,
  /// Files downloaded at once, on threads of the fetch's own; 0 counts as 1, and more than [`MAX_DOWNLOADS`] counts
  /// as that many.
  pub jobs: usize,
}

impl fmt::Debug for FetchOptions {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("FetchOptions")
      .field("header", &self.header.as_ref().map(|(name, _)| (name, "<hidden>")))
      .field("jobs", &self.jobs)
      .finish()
  }
}

/// What one file of [`fetch_files`] ended as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Obtained {
  /// Where the file is: the folder given to [`fetch_files`] joined with the file's published path.
  pub path: PathBuf,
  /// Its size in bytes, as it is on disk now.
  pub bytes: u64,
  /// Its SHA-256 in lowercase hexadecimal.
  pub sha256: String,
  /// Its BLAKE3, from the same read as its SHA-256: what a store keys the file by, so publishing it reads nothing.
  pub blake3: Key,
  /// Whether a partial file an earlier run left was completed, its bytes kept.
  pub resumed: bool,
}

/// Downloads each file into `dest`; a partial file is kept and resumed, size and SHA-256 are checked as bytes arrive.
///
/// A file goes to `dest` joined with its `path`. One already there is not downloaded again: it is read once, checked
/// against its size and checksum, and reported. A file with no published checksum (`None`, or empty) is fetched
/// unchecked and its SHA-256 is returned, for a caller that pins what it downloaded. The result is in the order of
/// `files`.
///
/// Transport is the one [`fetch`](super::fetch) uses: a range request resumes, a host that ignores the range sends the
/// file again, and a failure that may pass is retried. Nothing is recorded in a store.
///
/// # Errors
///
/// - [`IngestError::Checksum`] if the bytes do not match the published SHA-256; the partial file is removed.
/// - [`IngestError::Unrecognised`] if a file in place is another size than published (it is left alone), or two files
///   share a path.
/// - [`IngestError::Fetch`] if the download fails for good, or ends at another size than published.
/// - [`IngestError::Io`] on a filesystem error.
/// - [`IngestError::Cancelled`] if `cancel` fires; a partial file stays, to be resumed.
/// - [`IngestError::Files`] if several files failed, naming each; one failure is returned as it is.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::{Server, sha256};
/// use the_ingest::{FetchOptions, RemoteFile, fetch_files};
/// use the_store::{Cancel, Key};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let server = Server::files([("notes.txt", "hello")])?;
///
/// let file = RemoteFile {
///   path: "notes.txt".to_owned(),
///   url: format!("{}/notes.txt", server.address()),
///   bytes: Some(5),
///   sha256: None,
/// };
///
/// let dest = tempfile::tempdir()?;
/// let got = fetch_files(&[file], dest.path(), &FetchOptions::default(), &Cancel::new())?;
///
/// // With no published checksum the hash of what arrived is returned.
/// assert_eq!(got[0].sha256, sha256(b"hello"));
/// assert_eq!(std::fs::read_to_string(&got[0].path)?, "hello");
/// # Ok(())
/// # }
/// ```
pub fn fetch_files(
  files: &[RemoteFile],
  dest: &Path,
  options: &FetchOptions,
  cancel: &Cancel,
) -> Result<Vec<Obtained>, IngestError> {
  fetch_files_with(files, dest, options, cancel, &Retry::DEFAULT)
}

/// [`fetch_files`] with its retry policy given, so tests can run it fast.
///
/// # Errors
///
/// As [`fetch_files`].
pub(super) fn fetch_files_with(
  files: &[RemoteFile],
  dest: &Path,
  options: &FetchOptions,
  cancel: &Cancel,
  retry: &Retry,
) -> Result<Vec<Obtained>, IngestError> {
  let started = Instant::now();

  cancel.check()?;

  // An empty checksum means "not published", whichever way the caller wrote it.
  let files: Vec<RemoteFile> = files
    .iter()
    .map(|file| RemoteFile {
      sha256: file.sha256.clone().filter(|sha256| !sha256.is_empty()),
      ..file.clone()
    })
    .collect();

  refuse_shared_paths(&files, dest)?;

  let total: u64 = files.iter().filter_map(|f| f.bytes).sum();
  info!(files = files.len(), bytes = total, dest = %dest.display(), "fetching files");

  let overall = info_span!("fetch_files", indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let agent = agent(retry.stall);
  let (credited, transferred) = (AtomicU64::new(0), AtomicU64::new(0));

  let fetcher = Fetcher {
    store: None,
    agent: &agent,
    root: dest,
    cancel,
    retry,
    header: options
      .header
      .as_ref()
      .map(|(name, value)| (name.as_str(), value.as_str())),
    overall: &overall,
    credited: &credited,
    transferred: &transferred,
  };

  let streams = options.jobs.clamp(1, MAX_DOWNLOADS);
  // Largest first, so the longest download does not start last; the results are put back in the caller's order.
  let mut order: Vec<usize> = (0..files.len()).collect();
  order.sort_by(|a, b| files[*b].bytes.cmp(&files[*a].bytes).then_with(|| a.cmp(b)));

  let results = if files.len() <= 1 || streams == 1 {
    // Sequential: one stream, or one file, has nothing to run beside; the caller's thread then carries its own
    // tracing context through the download. As on several streams, no file starts once `cancel` fires.
    order
      .iter()
      .enumerate()
      .take_while(|_| !cancel.is_cancelled())
      .map(|(position, index)| (position, settled(&fetcher, &files[*index], dest)))
      .collect()
  } else {
    let pool = download_pool(streams, "the-ingest fetch files", dest)?;

    pool.install(|| run(&order, streams, cancel, |index| settled(&fetcher, &files[*index], dest)))
  };

  let mut slots: Vec<Option<Obtained>> = vec![None; files.len()];

  for (index, got) in order.iter().zip(gather(&files, &order, results, cancel)?) {
    slots[*index] = Some(got);
  }

  let obtained: Vec<Obtained> = slots.into_iter().flatten().collect();

  info!(
    files = obtained.len(),
    seconds = started.elapsed().as_secs_f64(),
    "fetched files"
  );

  Ok(obtained)
}

/// Every file's success in `order`, the cancellation, or the failures; a single failure is returned as it is.
///
/// One failed file keeps its own error (`Checksum`, `Fetch`, ...), so a caller can match on it however many files were
/// asked for and however many ran at once; several are named together in [`IngestError::Files`].
///
/// # Errors
///
/// [`IngestError::Cancelled`] if `cancel` fired or a file was cancelled, else the one failure, or
/// [`IngestError::Files`] for several.
fn gather(
  files: &[RemoteFile],
  order: &[usize],
  results: Results<Obtained>,
  cancel: &Cancel,
) -> Result<Vec<Obtained>, IngestError> {
  let (mut failed, done): (Results<Obtained>, Results<Obtained>) =
    results.into_iter().partition(|(_, result)| result.is_err());

  if failed.len() == 1
    && !cancel.is_cancelled()
    && let Some((_, Err(error))) = failed.pop()
  {
    return Err(error);
  }

  // `done` is still in run order, and a failure only names its file, so the two can be joined in any order.
  let results = done.into_iter().chain(failed).collect();

  settle(order, results, cancel, |index| files[*index].path.clone())
}

/// One file: checked in place if it is there, else downloaded.
///
/// # Errors
///
/// As [`fetch_files`], for this file.
fn settled(fetcher: &Fetcher<'_>, file: &RemoteFile, dest: &Path) -> Result<Obtained, IngestError> {
  let path = dest.join(&file.path);

  if let Ok(meta) = fs::metadata(&path) {
    return in_place(file, path, meta.len(), fetcher.cancel);
  }

  let (done, digests) = fetcher.obtain(file)?;

  // A file that appeared between the look above and the download was kept unread: read it now, as one found there.
  let Some((blake3, sha256)) = digests else {
    return in_place(file, path, done.bytes, fetcher.cancel);
  };

  Ok(Obtained {
    path,
    bytes: done.bytes,
    sha256,
    blake3,
    resumed: done.outcome == Fetched::Resumed,
  })
}

/// A file already at `path`, `bytes` long: read once for both its digests and checked against what is published for
/// it.
///
/// # Errors
///
/// [`IngestError::Unrecognised`] if the size differs, [`IngestError::Checksum`] if the SHA-256 does,
/// [`IngestError::Io`] if it cannot be read, [`IngestError::Cancelled`] if `cancel` fires while it is read. The file
/// is left alone in each case.
pub(super) fn in_place(file: &RemoteFile, path: PathBuf, bytes: u64, cancel: &Cancel) -> Result<Obtained, IngestError> {
  if let Some(published) = file.bytes.filter(|published| *published != bytes) {
    return Err(IngestError::Unrecognised {
      path,
      reason: format!("is {bytes} bytes, but the published file is {published}; move it aside to fetch it again"),
    });
  }

  let (read, blake3, sha256) = both_digests(&path, cancel)?;

  if read != bytes {
    return Err(IngestError::Unrecognised {
      path,
      reason: format!("changed from {bytes} to {read} bytes while it was read"),
    });
  }

  if let Some(expected) = file
    .sha256
    .as_ref()
    .filter(|expected| !expected.eq_ignore_ascii_case(&sha256))
  {
    return Err(IngestError::Checksum {
      path,
      algorithm: "SHA-256",
      expected: expected.clone(),
      actual: sha256,
    });
  }

  Ok(Obtained {
    path,
    bytes,
    sha256,
    blake3,
    resumed: false,
  })
}
