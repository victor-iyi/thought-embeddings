//! Downloads a dataset's published files into its source folder.
//!
//! [`fetch`] runs several downloads at once, largest first. A download resumes from a `<file>.part` left by an
//! interrupted run and is checked against the size and SHA-256 the host publishes. Its BLAKE3 fingerprint is computed
//! from the same bytes as they stream in, so the engine never reads a downloaded file again just to hash it.
//!
//! A transient failure (a dropped connection, a timeout, a `5xx`, `408` or `429` reply, a body cut short) is retried
//! up to [`ATTEMPTS`] times with a doubling pause, each retry resuming where the last stopped. A permanent one (a
//! `404`, a local disk error) fails at once. A cancellation is honoured between chunks and during a pause.
//!
//! # Examples
//!
//! A file already in the source folder at its published size is kept unread: the host is never asked.
//!
//! ```
//! # use std::path::Path;
//! # use the_ingest::{Adapter, Fetched, IngestError, Job, Lowering, Options, Remote, RemoteFile, Source, Unit, fetch};
//! # use the_ir::{Access, DatasetCard, Modality, Paradigm};
//! # use the_store::{FileEntry, Producer, Store, producer};
//! # struct Hosted;
//! # impl Adapter for Hosted {
//! #   fn id(&self) -> &'static str { "hosted" }
//! #   fn card(&self) -> DatasetCard {
//! #     DatasetCard {
//! #       id: "hosted".into(), name: "Hosted".into(), version: "1".into(), modality: Modality::Eeg,
//! #       paradigm: Paradigm::NaturalReading, languages: vec![], citation: String::new(), doi: None,
//! #       license: "CC0".into(), access: Access::Open, url: String::new(), preprocessing: vec![],
//! #       adapter: "hosted".into(), adapter_version: 1,
//! #     }
//! #   }
//! #   fn remote(&self) -> Option<Remote> {
//! #     Some(Remote::Files(vec![RemoteFile {
//! #       path: "S1.csv".into(),
//! #       url: "http://127.0.0.1:9/S1.csv".into(),
//! #       bytes: Some(5),
//! #       sha256: None,
//! #     }]))
//! #   }
//! #   fn expected(&self) -> &'static str { "<subject>.csv" }
//! #   fn discover(&self, _: &Path) -> Result<Vec<Unit>, IngestError> { Ok(vec![]) }
//! #   fn lowering(&self) -> Producer { producer!("doc/hosted", 1) }
//! #   fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, _: &Job<'_>)
//! #     -> Result<Vec<FileEntry>, IngestError> { Ok(vec![]) }
//! # }
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let work = tempfile::tempdir()?;
//! let store = Store::open(work.path().join("store"))?;
//! let root = work.path().join("hosted");
//! std::fs::create_dir_all(&root)?;
//! std::fs::write(root.join("S1.csv"), b"hello")?;
//!
//! // `Hosted` publishes one 5-byte file, S1.csv, at an address nothing listens on.
//! let summary = fetch(&store, &Hosted, &root, &Options::default())?;
//! assert_eq!(summary.files[0].outcome, Fetched::Present);
//! assert_eq!(summary.downloaded, 0);
//! # Ok(())
//! # }
//! ```

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use the_store::{Cancel, Key, Store};
use tracing::field::Empty;
use tracing::{Span, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use crate::jobs::{Options, run, settle};
use the_adapter::IngestError;
use the_adapter::{Adapter, Remote, RemoteFile};

// The host's bandwidth, not the cores, bounds a download; a few streams at once fill a link without tripping a host's
// per-client limits.
/// Downloads run at once at most, whatever `Options::jobs` says.
pub const MAX_DOWNLOADS: usize = 6;

/// Attempts per listing page or file before a transient failure is final; each retry resumes where the last stopped.
pub const ATTEMPTS: u32 = 4;

/// The suffix of a file being downloaded (`S1.mat.part`); it is renamed into place once complete and checked.
pub const PARTIAL: &str = ".part";

/// Bytes read from the network, written and hashed per step, and the write buffer's size.
const CHUNK: usize = 1 << 20;

// Measured on 1 GiB in 1 MiB pieces (release, 10-core Mac under a load average near 20, six rounds): BLAKE3 then
// SHA-256 took 1.31-2.00 s, the two side by side 0.81-1.49 s. A network read is usually far smaller than a MiB, and a
// join costs more than hashing a few KiB, so small pieces stay on one core.
/// The smallest piece whose two hashes run side by side: resuming a large partial file, or a fast link.
const JOIN_HASHES: usize = 256 << 10;

/// The root of the OSF API, under which every project's storage is listed.
const OSF_API: &str = "https://api.osf.io/v2";

// A listing whose `next` link or folder links loop back is caught by the visited set; this bounds a host that hands out
// fresh links for ever. It is a bound, not a measurement: far above the pages any dataset's listing should need.
/// Listing pages one fetch reads at most before it gives up on the listing.
const MAX_PAGES: usize = 10_000;

/// Half the pause before the first retry: the pause after failed attempt `n` is `RETRY_BASE * 2^n` (2 s, 4 s, 8 s
/// with [`ATTEMPTS`] = 4).
const RETRY_BASE: Duration = Duration::from_secs(1);

/// How often a pause between attempts looks at the cancellation flag.
const PAUSE_SLICE: Duration = Duration::from_millis(50);

// A host that accepts a connection and then never answers would otherwise hang the fetch for good; the body itself has
// no overall limit, since a large file legitimately streams for hours.
/// The longest wait for a reply's headers once a request is sent.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The longest wait to connect to a host.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// How one file was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetched {
  /// It was already in the source folder at its published size (or, with no published size, at any size).
  Present,
  /// It was downloaded now, from its first byte (a `.part` file the host would not resume is dropped).
  Downloaded,
  /// A `.part` file left by an earlier run was completed, its bytes kept.
  Resumed,
}

/// One file of a [`FetchSummary`].
#[derive(Debug, Clone)]
pub struct FetchedFile {
  /// Its path relative to the source folder, as the adapter placed it (`task1- SR/Matlab files/resultsZAB_SR.mat`).
  pub path: String,
  /// Its size in bytes, as it is on disk now.
  pub bytes: u64,
  /// How it was obtained.
  pub outcome: Fetched,
}

/// What [`fetch`] did.
#[derive(Debug, Clone)]
pub struct FetchSummary {
  /// The source folder the files were placed under.
  pub root: PathBuf,
  /// Every published file the adapter reads, sorted by path.
  pub files: Vec<FetchedFile>,
  /// Bytes this run added to the source folder: the whole of each downloaded or resumed file, the part already on
  /// disk of a resumed one included.
  pub downloaded: u64,
  /// Wall time of the whole fetch, listing included.
  pub elapsed: Duration,
}

/// Downloads every published file `adapter` reads that `root` lacks.
///
/// The adapter's [`Remote`] says where the files are: fixed URLs, or an OSF project whose storage is listed (only the
/// folders [`Adapter::descend`] accepts, only the files [`Adapter::place`] maps to a local path). Files download at
/// most [`MAX_DOWNLOADS`] (and `options.jobs`) at once, largest first.
///
/// A file already at its published size is kept unread. A `<file>.part` left by an interrupted run is resumed with an
/// HTTP range request; a host that ignores the range sends the file again from its start. Every download is checked
/// against its published size and SHA-256 as it streams, and its BLAKE3 fingerprint is recorded in the store's source
/// cache from the same bytes, so a later [`build`](crate::build) does not read the file to hash it.
///
/// # Arguments
///
/// * `store` - the store whose source cache receives each downloaded file's fingerprint.
/// * `adapter` - the dataset: where its files are published and where each goes under `root`.
/// * `root` - the dataset's source folder; created, with any subfolders, as needed.
/// * `options` - `jobs` caps the downloads at once (with [`MAX_DOWNLOADS`]); `cancel` stops the fetch between chunks.
///
/// # Errors
///
/// - [`IngestError::NoRemote`] if the adapter names no remote source.
/// - [`IngestError::Fetch`] if the listing cannot be read after [`ATTEMPTS`] tries, or is malformed.
/// - [`IngestError::Unrecognised`] if two published files are placed at the same path.
/// - [`IngestError::Files`] if any file failed, naming each with its error: a download that still fails after
///   [`ATTEMPTS`] tries or fails permanently, a size other than the published one ([`IngestError::Unrecognised`] for a
///   file already there, which is left alone), a checksum mismatch ([`IngestError::Checksum`]; the partial file is
///   removed), a filesystem error, or a store error recording the fingerprint. The other files are kept.
/// - [`IngestError::Cancelled`] if `options.cancel` fires; finished files are kept and partial ones resume next time.
///
/// A file published with neither a size nor a SHA-256, served with neither a `content-length` nor chunked encoding,
/// ends only when the host closes the connection: a connection dropped early then cannot be told from the end of the
/// file, and the short file is kept. OSF publishes both size and checksum, so only [`Remote::Files`] entries that
/// give neither run this risk.
pub fn fetch(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<FetchSummary, IngestError> {
  fetch_with(store, adapter, root, options, &Retry::DEFAULT, OSF_API)
}

/// [`fetch`] with its retry policy and OSF API root given, so tests can run it fast against a local server.
///
/// # Arguments
///
/// * `retry` - how often and after what pause a transient failure is retried.
/// * `osf_api` - the OSF API root (no trailing slash) an [`Remote::Osf`] project is listed under.
///
/// The other arguments are [`fetch`]'s.
///
/// # Errors
///
/// As [`fetch`].
fn fetch_with(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  retry: &Retry,
  osf_api: &str,
) -> Result<FetchSummary, IngestError> {
  let started = Instant::now();

  let Some(remote) = adapter.remote() else {
    return Err(IngestError::NoRemote(adapter.id().to_owned()));
  };

  options.cancel.check()?;

  let agent = agent();

  let mut files = match remote {
    Remote::Osf { project } => list_osf(
      &agent,
      adapter,
      &osf_listing(osf_api, project),
      retry,
      &options.cancel,
      MAX_PAGES,
    )?,
    Remote::Files(files) => files,
  };

  refuse_shared_paths(&mut files, root)?;
  // Largest first, so the longest download does not start last.
  files.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.path.cmp(&b.path)));

  let total: u64 = files.iter().filter_map(|f| f.bytes).sum();
  info!(dataset = adapter.id(), files = files.len(), bytes = total, root = %root.display(), "fetching");

  let overall = info_span!("fetch", dataset = adapter.id(), indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let entered = overall.enter();
  let credited = AtomicU64::new(0);

  let downloads = Fetcher {
    store,
    agent: &agent,
    root,
    cancel: &options.cancel,
    retry,
    overall: &overall,
    credited: &credited,
  };

  let jobs = options.jobs.min(MAX_DOWNLOADS);
  let results = run(&files, jobs, &options.cancel, |file| downloads.fetch_file(file));
  drop(entered);

  let mut fetched = settle(&files, results, &options.cancel, |file| file.path.clone())?;
  fetched.sort_by(|a, b| a.path.cmp(&b.path));

  let downloaded = fetched
    .iter()
    .filter(|f| f.outcome != Fetched::Present)
    .map(|f| f.bytes)
    .sum();

  let summary = FetchSummary {
    root: root.to_path_buf(),
    files: fetched,
    downloaded,
    elapsed: started.elapsed(),
  };

  info!(
    files = summary.files.len(),
    downloaded = summary.downloaded,
    seconds = summary.elapsed.as_secs_f64(),
    "fetched"
  );

  Ok(summary)
}

/// The HTTP client every request of one fetch shares (it pools connections per host).
fn agent() -> ureq::Agent {
  ureq::Agent::config_builder()
    .timeout_connect(Some(CONNECT_TIMEOUT))
    .timeout_recv_response(Some(RESPONSE_TIMEOUT))
    .user_agent(concat!("thought-embeddings/", env!("CARGO_PKG_VERSION")))
    .build()
    .into()
}

/// An [`IngestError::Fetch`] naming `url` and `reason`.
fn fetch_error(url: &str, reason: &dyn std::fmt::Display) -> IngestError {
  IngestError::Fetch {
    url: url.to_owned(),
    reason: reason.to_string(),
  }
}

// Two downloads placed at one path would write one `.part` file at once and interleave their bytes.
/// Refuses a listing that places two files at the same local path; sorts `files` by path on the way.
///
/// # Arguments
///
/// * `files` - the published files; reordered by path.
/// * `root` - the source folder, only to name the shared path in the error.
///
/// # Errors
///
/// [`IngestError::Unrecognised`] naming the first path two files share.
fn refuse_shared_paths(files: &mut [RemoteFile], root: &Path) -> Result<(), IngestError> {
  files.sort_unstable_by(|a, b| a.path.cmp(&b.path));

  match files.windows(2).find(|pair| pair[0].path == pair[1].path) {
    Some(pair) => Err(IngestError::Unrecognised {
      path: root.join(&pair[0].path),
      reason: format!(
        "two published files are placed here: {} and {}",
        pair[0].url, pair[1].url
      ),
    }),
    None => Ok(()),
  }
}

/// The listing URL of OSF project `project`'s storage under the API root `api`.
fn osf_listing(api: &str, project: &str) -> String {
  format!("{api}/nodes/{project}/files/osfstorage/")
}

/// Every file of an OSF storage listing the adapter places, listing only the folders it descends into.
///
/// Each page is a JSON:API document: `data` holds the entries (`attributes.kind` is `file` or `folder`), a folder's
/// listing is at `relationships.files.links.related.href`, and the next page of the same listing at `links.next`.
///
/// # Arguments
///
/// * `agent` - the HTTP client.
/// * `adapter` - decides which folders to list ([`Adapter::descend`]) and where each file goes ([`Adapter::place`]).
/// * `start` - the URL of the storage's root listing.
/// * `retry` - the retry policy of each page.
/// * `cancel` - checked before each page.
/// * `max_pages` - pages read at most ([`MAX_PAGES`] in a fetch).
///
/// # Errors
///
/// - [`IngestError::Fetch`] if a page cannot be read, is not JSON, has no `data` array, names a wanted file with no
///   download link or a wanted folder with no listing link, or the listing runs past `max_pages` pages. A link to a
///   page already read is skipped, so a listing that loops back ends.
/// - [`IngestError::Cancelled`] if `cancel` fires.
fn list_osf(
  agent: &ureq::Agent,
  adapter: &dyn Adapter,
  start: &str,
  retry: &Retry,
  cancel: &Cancel,
  max_pages: usize,
) -> Result<Vec<RemoteFile>, IngestError> {
  let mut files = Vec::new();
  let mut pages = vec![start.to_owned()];
  let mut listed = HashSet::new();

  while let Some(url) = pages.pop() {
    cancel.check()?;

    if listed.contains(&url) {
      continue;
    }

    if listed.len() == max_pages {
      return Err(fetch_error(&url, &format!("the listing runs past {max_pages} pages")));
    }

    listed.insert(url.clone());

    let text = retry.run(cancel, &url, |_| listing_page(agent, &url))?;
    let page: serde_json::Value = serde_json::from_str(&text).map_err(|error| fetch_error(&url, &error))?;

    let Some(entries) = page.get("data").and_then(serde_json::Value::as_array) else {
      return Err(fetch_error(&url, &"the listing has no `data` array"));
    };

    if let Some(next) = page.pointer("/links/next").and_then(serde_json::Value::as_str) {
      pages.push(next.to_owned());
    }

    for entry in entries {
      let attributes = &entry["attributes"];
      let path = attributes["materialized_path"].as_str().unwrap_or_default();

      match attributes["kind"].as_str() {
        Some("folder") if adapter.descend(path) => {
          let Some(link) = entry
            .pointer("/relationships/files/links/related/href")
            .and_then(serde_json::Value::as_str)
          else {
            return Err(fetch_error(&url, &format!("folder {path} has no listing link")));
          };

          pages.push(link.to_owned());
        }
        Some("file") => {
          let Some(local) = adapter.place(path) else { continue };

          let Some(download) = entry.pointer("/links/download").and_then(serde_json::Value::as_str) else {
            return Err(fetch_error(&url, &format!("{path} has no download link")));
          };

          files.push(RemoteFile {
            path: local,
            url: download.to_owned(),
            bytes: attributes["size"].as_u64(),
            sha256: attributes
              .pointer("/extra/hashes/sha256")
              .and_then(serde_json::Value::as_str)
              .map(str::to_owned),
          });
        }
        _ => {}
      }
    }
  }

  Ok(files)
}

/// One attempt at one page of a listing, as text.
///
/// # Errors
///
/// A [`Failure`] holding an [`IngestError::Fetch`]; transient as [`Failure::request`] decides, or when the body breaks
/// off.
fn listing_page(agent: &ureq::Agent, url: &str) -> Result<String, Failure> {
  let response = agent.get(url).call().map_err(|error| Failure::request(url, &error))?;

  response
    .into_body()
    .read_to_string()
    .map_err(|error| Failure::request(url, &error))
}

/// How often, and after what pause, a transient failure is retried.
#[derive(Debug, Clone, Copy)]
struct Retry {
  /// Attempts in all, the first included (at least 1).
  attempts: u32,
  /// The pause after the first failed attempt; each later pause doubles it.
  base: Duration,
}

impl Retry {
  /// What [`fetch`] uses: [`ATTEMPTS`] attempts, pausing [`RETRY_BASE`] doubled per attempt.
  const DEFAULT: Self = Self {
    attempts: ATTEMPTS,
    base: RETRY_BASE,
  };

  /// The pause after failed attempt `attempt` (1-based): `base * 2^attempt`, saturating.
  fn pause(&self, attempt: u32) -> Duration {
    self.base.saturating_mul(1_u32.checked_shl(attempt).unwrap_or(u32::MAX))
  }

  /// Calls `attempt` (with its 1-based number) until it succeeds, fails permanently, or has failed transiently
  /// [`Retry::attempts`] times, pausing between attempts.
  ///
  /// # Arguments
  ///
  /// * `cancel` - a cancellation stops the pause between attempts.
  /// * `what` - what is attempted (a URL, a file), for the log.
  /// * `attempt` - one attempt.
  ///
  /// # Errors
  ///
  /// The last attempt's error; a cancellation (from an attempt or during a pause) at once.
  fn run<T>(
    &self,
    cancel: &Cancel,
    what: &str,
    mut attempt: impl FnMut(u32) -> Result<T, Failure>,
  ) -> Result<T, IngestError> {
    let mut number = 0;

    loop {
      number += 1;

      match attempt(number) {
        Ok(value) => return Ok(value),
        // A cancellation is never transient: it reaches here only through `From<IngestError>`, which is permanent.
        Err(failure) if failure.transient && number < self.attempts => {
          warn!(what, attempt = number, error = %failure.error, "transient failure; retrying");
          pause(cancel, self.pause(number))?;
        }
        Err(failure) => return Err(failure.error),
      }
    }
  }
}

/// Sleeps `duration`, waking every [`PAUSE_SLICE`] to see whether `cancel` fired.
///
/// # Errors
///
/// [`IngestError::Cancelled`] as soon as `cancel` fires.
fn pause(cancel: &Cancel, duration: Duration) -> Result<(), IngestError> {
  let until = Instant::now() + duration;

  loop {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    let left = until.saturating_duration_since(Instant::now());

    if left.is_zero() {
      return Ok(());
    }

    std::thread::sleep(left.min(PAUSE_SLICE));
  }
}

/// One failed attempt: its error, and whether another attempt could succeed.
#[derive(Debug)]
struct Failure {
  /// What went wrong.
  error: IngestError,
  /// Whether the failure may pass (a dropped connection) rather than repeat (a missing file, a full disk).
  transient: bool,
}

impl Failure {
  /// A failure that another attempt may not see.
  fn transient(error: IngestError) -> Self {
    Self { error, transient: true }
  }

  /// A failure every attempt would repeat.
  fn permanent(error: IngestError) -> Self {
    Self {
      error,
      transient: false,
    }
  }

  // 408 (timeout), 429 (too many requests) and 5xx say "not now"; every other status says "never". A connection that
  // fails or breaks off, a timeout and a failed name lookup may pass.
  /// The failure of a request to `url`: transient unless the host refused it for good or the request is malformed.
  fn request(url: &str, error: &ureq::Error) -> Self {
    let transient = matches!(
      error,
      ureq::Error::StatusCode(408 | 429 | 500..=599)
        | ureq::Error::Io(_)
        | ureq::Error::Timeout(_)
        | ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
    );

    Self {
      error: fetch_error(url, error),
      transient,
    }
  }
}

impl From<IngestError> for Failure {
  /// A local failure (the filesystem, a cancellation) is permanent: a retry would only repeat it.
  fn from(error: IngestError) -> Self {
    Self::permanent(error)
  }
}

/// The BLAKE3 and SHA-256 of one download, fed from the same bytes, and how many bytes they cover.
struct Hashes {
  /// The fingerprint the store keys the file by.
  blake3: blake3::Hasher,
  /// The checksum the host publishes.
  sha256: Sha256,
  /// Bytes hashed so far: the length of the partial file they describe.
  bytes: u64,
}

impl Hashes {
  /// Hashes of no bytes.
  fn new() -> Self {
    Self {
      blake3: blake3::Hasher::new(),
      sha256: Sha256::new(),
      bytes: 0,
    }
  }

  /// Feeds `data` to both hashes, side by side on two cores when the piece is large enough to pay for it.
  fn update(&mut self, data: &[u8]) {
    if data.len() >= JOIN_HASHES {
      let (blake3, sha256) = (&mut self.blake3, &mut self.sha256);
      rayon::join(|| blake3.update(data), || sha256.update(data));
    } else {
      self.blake3.update(data);
      self.sha256.update(data);
    }

    self.bytes += data.len() as u64;
  }
}

/// `bytes` as lowercase hexadecimal, two digits per byte.
fn hex(bytes: &[u8]) -> String {
  use std::fmt::Write as _;

  bytes
    .iter()
    .fold(String::with_capacity(bytes.len() * 2), |mut text, b| {
      let _ = write!(text, "{b:02x}");
      text
    })
}

/// `<target>.part`: where `target` is written until it is complete and checked.
fn partial_path(target: &Path) -> PathBuf {
  let mut name = target.as_os_str().to_owned();
  name.push(PARTIAL);

  PathBuf::from(name)
}

/// The start offset of a `Content-Range: bytes <start>-<end>/<total>` header, if it parses.
fn range_start(header: &str) -> Option<u64> {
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
struct Fetcher<'a> {
  /// Receives each download's fingerprint.
  store: &'a Store,
  /// The HTTP client.
  agent: &'a ureq::Agent,
  /// The source folder.
  root: &'a Path,
  /// Checked between chunks and during pauses.
  cancel: &'a Cancel,
  /// The retry policy of each download.
  retry: &'a Retry,
  /// The whole fetch's progress bar.
  overall: &'a Span,
  /// Bytes every file has credited to `overall`, net of what restarts took back: the bar's true position.
  credited: &'a AtomicU64,
}

/// The state of one file's `.part` download across its attempts.
struct Partial<'a> {
  /// Where the bytes go: `<file>.part`.
  path: PathBuf,
  /// The hashes of the bytes in `path`, and how many there are.
  hashes: Hashes,
  /// Whether bytes on disk were dropped and the file came again from its start.
  restarted: bool,
  /// Bytes this file has credited to the whole fetch's bar, taken back if they are dropped.
  credited: u64,
  /// The fetch the file belongs to, for its progress bar.
  fetcher: &'a Fetcher<'a>,
}

impl Partial<'_> {
  /// Advances the whole fetch's bar by `bytes` of this file.
  fn credit(&mut self, bytes: u64) {
    self.credited += bytes;
    self.fetcher.credited.fetch_add(bytes, Ordering::Relaxed);
    self.fetcher.overall.pb_inc(bytes);
  }

  // Without this, a resumed file whose host then refuses the range would count its partial bytes twice: once found on
  // disk, once streamed again.
  /// Drops the bytes on disk, takes their credit back off the whole fetch's bar, and resets the hashes, so the next
  /// attempt downloads from the first byte.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the file exists and cannot be removed.
  fn restart(&mut self) -> Result<(), IngestError> {
    self.hashes = Hashes::new();
    self.restarted = true;

    let before = self.fetcher.credited.fetch_sub(self.credited, Ordering::Relaxed);

    self
      .fetcher
      .overall
      .pb_set_position(before.saturating_sub(self.credited));

    self.credited = 0;

    match fs::remove_file(&self.path) {
      Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(IngestError::io(&self.path, error)),
      _ => Ok(()),
    }
  }
}

impl Fetcher<'_> {
  /// Obtains one file: kept if present, else downloaded (or resumed) into `<file>.part`, checked, and renamed into
  /// place.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] if the file is there at another size than published; [`IngestError::Checksum`] if
  /// the bytes do not match the published SHA-256; [`IngestError::Fetch`] if the download fails (after retries, for a
  /// transient failure) or does not end at the published size; [`IngestError::Io`] on a filesystem error;
  /// [`IngestError::Cancelled`]; [`IngestError::Store`] if the fingerprint cannot be recorded.
  fn fetch_file(&self, file: &RemoteFile) -> Result<FetchedFile, IngestError> {
    let target = self.root.join(&file.path);

    if let Ok(meta) = fs::metadata(&target) {
      return match file.bytes {
        Some(bytes) if bytes != meta.len() => Err(IngestError::Unrecognised {
          path: target,
          reason: format!(
            "is {} bytes, but the published file is {bytes}; move it aside to fetch it again",
            meta.len()
          ),
        }),
        _ => {
          self.credited.fetch_add(meta.len(), Ordering::Relaxed);
          self.overall.pb_inc(meta.len());

          Ok(FetchedFile {
            path: file.path.clone(),
            bytes: meta.len(),
            outcome: Fetched::Present,
          })
        }
      };
    }

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(|source| IngestError::io(parent, source))?;
    }

    let span = info_span!(parent: self.overall, "download", file = %file.path, indicatif.pb_show = Empty);

    if let Some(bytes) = file.bytes {
      span.pb_set_length(bytes);
    }

    let _entered = span.enter();

    // Bytes already on disk from an interrupted run are hashed once, then the download resumes after them.
    let path = partial_path(&target);

    let mut partial = Partial {
      hashes: hash_partial(&path, file.bytes)?,
      path,
      restarted: false,
      credited: 0,
      fetcher: self,
    };

    let kept = partial.hashes.bytes > 0;
    partial.credit(partial.hashes.bytes);

    self.retry.run(self.cancel, &file.path, |attempt| {
      // Defensive, unreachable today: every path that writes bytes it then fails to keep fails permanently, so no
      // retry follows it. Kept so a later change cannot resume from hashes that no longer describe the file.
      if attempt > 1 && fs::metadata(&partial.path).map_or(0, |meta| meta.len()) != partial.hashes.bytes {
        partial.hashes = hash_partial(&partial.path, file.bytes)?;
      }

      self.download(file, &mut partial, &span)
    })?;

    let Partial {
      path: partial,
      hashes,
      restarted,
      ..
    } = partial;

    let blake3 = Key::from(hashes.blake3.finalize());
    let sha256 = hex(&hashes.sha256.finalize());

    if let Some(expected) = &file.sha256
      && !expected.eq_ignore_ascii_case(&sha256)
    {
      let _ = fs::remove_file(&partial);

      return Err(IngestError::Checksum {
        path: target,
        algorithm: "SHA-256",
        expected: expected.clone(),
        actual: sha256,
      });
    }

    // The checksums vouch for the bytes received; the fingerprint is recorded only if the file holds exactly those.
    // Defensive, unreachable unless something else writes to the `.part` file meanwhile.
    let meta = fs::metadata(&partial).map_err(|source| IngestError::io(&partial, source))?;

    if meta.len() != hashes.bytes {
      let _ = fs::remove_file(&partial);

      return Err(fetch_error(
        &file.url,
        &format!("{} bytes on disk after receiving {}", meta.len(), hashes.bytes),
      ));
    }

    fs::rename(&partial, &target).map_err(|source| IngestError::io(&target, source))?;

    let meta = fs::metadata(&target).map_err(|source| IngestError::io(&target, source))?;
    self.store.remember_fingerprint(&target, &meta, blake3)?;
    info!(file = %file.path, bytes = hashes.bytes, "downloaded");

    Ok(FetchedFile {
      path: file.path.clone(),
      bytes: hashes.bytes,
      outcome: if kept && !restarted {
        Fetched::Resumed
      } else {
        Fetched::Downloaded
      },
    })
  }

  /// One attempt at the rest of `file`: streams it from byte `partial.hashes.bytes` on into the `.part` file, hashing
  /// as it writes, then syncs the file.
  ///
  /// A host that ignores the range, answers it from another offset, or cannot satisfy it (`416`, as for a partial file
  /// that is already whole when no size is published) is not trusted to resume: the partial file is dropped
  /// ([`Partial::restart`]) and the file comes again from its start.
  ///
  /// # Arguments
  ///
  /// * `file` - the published file.
  /// * `partial` - its `.part` download: appended to, its hashes updated with every byte written.
  /// * `span` - the file's progress bar.
  ///
  /// # Errors
  ///
  /// A transient [`Failure`] if the request fails transiently, the body breaks off, or it ends short of the published
  /// size (what arrived is kept, so the next attempt resumes after it). A permanent one if the host refuses the file
  /// for good, sends more than the published size (the partial file is removed), a local write fails, or `cancel`
  /// fires (checked before every chunk; what arrived is kept for the next fetch to resume).
  fn download(&self, file: &RemoteFile, partial: &mut Partial<'_>, span: &Span) -> Result<(), Failure> {
    let have = partial.hashes.bytes;

    if file.bytes.is_some_and(|bytes| have >= bytes) {
      return Ok(());
    }

    let mut request = self.agent.get(&file.url);

    if have > 0 {
      request = request.header("Range", format!("bytes={have}-"));
    }

    let response = match request.call() {
      Ok(response) => response,
      Err(ureq::Error::StatusCode(416)) if have > 0 => {
        warn!(file = %file.path, "the host cannot satisfy the resumed range; downloading from the start");
        partial.restart()?;

        return Err(Failure::transient(fetch_error(&file.url, &"range not satisfiable")));
      }
      Err(error) => return Err(Failure::request(&file.url, &error)),
    };

    let status = response.status().as_u16();
    let mut append = status == 206;

    if append {
      let start = response
        .headers()
        .get("content-range")
        .and_then(|value| value.to_str().ok())
        .and_then(range_start);

      if start.is_some_and(|start| start != have) {
        warn!(file = %file.path, ?start, asked = have, "the host answered another range; downloading from the start");
        partial.restart()?;

        return Err(Failure::transient(fetch_error(
          &file.url,
          &"the host answered another range",
        )));
      }
    } else if have > 0 {
      warn!(file = %file.path, status, "the host does not resume; downloading from the start");
      partial.restart()?;
      append = false;
    }

    let out = OpenOptions::new()
      .create(true)
      .write(true)
      .append(append)
      .truncate(!append)
      .open(&partial.path)
      .map_err(|source| IngestError::io(&partial.path, source))?;

    let mut out = BufWriter::with_capacity(CHUNK, out);
    let mut body = response.into_body().into_reader();
    let mut buffer = vec![0_u8; CHUNK];

    loop {
      if self.cancel.is_cancelled() {
        // What arrived is kept, so the next fetch resumes after it.
        flush(out, &partial.path)?;
        return Err(Failure::permanent(IngestError::Cancelled));
      }

      let read = match body.read(&mut buffer) {
        Ok(read) => read,
        Err(error) => {
          // What arrived before the break is kept, so the next attempt resumes after it.
          flush(out, &partial.path)?;
          return Err(Failure::transient(fetch_error(&file.url, &error)));
        }
      };

      if read == 0 {
        break;
      }

      out
        .write_all(&buffer[..read])
        .map_err(|source| IngestError::io(&partial.path, source))?;

      partial.hashes.update(&buffer[..read]);
      partial.credit(read as u64);
      span.pb_set_position(partial.hashes.bytes);
    }

    flush(out, &partial.path)?;

    let received = partial.hashes.bytes;

    match file.bytes {
      Some(bytes) if received < bytes => Err(Failure::transient(fetch_error(
        &file.url,
        &format!("the body ended after {received} of {bytes} bytes"),
      ))),
      Some(bytes) if received > bytes => {
        let _ = fs::remove_file(&partial.path);

        Err(Failure::permanent(fetch_error(
          &file.url,
          &format!("received {received} bytes, more than the published {bytes}"),
        )))
      }
      _ => Ok(()),
    }
  }
}

/// Flushes the buffered writer of `partial` and syncs the file to disk.
///
/// # Errors
///
/// [`IngestError::Io`] if the flush or the sync fails.
fn flush(out: BufWriter<File>, partial: &Path) -> Result<(), IngestError> {
  let out = out
    .into_inner()
    .map_err(|error| IngestError::io(partial, error.into_error()))?;

  out.sync_all().map_err(|source| IngestError::io(partial, source))
}

/// The hashes of a partial download as it is on disk.
///
/// One longer than the published size cannot be a prefix of the file: it is removed and the download starts over.
///
/// # Arguments
///
/// * `partial` - the `.part` file; absent means nothing was downloaded yet.
/// * `published` - the published size, if any.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be read or removed.
fn hash_partial(partial: &Path, published: Option<u64>) -> Result<Hashes, IngestError> {
  let mut hashes = Hashes::new();

  let Ok(meta) = fs::metadata(partial) else {
    return Ok(hashes);
  };

  if published.is_some_and(|bytes| meta.len() > bytes) {
    fs::remove_file(partial).map_err(|source| IngestError::io(partial, source))?;
    return Ok(hashes);
  }

  let mut reader = File::open(partial).map_err(|source| IngestError::io(partial, source))?;
  let mut buffer = vec![0_u8; CHUNK];

  loop {
    let read = reader
      .read(&mut buffer)
      .map_err(|source| IngestError::io(partial, source))?;

    if read == 0 {
      break;
    }

    hashes.update(&buffer[..read]);
  }

  Ok(hashes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected result")]
mod tests {
  use std::fmt::Write as _;
  use std::io::{BufRead, BufReader};
  use std::net::TcpListener;
  use std::sync::atomic::AtomicUsize;
  use std::sync::{Arc, Mutex};

  use the_adapter::{Job, Lowering, Source, Unit};
  use the_ir::{Access, DatasetCard, Modality, Paradigm};
  use the_store::{FileEntry, Producer, producer};

  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// Retries fast: three attempts, a millisecond's pause.
  const FAST: Retry = Retry {
    attempts: 3,
    base: Duration::from_millis(1),
  };

  /// The bytes every test file holds: 20 of them.
  const BODY: &[u8] = b"0123456789abcdefghij";

  /// One request the test server answered.
  #[derive(Debug, Clone, PartialEq, Eq)]
  struct Seen {
    /// The request's path.
    path: String,
    /// The `Range: bytes=<start>-` start, if one was asked for.
    range: Option<u64>,
  }

  /// What the test server does before sending the next piece of a body.
  type Wait = Box<dyn FnOnce()>;

  /// What the test server answers.
  struct Reply {
    /// The status code.
    status: u16,
    /// Extra headers.
    headers: Vec<(&'static str, String)>,
    /// The body sent.
    body: Vec<u8>,
    /// Whether to declare `content-length` (of `body` and `rest` together); without it the body ends when the
    /// connection closes.
    declare: bool,
    /// Further pieces of the body, each sent once its wait returns: a body that trickles in.
    rest: Vec<(Wait, Vec<u8>)>,
  }

  impl Reply {
    /// `200` with `body`.
    fn ok(body: impl Into<Vec<u8>>) -> Self {
      Self {
        status: 200,
        headers: Vec::new(),
        body: body.into(),
        declare: true,
        rest: Vec::new(),
      }
    }

    /// An empty reply with status `status`.
    fn status(status: u16) -> Self {
      Self {
        status,
        ..Self::ok(Vec::new())
      }
    }

    /// `206` with `BODY` from byte `start` on, its `content-range` claiming `claimed` as the start.
    fn part(start: usize, claimed: usize) -> Self {
      Self {
        status: 206,
        headers: vec![(
          "content-range",
          format!("bytes {claimed}-{}/{}", BODY.len() - 1, BODY.len()),
        )],
        ..Self::ok(&BODY[start..])
      }
    }

    /// `200` with `body` and no length, cut off by closing the connection.
    fn cut(body: &[u8]) -> Self {
      Self {
        declare: false,
        ..Self::ok(body)
      }
    }
  }

  /// Answers HTTP/1.1 on localhost with `handler(request, nth request)`; returns its address and the requests seen.
  fn serve(handler: impl Fn(&Seen, usize) -> Reply + Send + Sync + 'static) -> (String, Arc<Mutex<Vec<Seen>>>) {
    serve_at(|_| handler)
  }

  /// As [`serve`], with the handler made from the server's own address (for replies that link back to it).
  fn serve_at<H: Fn(&Seen, usize) -> Reply + Send + Sync + 'static>(
    make: impl FnOnce(String) -> H,
  ) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a local port");
    let address = format!("http://{}", listener.local_addr().expect("its address"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let handler = Arc::new(make(address.clone()));

    std::thread::spawn(move || {
      for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };

        let (log, handler) = (Arc::clone(&log), Arc::clone(&handler));

        std::thread::spawn(move || {
          let mut reader = BufReader::new(stream.try_clone().expect("a second handle"));
          let mut line = String::new();

          if reader.read_line(&mut line).is_err() {
            return;
          }

          let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
          let mut range = None;

          loop {
            let mut header = String::new();

            if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
              break;
            }

            if let Some(start) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
              range = start.trim().trim_end_matches('-').parse().ok();
            }
          }

          let request = Seen { path, range };

          let nth = {
            let mut log = log.lock().expect("the log");
            log.push(request.clone());

            log.len() - 1
          };

          let reply = handler(&request, nth);
          let mut head = format!("HTTP/1.1 {} X\r\nconnection: close\r\n", reply.status);

          if reply.declare {
            let length = reply.body.len() + reply.rest.iter().map(|(_, piece)| piece.len()).sum::<usize>();
            let _ = write!(head, "content-length: {length}\r\n");
          }

          for (name, value) in &reply.headers {
            let _ = write!(head, "{name}: {value}\r\n");
          }

          head.push_str("\r\n");

          let _ = stream.write_all(head.as_bytes());
          let _ = stream.write_all(&reply.body);

          for (wait, piece) in reply.rest {
            let _ = stream.flush();
            wait();

            let _ = stream.write_all(&piece);
          }
        });
      }
    });

    (address, seen)
  }

  /// The requests a server saw, in order.
  fn seen(log: &Arc<Mutex<Vec<Seen>>>) -> Vec<Seen> {
    log.lock().map(|log| log.clone()).unwrap_or_default()
  }

  /// A dataset that reads `.csv` files from wherever they are published, and lists no folder named `skip`.
  struct Toy {
    /// What it publishes.
    remote: Option<Remote>,
  }

  impl Adapter for Toy {
    fn id(&self) -> &'static str {
      "toy"
    }

    fn card(&self) -> DatasetCard {
      DatasetCard {
        id: "toy".to_owned(),
        name: "Toy".to_owned(),
        version: "1".to_owned(),
        modality: Modality::Eeg,
        paradigm: Paradigm::NaturalReading,
        languages: vec![],
        citation: String::new(),
        doi: None,
        license: "CC0".to_owned(),
        access: Access::Open,
        url: String::new(),
        preprocessing: vec![],
        adapter: "toy".to_owned(),
        adapter_version: 1,
      }
    }

    fn remote(&self) -> Option<Remote> {
      self.remote.clone()
    }

    fn place(&self, remote_path: &str) -> Option<String> {
      remote_path
        .strip_suffix(".csv")
        .map(|_| remote_path.trim_start_matches('/').to_owned())
    }

    fn descend(&self, remote_folder: &str) -> bool {
      !remote_folder.contains("skip")
    }

    fn expected(&self) -> &'static str {
      "*.csv"
    }

    fn discover(&self, _: &Path) -> Result<Vec<Unit>, IngestError> {
      Ok(Vec::new())
    }

    fn lowering(&self) -> Producer {
      producer!("test/toy", 1)
    }

    fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, _: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
      Ok(Vec::new())
    }
  }

  /// `BODY` published at `<address>/file.csv`, with its size and checksum if `described`.
  fn published(address: &str, described: bool) -> RemoteFile {
    RemoteFile {
      path: "file.csv".to_owned(),
      url: format!("{address}/file.csv"),
      bytes: described.then_some(BODY.len() as u64),
      sha256: described.then(|| hex(&Sha256::digest(BODY))),
    }
  }

  /// A store and a source folder in a fresh temporary directory.
  struct Bench {
    /// Holds both.
    work: tempfile::TempDir,
    /// The store.
    store: Store,
    /// Checked by every fetch of this bench.
    cancel: Cancel,
    /// What the fetches of this bench credited to the whole fetch's progress bar.
    credited: AtomicU64,
  }

  impl Bench {
    /// A fresh bench.
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
      let work = tempfile::tempdir()?;
      let store = Store::open(work.path().join("store"))?;
      fs::create_dir_all(work.path().join("src"))?;

      Ok(Self {
        work,
        store,
        cancel: Cancel::new(),
        credited: AtomicU64::new(0),
      })
    }

    /// The source folder.
    fn root(&self) -> PathBuf {
      self.work.path().join("src")
    }

    /// Fetches one file with `retry`.
    fn fetch_file(&self, file: &RemoteFile, retry: &Retry) -> Result<FetchedFile, IngestError> {
      self.fetch_file_until(file, retry, &self.cancel)
    }

    /// Fetches one file with `retry`, stopped by `cancel` rather than the bench's own flag.
    fn fetch_file_until(&self, file: &RemoteFile, retry: &Retry, cancel: &Cancel) -> Result<FetchedFile, IngestError> {
      let (agent, root, overall) = (agent(), self.root(), Span::none());

      let fetcher = Fetcher {
        store: &self.store,
        agent: &agent,
        root: &root,
        cancel,
        retry,
        overall: &overall,
        credited: &self.credited,
      };

      fetcher.fetch_file(file)
    }

    /// The fetched file's bytes.
    fn read(&self) -> std::io::Result<Vec<u8>> {
      fs::read(self.root().join("file.csv"))
    }

    /// Whether a partial file is left.
    fn partial_left(&self) -> bool {
      partial_path(&self.root().join("file.csv")).exists()
    }

    /// The bytes the fetches of this bench credited to the progress bar.
    fn credited(&self) -> u64 {
      self.credited.load(Ordering::Relaxed)
    }
  }

  #[test]
  fn an_osf_listing_follows_every_page_and_lists_only_the_folders_the_adapter_descends_into() -> TestResult {
    let (address, log) = serve_at(|base| {
      move |request: &Seen, _| {
        let file = |path: &str, extra: serde_json::Value| {
          let mut entry = serde_json::json!({
            "attributes": { "kind": "file", "materialized_path": path },
            "links": { "download": format!("{base}/download{path}") },
          });

          if let (Some(entry), Some(extra)) = (entry["attributes"].as_object_mut(), extra.as_object()) {
            entry.extend(extra.clone());
          }

          entry
        };

        let folder = |path: &str, href: &str| {
          serde_json::json!({
            "attributes": { "kind": "folder", "materialized_path": path },
            "relationships": { "files": { "links": { "related": { "href": format!("{base}{href}") } } } },
          })
        };

        let page = match request.path.as_str() {
          "/nodes/p/files/osfstorage/" => serde_json::json!({
            "data": [
              folder("/keep/", "/keep"),
              folder("/skip/", "/skip"),
              file("/a.csv", serde_json::json!({ "size": 3, "extra": { "hashes": { "sha256": "abc" } } })),
              file("/notes.txt", serde_json::json!({ "size": 9 })),
            ],
            "links": { "next": format!("{base}/page2") },
          }),
          "/page2" => serde_json::json!({ "data": [file("/b.csv", serde_json::json!({}))], "links": { "next": null } }),
          "/keep" => serde_json::json!({ "data": [file("/keep/c.csv", serde_json::json!({ "size": 5 }))] }),
          _ => return Reply::status(404),
        };

        Reply::ok(page.to_string())
      }
    });

    let start = osf_listing(&address, "p");

    let mut files = list_osf(
      &agent(),
      &Toy { remote: None },
      &start,
      &FAST,
      &Cancel::new(),
      MAX_PAGES,
    )?;

    files.sort_by(|a, b| a.path.cmp(&b.path));

    let listed: Vec<_> = files
      .iter()
      .map(|f| (f.path.as_str(), f.bytes, f.sha256.as_deref()))
      .collect();

    assert_eq!(
      listed,
      [
        ("a.csv", Some(3), Some("abc")),
        ("b.csv", None, None),
        ("keep/c.csv", Some(5), None)
      ]
    );

    assert_eq!(files[0].url, format!("{address}/download/a.csv"));

    let paths: Vec<String> = seen(&log).into_iter().map(|s| s.path).collect();

    assert!(
      !paths.iter().any(|p| p == "/skip"),
      "a folder the adapter skips is never listed: {paths:?}"
    );

    assert_eq!(paths.len(), 3, "the root, its next page and one folder: {paths:?}");

    Ok(())
  }

  #[test]
  fn a_listing_that_is_not_json_has_no_data_or_lacks_a_wanted_link_is_an_error_naming_the_page() {
    let (address, _) = serve(|request, _| match request.path.as_str() {
      "/html" => Reply::ok("<html>maintenance</html>"),
      "/empty" => Reply::ok(r#"{"links": {}}"#),
      "/file" => Reply::ok(r#"{"data": [{"attributes": {"kind": "file", "materialized_path": "/x.csv"}}]}"#),
      "/folder" => Reply::ok(r#"{"data": [{"attributes": {"kind": "folder", "materialized_path": "/sub/"}}]}"#),
      // An unwanted file needs no link: it is never downloaded.
      "/unwanted" => Reply::ok(r#"{"data": [{"attributes": {"kind": "file", "materialized_path": "/x.txt"}}]}"#),
      _ => Reply::status(404),
    });

    let list = |path: &str| {
      list_osf(
        &agent(),
        &Toy { remote: None },
        &format!("{address}{path}"),
        &FAST,
        &Cancel::new(),
        MAX_PAGES,
      )
    };

    for (path, reason) in [
      ("/html", "expected"),
      ("/empty", "no `data` array"),
      ("/file", "/x.csv has no download link"),
      ("/folder", "/sub/ has no listing link"),
    ] {
      match list(path) {
        Err(IngestError::Fetch { url, reason: why }) => {
          assert_eq!(url, format!("{address}{path}"));
          assert!(why.contains(reason), "{path}: {why}");
        }
        other => panic!("{path}: expected a fetch error, got {other:?}"),
      }
    }

    assert!(matches!(list("/unwanted").as_deref(), Ok([])));
  }

  #[test]
  fn a_listing_page_is_retried_after_a_transient_failure_but_not_after_a_missing_page() -> TestResult {
    let (address, log) = serve(|request, nth| match (request.path.as_str(), nth) {
      ("/flaky", 0) => Reply::status(503),
      ("/flaky", _) => Reply::ok(r#"{"data": []}"#),
      _ => Reply::status(404),
    });

    let toy = Toy { remote: None };

    assert_eq!(
      list_osf(
        &agent(),
        &toy,
        &format!("{address}/flaky"),
        &FAST,
        &Cancel::new(),
        MAX_PAGES
      )?,
      []
    );

    assert_eq!(seen(&log).len(), 2);

    let missing = list_osf(
      &agent(),
      &toy,
      &format!("{address}/missing"),
      &FAST,
      &Cancel::new(),
      MAX_PAGES,
    );

    assert!(matches!(missing, Err(IngestError::Fetch { .. })), "{missing:?}");
    assert_eq!(seen(&log).len(), 3, "a 404 is asked once");

    Ok(())
  }

  #[test]
  fn a_transient_failure_that_persists_is_final_after_the_last_attempt() -> TestResult {
    let (address, log) = serve(|_, _| Reply::status(503));
    let bench = Bench::new()?;

    let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

    assert!(
      matches!(&error, IngestError::Fetch { reason, .. } if reason.contains("503")),
      "{error}"
    );

    assert_eq!(seen(&log).len(), 3, "exactly `attempts` requests");

    Ok(())
  }

  #[test]
  fn a_permanent_failure_is_not_retried() -> TestResult {
    let (address, log) = serve(|_, _| Reply::status(404));
    let bench = Bench::new()?;

    let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();
    assert!(matches!(error, IngestError::Fetch { .. }), "{error}");
    assert_eq!(seen(&log).len(), 1);

    Ok(())
  }

  #[test]
  fn a_body_cut_short_is_resumed_from_the_byte_it_stopped_at() -> TestResult {
    let (address, log) = serve(|request, _| match request.range {
      None => Reply::cut(&BODY[..8]),
      Some(start) => Reply::part(
        usize::try_from(start).unwrap_or_default(),
        usize::try_from(start).unwrap_or_default(),
      ),
    });

    let bench = Bench::new()?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
    assert_eq!(bench.read()?, BODY);

    let ranges: Vec<_> = seen(&log).into_iter().map(|s| s.range).collect();
    assert_eq!(ranges, [None, Some(8)]);

    let target = bench.root().join("file.csv");

    assert_eq!(
      bench.store.cached_fingerprint(&target)?,
      Some(Key::from(blake3::hash(BODY))),
      "the fingerprint covers both attempts' bytes"
    );

    assert!(!bench.partial_left());

    Ok(())
  }

  #[test]
  fn a_connection_that_breaks_off_inside_a_declared_body_is_resumed_after_the_bytes_that_arrived() -> TestResult {
    let (address, log) = serve(|request, _| match request.range {
      // The reply promises all 20 bytes but the connection closes after 8.
      None => Reply {
        headers: vec![("content-length", BODY.len().to_string())],
        ..Reply::cut(&BODY[..8])
      },
      Some(start) => {
        let start = usize::try_from(start).unwrap_or_default();
        Reply::part(start, start)
      }
    });

    let bench = Bench::new()?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Downloaded);
    assert_eq!(bench.read()?, BODY);

    let ranges: Vec<_> = seen(&log).into_iter().map(|s| s.range).collect();
    assert_eq!(ranges, [None, Some(8)]);

    Ok(())
  }

  #[test]
  fn a_partial_file_from_an_earlier_run_is_resumed_and_reported_so() -> TestResult {
    let (address, log) = serve(|request, _| match request.range {
      Some(5) => Reply::part(5, 5),
      _ => Reply::status(500),
    });

    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Resumed);
    assert_eq!(bench.read()?, BODY);
    assert_eq!(seen(&log).len(), 1);

    Ok(())
  }

  #[test]
  fn a_host_that_ignores_the_range_sends_the_file_again_and_it_counts_as_downloaded() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Downloaded);

    assert_eq!(
      bench.read()?,
      BODY,
      "the partial bytes are not kept in front of the whole file"
    );

    assert_eq!(seen(&log)[0].range, Some(5));

    Ok(())
  }

  #[test]
  fn a_range_answered_from_another_offset_restarts_the_download() -> TestResult {
    let (address, log) = serve(|request, _| match request.range {
      // The host claims to answer from byte 0 although byte 5 was asked for.
      Some(_) => Reply::part(0, 0),
      None => Reply::ok(BODY),
    });

    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Downloaded);
    assert_eq!(bench.read()?, BODY);

    let ranges: Vec<_> = seen(&log).into_iter().map(|s| s.range).collect();
    assert_eq!(ranges, [Some(5), None]);

    Ok(())
  }

  #[test]
  fn a_whole_partial_with_no_published_size_is_fetched_again_after_an_unsatisfiable_range() -> TestResult {
    let (address, log) = serve(|request, _| match request.range {
      Some(_) => Reply::status(416),
      None => Reply::ok(BODY),
    });

    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), BODY)?;

    let fetched = bench.fetch_file(&published(&address, false), &FAST)?;
    assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
    assert_eq!(bench.read()?, BODY);

    let ranges: Vec<_> = seen(&log).into_iter().map(|s| s.range).collect();
    assert_eq!(ranges, [Some(20), None]);

    Ok(())
  }

  #[test]
  fn a_whole_partial_at_the_published_size_is_checked_and_renamed_without_asking_the_host() -> TestResult {
    let (address, log) = serve(|_, _| Reply::status(500));
    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), BODY)?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Resumed);
    assert_eq!(bench.read()?, BODY);
    assert_eq!(seen(&log), []);

    Ok(())
  }

  #[test]
  fn a_partial_longer_than_the_published_file_is_dropped_and_the_file_downloaded_whole() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), [b'x'; 64])?;

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Downloaded);
    assert_eq!(bench.read()?, BODY);
    assert_eq!(seen(&log)[0].range, None, "nothing of the dropped partial is resumed");

    Ok(())
  }

  #[test]
  fn more_bytes_than_published_is_a_permanent_error_that_drops_the_partial() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok([BODY, BODY].concat()));
    let bench = Bench::new()?;

    let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

    assert!(
      matches!(&error, IngestError::Fetch { reason, .. } if reason.contains("received 40 bytes, more than the published 20")),
      "{error}"
    );

    assert_eq!(seen(&log).len(), 1);
    assert!(!bench.partial_left() && bench.read().is_err());

    Ok(())
  }

  #[test]
  fn a_checksum_mismatch_is_refused_and_the_partial_removed() -> TestResult {
    let (address, _) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;

    let file = RemoteFile {
      sha256: Some(hex(&Sha256::digest(b"other"))),
      ..published(&address, true)
    };

    let error = bench.fetch_file(&file, &FAST).unwrap_err();

    assert!(
      matches!(&error, IngestError::Checksum { actual, .. } if *actual == hex(&Sha256::digest(BODY))),
      "{error}"
    );

    assert!(!bench.partial_left() && bench.read().is_err());

    Ok(())
  }

  #[test]
  fn an_upper_case_published_checksum_is_accepted() -> TestResult {
    let (address, _) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;

    let file = RemoteFile {
      sha256: Some(hex(&Sha256::digest(BODY)).to_uppercase()),
      ..published(&address, true)
    };

    assert_eq!(bench.fetch_file(&file, &FAST)?.outcome, Fetched::Downloaded);

    Ok(())
  }

  #[test]
  fn a_file_present_at_another_size_is_left_alone_and_named() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;
    fs::write(bench.root().join("file.csv"), b"old")?;

    let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

    assert!(
      matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("is 3 bytes, but the published file is 20")),
      "{error}"
    );

    assert_eq!(bench.read()?, b"old");
    assert_eq!(seen(&log), []);

    Ok(())
  }

  #[test]
  fn a_file_present_with_no_published_size_is_kept_at_any_size() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;
    fs::write(bench.root().join("file.csv"), b"old")?;

    let fetched = bench.fetch_file(&published(&address, false), &FAST)?;
    assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Present, 3));
    assert_eq!(seen(&log), []);

    Ok(())
  }

  #[test]
  fn a_cancellation_during_a_pause_ends_the_download_without_waiting_out_the_pause() -> TestResult {
    let (address, log) = serve(|_, _| Reply::status(503));
    let bench = Bench::new()?;

    let slow = Retry {
      attempts: 3,
      base: Duration::from_secs(30),
    };

    let cancel = bench.cancel.clone();

    let canceller = std::thread::spawn(move || {
      std::thread::sleep(Duration::from_millis(200));
      cancel.cancel();
    });

    let started = Instant::now();
    let error = bench.fetch_file(&published(&address, true), &slow).unwrap_err();
    let _ = canceller.join();

    assert!(error.is_cancelled(), "{error}");
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert_eq!(seen(&log).len(), 1);

    Ok(())
  }

  #[test]
  fn an_osf_project_is_listed_downloaded_and_checked_end_to_end() -> TestResult {
    let (address, _) = serve_at(|base| {
      move |request: &Seen, _| match request.path.as_str() {
        "/nodes/p/files/osfstorage/" => Reply::ok(
          serde_json::json!({ "data": [{
            "attributes": {
              "kind": "file", "materialized_path": "/sub/file.csv", "size": BODY.len(),
              "extra": { "hashes": { "sha256": hex(&Sha256::digest(BODY)) } },
            },
            "links": { "download": format!("{base}/blob") },
          }]})
          .to_string(),
        ),
        "/blob" => Reply::ok(BODY),
        _ => Reply::status(404),
      }
    });

    let bench = Bench::new()?;

    let toy = Toy {
      remote: Some(Remote::Osf { project: "p" }),
    };

    let summary = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, &address)?;
    assert_eq!(summary.files.len(), 1);

    assert_eq!(
      (
        summary.files[0].path.as_str(),
        summary.files[0].outcome,
        summary.downloaded
      ),
      ("sub/file.csv", Fetched::Downloaded, 20)
    );

    assert_eq!(fs::read(bench.root().join("sub/file.csv"))?, BODY);

    Ok(())
  }

  #[test]
  fn a_failed_file_is_named_and_the_others_are_kept() -> TestResult {
    let (address, _) = serve(|request, _| match request.path.as_str() {
      "/file.csv" => Reply::ok(BODY),
      _ => Reply::status(404),
    });

    let bench = Bench::new()?;

    let missing = RemoteFile {
      path: "gone.csv".to_owned(),
      url: format!("{address}/gone.csv"),
      bytes: None,
      sha256: None,
    };

    let toy = Toy {
      remote: Some(Remote::Files(vec![published(&address, true), missing])),
    };

    let error = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, "unused").unwrap_err();

    match error {
      IngestError::Files { total, failures } => {
        assert_eq!(total, 2);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].0, "gone.csv");
      }
      other => panic!("expected the failed file named, got {other}"),
    }

    assert_eq!(bench.read()?, BODY);

    Ok(())
  }

  #[test]
  fn two_files_placed_at_one_path_are_refused_before_any_download() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;

    let twice = vec![
      published(&address, true),
      RemoteFile {
        url: format!("{address}/elsewhere.csv"),
        ..published(&address, true)
      },
    ];

    let toy = Toy {
      remote: Some(Remote::Files(twice)),
    };

    let error = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, "unused").unwrap_err();

    assert!(
      matches!(&error, IngestError::Unrecognised { path, reason } if path.ends_with("file.csv") && reason.contains("elsewhere.csv")),
      "{error}"
    );

    assert_eq!(seen(&log), []);

    Ok(())
  }

  #[test]
  fn pauses_double_from_the_base_and_saturate() {
    let retry = Retry {
      attempts: 4,
      base: Duration::from_secs(1),
    };

    let pauses: Vec<u64> = (1..=3).map(|attempt| retry.pause(attempt).as_secs()).collect();
    assert_eq!(pauses, [2, 4, 8], "the pauses the fetch has always used");
    assert_eq!(Retry::DEFAULT.pause(1), Duration::from_secs(2));
    assert_eq!(retry.pause(40), Duration::from_secs(1).saturating_mul(u32::MAX));
  }

  #[test]
  fn a_transient_failure_is_one_another_attempt_may_not_see() {
    let transient = |error: ureq::Error| Failure::request("u", &error).transient;

    for code in [408, 429, 500, 503, 599] {
      assert!(transient(ureq::Error::StatusCode(code)), "{code}");
    }

    for code in [400, 401, 403, 404, 410, 416] {
      assert!(!transient(ureq::Error::StatusCode(code)), "{code}");
    }

    assert!(transient(ureq::Error::ConnectionFailed));
    assert!(transient(ureq::Error::HostNotFound));

    for timeout in [
      ureq::Timeout::Connect,
      ureq::Timeout::RecvResponse,
      ureq::Timeout::RecvBody,
    ] {
      assert!(transient(ureq::Error::Timeout(timeout)), "{timeout:?}");
    }

    assert!(transient(ureq::Error::Io(std::io::ErrorKind::ConnectionReset.into())));
    assert!(!transient(ureq::Error::BadUri("x".to_owned())));
    assert!(!Failure::from(IngestError::Cancelled).transient);
  }

  #[test]
  fn hex_and_content_range_read_and_write_their_formats() {
    assert_eq!(hex(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
    assert_eq!(hex(&[]), "");

    assert_eq!(
      hex(&Sha256::digest(b"abc")),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    assert_eq!(range_start("bytes 8-19/20"), Some(8));
    assert_eq!(range_start(" bytes 0-0/*"), Some(0));
    assert_eq!(range_start("bytes */20"), None);
    assert_eq!(range_start("items 1-2/3"), None);
  }

  #[test]
  fn both_hashes_cover_every_byte_whether_or_not_they_run_side_by_side() {
    let data: Vec<u8> = (0..3 * JOIN_HASHES + 17)
      .map(|i| u8::try_from(i % 251).unwrap_or(0))
      .collect();

    // One small piece, one exactly at the threshold, one above it, and the small tail.
    let pieces = [10, JOIN_HASHES, 2 * JOIN_HASHES - 3, 10];
    let mut hashes = Hashes::new();
    let mut at = 0;

    for piece in pieces {
      hashes.update(&data[at..at + piece]);
      at += piece;
    }

    assert_eq!(at, data.len());
    assert_eq!(hashes.bytes, data.len() as u64);
    assert_eq!(hashes.blake3.finalize(), blake3::hash(&data));
    assert_eq!(hashes.sha256.finalize(), Sha256::digest(&data));
  }

  #[test]
  fn the_partial_file_sits_beside_its_target_with_the_suffix() {
    assert_eq!(partial_path(Path::new("a/b.mat")), Path::new("a/b.mat.part"));
  }

  #[test]
  fn a_cancellation_between_chunks_keeps_what_arrived_and_the_next_fetch_resumes_after_it() -> TestResult {
    let bench = Bench::new()?;
    let cancel = Cancel::new();
    let flag = cancel.clone();

    let (address, _) = serve(move |_, _| {
      let flag = flag.clone();

      let until_cancelled = move || {
        let deadline = Instant::now() + Duration::from_secs(5);

        while !flag.is_cancelled() && Instant::now() < deadline {
          std::thread::sleep(Duration::from_millis(1));
        }
      };

      Reply {
        // Eight bytes at once, four more once the fetch is cancelled, the rest only long after.
        rest: vec![
          (Box::new(until_cancelled), BODY[8..12].to_vec()),
          (
            Box::new(|| std::thread::sleep(Duration::from_secs(3))),
            BODY[12..].to_vec(),
          ),
        ],
        ..Reply::ok(&BODY[..8])
      }
    });

    let canceller = {
      let cancel = cancel.clone();

      std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        cancel.cancel();
      })
    };

    let started = Instant::now();

    let error = bench
      .fetch_file_until(&published(&address, true), &FAST, &cancel)
      .unwrap_err();

    let _ = canceller.join();
    assert!(error.is_cancelled(), "{error}");

    assert!(
      started.elapsed() < Duration::from_secs(3),
      "the fetch stopped at the next chunk, not at the end of the body: {:?}",
      started.elapsed()
    );

    let kept = fs::read(partial_path(&bench.root().join("file.csv")))?;
    assert!((8..20).contains(&kept.len()) && BODY.starts_with(&kept), "{kept:?}");
    assert!(bench.read().is_err(), "nothing is renamed into place");

    let (address, log) = serve(|request, _| match request.range {
      Some(start) => {
        let start = usize::try_from(start).unwrap_or_default();
        Reply::part(start, start)
      }
      None => Reply::status(500),
    });

    let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(fetched.outcome, Fetched::Resumed);
    assert_eq!(bench.read()?, BODY);
    assert_eq!(seen(&log)[0].range, Some(kept.len() as u64));

    Ok(())
  }

  #[test]
  fn a_fetch_cancelled_before_it_starts_asks_the_host_nothing() -> TestResult {
    let (address, log) = serve(|_, _| Reply::ok(r#"{"data": []}"#));
    let bench = Bench::new()?;
    let options = Options::default();
    options.cancel.cancel();

    for remote in [
      Remote::Osf { project: "p" },
      Remote::Files(vec![published(&address, true)]),
    ] {
      let toy = Toy { remote: Some(remote) };
      let error = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, &address).unwrap_err();

      assert!(error.is_cancelled(), "{error}");
    }

    assert_eq!(seen(&log), []);
    assert!(bench.read().is_err() && !bench.partial_left());

    Ok(())
  }

  #[test]
  fn a_cancellation_during_a_listing_stops_before_the_next_page() {
    let cancel = Cancel::new();
    let flag = cancel.clone();

    let (address, log) = serve_at(move |base| {
      move |request: &Seen, _| {
        if request.path == "/first" {
          flag.cancel();
        }

        Reply::ok(serde_json::json!({ "data": [], "links": { "next": format!("{base}/second") } }).to_string())
      }
    });

    let listed = list_osf(
      &agent(),
      &Toy { remote: None },
      &format!("{address}/first"),
      &FAST,
      &cancel,
      MAX_PAGES,
    );

    assert!(listed.as_ref().is_err_and(IngestError::is_cancelled), "{listed:?}");

    let paths: Vec<String> = seen(&log).into_iter().map(|s| s.path).collect();
    assert_eq!(paths, ["/first"]);
  }

  #[test]
  fn a_listing_that_links_back_to_a_page_already_read_ends_with_each_file_once() -> TestResult {
    let (address, log) = serve_at(|base| {
      move |_: &Seen, _| {
        // The page's next link and its one folder both lead back to the page itself.
        Reply::ok(
          serde_json::json!({
            "data": [
              {
                "attributes": { "kind": "file", "materialized_path": "/a.csv" },
                "links": { "download": format!("{base}/a.csv") },
              },
              {
                "attributes": { "kind": "folder", "materialized_path": "/loop/" },
                "relationships": { "files": { "links": { "related": { "href": format!("{base}/root") } } } },
              },
            ],
            "links": { "next": format!("{base}/root") },
          })
          .to_string(),
        )
      }
    });

    let files = list_osf(
      &agent(),
      &Toy { remote: None },
      &format!("{address}/root"),
      &FAST,
      &Cancel::new(),
      MAX_PAGES,
    )?;

    assert_eq!(files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["a.csv"]);
    assert_eq!(seen(&log).len(), 1, "the page is read once");

    Ok(())
  }

  #[test]
  fn a_listing_that_never_ends_is_refused_after_the_page_limit() {
    let (address, log) = serve_at(|base| {
      move |request: &Seen, _| {
        // Every page links to a fresh one: /p0 -> /p1 -> /p2 ...
        let page: u64 = request.path.trim_start_matches("/p").parse().unwrap_or(0);
        Reply::ok(serde_json::json!({ "data": [], "links": { "next": format!("{base}/p{}", page + 1) } }).to_string())
      }
    });

    let listed = list_osf(
      &agent(),
      &Toy { remote: None },
      &format!("{address}/p0"),
      &FAST,
      &Cancel::new(),
      3,
    );

    match listed {
      Err(IngestError::Fetch { url, reason }) => {
        assert_eq!(url, format!("{address}/p3"));
        assert!(reason.contains("runs past 3 pages"), "{reason}");
      }
      other => panic!("expected the listing refused, got {other:?}"),
    }

    assert_eq!(seen(&log).len(), 3);
  }

  #[test]
  fn no_more_than_max_downloads_run_at_once_whatever_the_jobs_asked() -> TestResult {
    let (running, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));

    let (address, log) = {
      let (running, most) = (Arc::clone(&running), Arc::clone(&most));

      serve(move |_, _| {
        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
        most.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(300));
        running.fetch_sub(1, Ordering::SeqCst);

        Reply::ok(BODY)
      })
    };

    let files: Vec<RemoteFile> = (0..2 * MAX_DOWNLOADS)
      .map(|i| RemoteFile {
        path: format!("f{i:02}.csv"),
        url: format!("{address}/f{i:02}.csv"),
        bytes: Some(BODY.len() as u64),
        sha256: None,
      })
      .collect();

    let toy = Toy {
      remote: Some(Remote::Files(files)),
    };

    let bench = Bench::new()?;

    let options = Options {
      jobs: 64,
      cancel: Cancel::new(),
    };

    // A pool with a thread for every file, so only the cap can hold the downloads back.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2 * MAX_DOWNLOADS).build()?;
    let summary = pool.install(|| fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused"))?;

    assert_eq!(summary.files.len(), 2 * MAX_DOWNLOADS);
    assert_eq!(seen(&log).len(), 2 * MAX_DOWNLOADS);

    assert_eq!(
      most.load(Ordering::SeqCst),
      MAX_DOWNLOADS,
      "the cap is reached and never passed"
    );

    Ok(())
  }

  #[test]
  fn downloads_start_largest_first() -> TestResult {
    let sizes = [("a.csv", 3), ("b.csv", 20), ("c.csv", 7), ("d.csv", 12)];

    let (address, log) = serve(move |request, _| {
      let size = sizes
        .iter()
        .find(|(name, _)| request.path == format!("/{name}"))
        .map_or(0, |(_, size)| *size);

      Reply::ok(&BODY[..size])
    });

    let files = sizes
      .iter()
      .map(|(name, size)| RemoteFile {
        path: (*name).to_owned(),
        url: format!("{address}/{name}"),
        bytes: Some(*size as u64),
        sha256: None,
      })
      .collect();

    let toy = Toy {
      remote: Some(Remote::Files(files)),
    };

    let bench = Bench::new()?;

    let options = Options {
      jobs: 1,
      cancel: Cancel::new(),
    };

    let summary = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused")?;
    let paths: Vec<String> = seen(&log).into_iter().map(|s| s.path).collect();

    assert_eq!(paths, ["/b.csv", "/d.csv", "/c.csv", "/a.csv"]);

    let listed: Vec<&str> = summary.files.iter().map(|f| f.path.as_str()).collect();

    assert_eq!(
      listed,
      ["a.csv", "b.csv", "c.csv", "d.csv"],
      "the summary is sorted by path"
    );

    assert_eq!(summary.downloaded, 42);

    Ok(())
  }

  #[test]
  fn a_restart_takes_the_dropped_bytes_back_off_the_progress_bar() -> TestResult {
    // The host ignores the range: the five partial bytes found on disk are dropped and streamed again.
    let (address, _) = serve(|_, _| Reply::ok(BODY));
    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

    bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(bench.credited(), 20, "each byte of the file counts once");

    // A file already present counts at its size.
    bench.fetch_file(&published(&address, true), &FAST)?;
    assert_eq!(bench.credited(), 40);

    Ok(())
  }

  #[test]
  fn a_resumed_file_counts_its_kept_and_its_new_bytes_once_each() -> TestResult {
    let (address, _) = serve(|request, _| match request.range {
      Some(5) => Reply::part(5, 5),
      _ => Reply::status(500),
    });

    let bench = Bench::new()?;
    fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

    assert_eq!(
      bench.fetch_file(&published(&address, true), &FAST)?.outcome,
      Fetched::Resumed
    );

    assert_eq!(bench.credited(), 20);

    Ok(())
  }
}
