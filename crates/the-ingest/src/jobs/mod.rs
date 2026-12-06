//! How the engine runs its work: how many units at once ([`Options`], [`default_jobs`]), and the runner itself.
//!
//! The runner hands out work through a shared cursor, the largest first. Results come back in the order of the
//! work, a cancellation stops new work, and one failure never hides the others.
//!
//! # Examples
//!
//! ```
//! use the_ingest::Options;
//!
//! // Every core, unless memory says fewer; a clone of the flag cancels the run from a signal handler.
//! let options = Options::default();
//! assert!(options.jobs >= 1);
//! let cancel = options.cancel.clone();
//! cancel.cancel();
//! assert!(options.cancel.is_cancelled());
//! ```

#[cfg(any(target_os = "linux", test))]
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;

use the_store::{Cancel, WithCauses};
use tracing::warn;

use the_adapter::IngestError;

use crate::fetch::MAX_DOWNLOADS;

/// Units run at once when the machine's parallelism cannot be read.
pub const DEFAULT_JOBS: usize = 4;

// A parse of large files keeps getting faster up to one job per core. The budget is a little above what one such
// job was measured to hold at its peak, the page cache of the file it reads included. So every core is used, and
// memory caps the jobs only on a small machine.
/// Memory budgeted per job when choosing [`default_jobs`] (half the machine's memory is given to jobs).
///
/// It is one figure for every dataset: an adapter cannot yet state what its own parse needs.
pub(crate) const JOB_MEMORY: u64 = 640 << 20;

/// How to run the engine: [`build`](crate::build), [`verify`](crate::verify) and [`fetch`](mod@crate::fetch).
///
/// # Examples
///
/// ```
/// use the_ingest::{Options, default_jobs};
/// use the_store::Cancel;
///
/// // A host keeps a clone of the flag (for its signal handler) and passes on what the user asked for.
/// let cancel = Cancel::new();
/// let asked = Options::new(cancel.clone()).with_jobs(Some(2)).with_downloads(Some(3));
/// assert_eq!((asked.jobs, asked.downloads), (2, 3));
///
/// // Nothing asked: the default. Zero counts as one.
/// assert_eq!(Options::new(cancel.clone()).with_jobs(None).jobs, default_jobs());
/// assert_eq!(Options::new(cancel.clone()).with_jobs(Some(0)).jobs, 1);
/// assert_eq!(Options::new(cancel).with_downloads(None).downloads, the_ingest::fetch::MAX_DOWNLOADS);
/// ```
#[derive(Debug, Clone)]
pub struct Options {
  /// Units run at once; 0 counts as 1, and more than there are units is capped at their number.
  ///
  /// A build or a parity check also runs no more units at once than the rayon pool it is called on has threads. A
  /// fetch does not read this: see [`Options::downloads`].
  pub jobs: usize,
  /// Files this call downloads at once; 0 counts as 1, and more than [`MAX_DOWNLOADS`] counts as that many. The
  /// process as a whole never runs more than `THE_DOWNLOADS` exchanges at once.
  pub downloads: usize,
  /// Polled by every unit's work; a cancelled run publishes nothing half-done.
  pub cancel: Cancel,
  /// Whether a fetch lists an OSF project even when the pinned source index names every file present at its size
  /// (default `false`: such a fetch asks the host nothing).
  ///
  /// Without it, a file added upstream since the last build is not noticed. A file that vanishes between that check
  /// and the fetch's own look at it fails with [`IngestError::Fetch`] naming no URL; a rerun with `refresh` lists
  /// again.
  pub refresh: bool,
  /// Whether a build hashes a source beside its parse rather than in the same pass, for a parse that reads by address
  /// ([`Native::reads_by_address`](the_adapter::Native::reads_by_address)); default `false`.
  ///
  /// It changes only a unit whose source's fingerprint is unknown and whose parse says it reads by address (MAT
  /// v7.3): the parse then reads the file by address and the hash reads it once, side by side, where a hash in the
  /// pass reads the gaps in order and the parse reads much of the file again. Fingerprints and keys are the same
  /// either way. Asking the parse costs one short read of the file's header, so a unit hashed in its own pass (MAT
  /// v5) reads only that header more.
  pub hash_beside_parse: bool,
}

impl Options {
  /// [`default_jobs`] units and [`MAX_DOWNLOADS`] downloads at once, stopped by `cancel`.
  #[must_use]
  pub fn new(cancel: Cancel) -> Self {
    Self {
      jobs: default_jobs(),
      downloads: MAX_DOWNLOADS,
      cancel,
      refresh: false,
      hash_beside_parse: false,
    }
  }

  /// Runs `jobs` units at once, or [`default_jobs`] for `None`; never fewer than one.
  #[must_use]
  pub fn with_jobs(mut self, jobs: Option<usize>) -> Self {
    self.jobs = jobs.unwrap_or_else(default_jobs).max(1);
    self
  }

  /// Downloads `downloads` files at once, or [`MAX_DOWNLOADS`] for `None`; never fewer than one, never more than
  /// that cap.
  #[must_use]
  pub fn with_downloads(mut self, downloads: Option<usize>) -> Self {
    self.downloads = downloads.unwrap_or(MAX_DOWNLOADS).clamp(1, MAX_DOWNLOADS);
    self
  }

  /// Lists an OSF project on every fetch when `refresh`, even when the pinned source index covers every file.
  #[must_use]
  pub const fn with_refresh(mut self, refresh: bool) -> Self {
    self.refresh = refresh;
    self
  }

  /// Hashes a source beside a parse that reads by address when `on` ([`Options::hash_beside_parse`]).
  #[must_use]
  pub const fn with_hash_beside_parse(mut self, on: bool) -> Self {
    self.hash_beside_parse = on;
    self
  }
}

impl Default for Options {
  /// The defaults of [`Options::new`], with a fresh, uncancelled flag.
  fn default() -> Self {
    Self::new(Cancel::new())
  }
}

/// Units run at once by default: every core, unless memory says fewer.
///
/// That is the available parallelism, capped by half the machine's memory at `JOB_MEMORY` per job.
///
/// The memory is the machine's, or the limit of the control group the process runs in when that is smaller (a
/// container, a batch job). When the parallelism cannot be read, [`DEFAULT_JOBS`] stands in for the cores. Where
/// the platform does not tell its memory, memory caps nothing. The answer is never less than 1.
///
/// # Examples
///
/// ```
/// assert!(the_ingest::default_jobs() >= 1);
/// ```
#[must_use]
pub fn default_jobs() -> usize {
  jobs_cap(total_memory(), cores(), 0)
}

/// The machine's parallelism, or [`DEFAULT_JOBS`] when it cannot be read.
pub(crate) fn cores() -> usize {
  thread::available_parallelism().map_or(DEFAULT_JOBS, std::num::NonZero::get)
}

// A download holds a few buffers in memory while its writer catches up; when units and downloads run in one call,
// they share the half of memory given to jobs.
/// Bytes one download stream holds at most: its buffers ([`STREAM_BUFFERS`] of [`STREAM_CHUNK`]).
pub(crate) const STREAM_BYTES: u64 = (STREAM_BUFFERS * STREAM_CHUNK) as u64;

/// Buffers one download stream holds at most.
pub(crate) const STREAM_BUFFERS: usize = 4;

/// The bytes of one download buffer (1 MiB).
pub(crate) const STREAM_CHUNK: usize = 1 << 20;

/// Units run at once given `memory` bytes (`None`: unknown, so memory caps nothing), `cores` and `streams` downloads.
///
/// Half of `memory`, less what the streams' buffers hold ([`STREAM_BYTES`] each), at `JOB_MEMORY` per job, capped by
/// `cores`; never less than 1.
pub(crate) fn jobs_cap(memory: Option<u64>, cores: usize, streams: usize) -> usize {
  let by_memory = memory.map_or(usize::MAX, |bytes| {
    let buffers = STREAM_BYTES.saturating_mul(streams as u64);

    usize::try_from((bytes / 2).saturating_sub(buffers) / JOB_MEMORY).unwrap_or(usize::MAX)
  });

  cores.min(by_memory).max(1)
}

// Asked once per process: the answer does not change while it runs, and on macOS asking starts a program.
/// The memory this process may use, in bytes, if the platform says.
///
/// It is the machine's physical memory, or on Linux the limit of the process's control group when that is smaller.
pub(crate) fn total_memory() -> Option<u64> {
  /// The answer, read on first use.
  static TOTAL: OnceLock<Option<u64>> = OnceLock::new();

  *TOTAL.get_or_init(read_total_memory)
}

/// Reads [`total_memory`] from the platform.
///
/// On Linux it reads `/proc/meminfo` and the control groups, on macOS `sysctl hw.memsize`; elsewhere it is `None`.
fn read_total_memory() -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    let machine = meminfo_total(&std::fs::read_to_string("/proc/meminfo").ok()?)?;

    let limit = std::fs::read_to_string("/proc/self/cgroup")
      .ok()
      .and_then(|membership| cgroup_limit(&membership, Path::new("/sys/fs/cgroup")));

    Some(limit.map_or(machine, |limit| machine.min(limit)))
  }

  #[cfg(target_os = "macos")]
  {
    let output = std::process::Command::new("/usr/sbin/sysctl")
      .args(["-n", "hw.memsize"])
      .output()
      .ok()?;

    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
  }

  #[cfg(not(any(target_os = "linux", target_os = "macos")))]
  {
    None
  }
}

/// The `MemTotal` of a `/proc/meminfo` text, in bytes.
#[cfg(any(target_os = "linux", test))]
fn meminfo_total(text: &str) -> Option<u64> {
  let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
  let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;

  kib.checked_mul(1024)
}

// `/proc/meminfo` reports the host even inside a container or a batch job, whose control group may allow far less.
// A group's limit also binds every group inside it, so each folder from the process's own group up to the mount is
// asked. Version 2 keeps one tree (`0::<path>`, a limit in `memory.max`, the text `max` for none); version 1 keeps a
// tree per controller (`<id>:memory:<path>` under `memory/`, a limit in `memory.limit_in_bytes`, a huge number for
// none). A limit file that is missing or says `max` sets no limit.
/// The smallest memory limit, in bytes, of the control groups a process belongs to; `None` if none sets one.
///
/// # Arguments
///
/// * `membership` - the text of the process's `/proc/<pid>/cgroup`.
/// * `mount` - where the control-group file system is mounted (`/sys/fs/cgroup`).
#[cfg(any(target_os = "linux", test))]
fn cgroup_limit(membership: &str, mount: &Path) -> Option<u64> {
  let mut smallest: Option<u64> = None;

  for line in membership.lines() {
    let mut fields = line.splitn(3, ':');

    let (Some(hierarchy), Some(controllers), Some(group)) = (fields.next(), fields.next(), fields.next()) else {
      continue;
    };

    let (tree, file) = if hierarchy == "0" && controllers.is_empty() {
      (mount.to_path_buf(), "memory.max")
    } else if controllers.split(',').any(|controller| controller == "memory") {
      (mount.join("memory"), "memory.limit_in_bytes")
    } else {
      continue;
    };

    // Only plain folder names are followed: a group path seen from another namespace may hold `..`.
    let mut folder = tree.clone();

    let below = Path::new(group).components().filter_map(|part| match part {
      std::path::Component::Normal(name) => Some(name),
      _ => None,
    });

    for name in [None].into_iter().chain(below.map(Some)) {
      if let Some(name) = name {
        folder.push(name);
      }

      let limit = std::fs::read_to_string(folder.join(file))
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok());

      if let Some(limit) = limit {
        smallest = Some(smallest.map_or(limit, |smallest| smallest.min(limit)));
      }
    }
  }

  smallest
}

/// Each started item's result with its position in the item slice.
pub(crate) type Results<T> = Vec<(usize, Result<T, IngestError>)>;

// Jobs run as tasks on the rayon pool this is called on, so no more run at once than it has threads. A unit's store
// build runs apart (`the_store::apart`): its parse, lowering and hashing run on a pool the store lends it while it
// holds the unit's key lock, so a worker never waits on a lock it holds. The store sizes that pool after the pool
// its caller runs on, which is why a build's units stay on the caller's pool and only a fetch, which builds nothing,
// brings threads of its own.
/// Runs `job` on every item, at most `jobs` at once, and returns each started item's result with its position.
///
/// Items start strictly in slice order, on the rayon pool this is called on. No new item starts once `cancel`
/// fires. The results come back in slice order, whichever item finished first.
///
/// # Arguments
///
/// * `items` - the work, in the order it should start (largest first).
/// * `jobs` - items run at once, clamped to `1..=items.len()`.
/// * `cancel` - checked before each item starts; a running item is not interrupted here.
pub(crate) fn run<I: Sync, T: Send>(
  items: &[I],
  jobs: usize,
  cancel: &Cancel,
  job: impl Fn(&I) -> Result<T, IngestError> + Sync,
) -> Results<T> {
  let jobs = jobs.clamp(1, items.len().max(1));
  // A shared cursor, so items start strictly in the order given (largest first).
  let next = AtomicUsize::new(0);
  let results = Mutex::new(Vec::with_capacity(items.len()));

  let worker = || {
    while !cancel.is_cancelled() {
      let index = next.fetch_add(1, Ordering::Relaxed);
      let Some(item) = items.get(index) else { break };

      let result = job(item);

      if let Ok(mut results) = results.lock() {
        results.push((index, result));
      }
    }
  };

  rayon::scope(|scope| {
    for _ in 0..jobs {
      scope.spawn(|_| worker());
    }
  });

  let mut results = results.into_inner().unwrap_or_default();
  results.sort_unstable_by_key(|(index, _)| *index);

  results
}

/// Every item's success in slice order, or the run's cancellation, or every failure named by `name`.
///
/// `items` and `results` are what [`run`] was given and what it returned. A `cancel` that is set settles the run as
/// cancelled whatever the results say.
///
/// # Errors
///
/// [`IngestError::Cancelled`] if `cancel` fired or an item reported a cancellation (it wins over failures, since a
/// cancelled run's failures may be its own doing), else [`IngestError::Files`] naming every failed item.
pub(crate) fn settle<I, T>(
  items: &[I],
  results: Results<T>,
  cancel: &Cancel,
  name: impl Fn(&I) -> String,
) -> Result<Vec<T>, IngestError> {
  let mut done = Vec::with_capacity(results.len());
  let mut failures = Vec::new();
  let mut cancelled = cancel.is_cancelled();

  for (index, result) in results {
    match result {
      Ok(value) => done.push(value),
      Err(error) if error.is_cancelled() => cancelled = true,
      Err(error) => failures.push((name(&items[index]), WithCauses(&error).to_string())),
    }
  }

  if cancelled {
    warn!(
      finished = done.len(),
      units = items.len(),
      "cancelled; finished units are kept, a rerun does only the rest"
    );

    return Err(IngestError::Cancelled);
  }

  if !failures.is_empty() {
    return Err(IngestError::Files {
      total: items.len(),
      failures,
    });
  }

  Ok(done)
}

#[cfg(test)]
mod tests;
