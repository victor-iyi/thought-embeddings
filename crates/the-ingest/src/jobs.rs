//! Units run on every core: a shared cursor hands out work largest first, results come back in order, a cancellation
//! stops new work and a failure never hides the others.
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

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use the_store::{BoxError, Cancel, StoreError};
use tracing::warn;

use the_adapter::IngestError;

/// Units run at once when the machine's parallelism cannot be read.
pub const DEFAULT_JOBS: usize = 4;

// Measured with the ZuCo 1.0 parse on its 10 largest files (10.9 GB) on a 10-core, 24 GiB Mac, fingerprints cached:
// 4 jobs took 18.1 s and 17.6 s, 6 took 13.6 s, 8 took 13.8 s and 13.7 s, 10 took 10.7 s; peak footprint grew from
// 0.98 GB (4 jobs) to 1.70 GB (10 jobs) and maximum resident size, page cache of the read files included, from
// 2.6 GB to 5.5 GB, about 550 MB per job. So every core is used, and memory caps the jobs only on a small machine.
/// Memory budgeted per job when choosing [`default_jobs`] (half the machine's memory is given to jobs).
pub const JOB_MEMORY: u64 = 640 << 20;

/// How to run the engine: [`build`](crate::build), [`verify`](crate::verify) and [`fetch`](crate::fetch()).
#[derive(Debug, Clone)]
pub struct Options {
  /// Units run at once; 0 counts as 1, and more than there are units is capped at their number.
  pub jobs: usize,
  /// Polled by every unit's work; a cancelled run publishes nothing half-done.
  pub cancel: Cancel,
}

impl Default for Options {
  /// [`default_jobs`] at once, with a fresh, uncancelled flag.
  fn default() -> Self {
    Self {
      jobs: default_jobs(),
      cancel: Cancel::new(),
    }
  }
}

/// Units run at once by default: the available parallelism, capped by half the machine's memory at [`JOB_MEMORY`]
/// per job.
///
/// Falls back to [`DEFAULT_JOBS`] cores when the parallelism cannot be read, and ignores memory where the platform
/// does not say; never less than 1.
///
/// # Examples
///
/// ```
/// assert!(the_ingest::default_jobs() >= 1);
/// ```
#[must_use]
pub fn default_jobs() -> usize {
  let cores = thread::available_parallelism().map_or(DEFAULT_JOBS, std::num::NonZero::get);
  let by_memory = total_memory().map_or(usize::MAX, |bytes| {
    usize::try_from(bytes / 2 / JOB_MEMORY).unwrap_or(usize::MAX)
  });

  cores.min(by_memory).max(1)
}

/// The machine's physical memory in bytes, if the platform says (`/proc/meminfo` on Linux, `sysctl hw.memsize` on
/// macOS; `None` elsewhere).
fn total_memory() -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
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

/// Each started item's result with its position in the item slice.
pub(crate) type Results<T> = Vec<(usize, Result<T, IngestError>)>;

// Jobs run as tasks on rayon's pool, not on threads of their own: hashing inside a job (`update_rayon`, the store's
// parallel file hashing) then joins on the same pool, so it runs inline while every core has a unit and spreads onto
// idle cores at the tail. Threads of their own doubled the runnable threads and left rayon's workers spinning for
// work (a sampled ZuCo build spent more samples in `swtch_pri` than in inflate).
/// Runs `job` on every item, at most `jobs` at once on rayon's pool, items started strictly in slice order; stops
/// taking new items once `cancel` fires. Returns each started item's result with its position, in slice order.
///
/// # Arguments
///
/// * `items` - the work, in the order it should start (largest first).
/// * `jobs` - items run at once, clamped to `1..=items.len()`.
/// * `cancel` - checked before each item starts; a running item is not interrupted here.
/// * `job` - the work on one item.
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
/// # Arguments
///
/// * `items` - the items [`run`] was given.
/// * `results` - what [`run`] returned for them.
/// * `cancel` - the run's flag; set, it settles the run as cancelled whatever the results.
/// * `name` - names an item in the error.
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
      Err(error) => failures.push((name(&items[index]), error.to_string())),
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

// The store reports a producer's cancellation only when it is its own error type.
/// An engine error as a store producer's error, a cancellation as [`StoreError::Cancelled`].
pub(crate) fn box_error(error: IngestError) -> BoxError {
  if error.is_cancelled() {
    Box::new(StoreError::Cancelled)
  } else {
    Box::new(error)
  }
}

/// Reads a JSON file into `T`.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be read, [`IngestError::Json`] if it does not parse as `T`; both name it.
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, IngestError> {
  let text = fs::read(path).map_err(|source| IngestError::io(path, source))?;

  serde_json::from_slice(&text).map_err(|source| IngestError::Json {
    path: path.to_path_buf(),
    source,
  })
}

#[cfg(test)]
mod tests {
  use std::time::Duration;

  use super::*;

  #[test]
  fn the_default_job_count_is_at_least_one_and_at_most_the_cores() {
    let cores = thread::available_parallelism().map_or(DEFAULT_JOBS, std::num::NonZero::get);

    assert!((1..=cores).contains(&default_jobs()));
  }

  /// Runs `body` on a pool of its own with `threads` threads, so a test does not depend on the machine's cores.
  fn on_threads<T: Send>(threads: usize, body: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .map_or_else(
        |error| panic!("a pool of {threads} threads: {error}"),
        |pool| pool.install(body),
      )
  }

  #[test]
  fn results_come_back_in_slice_order_even_when_later_items_finish_first() {
    let items: Vec<u64> = (0..4).collect();
    let finished = Mutex::new(Vec::new());
    let changed = std::sync::Condvar::new();
    // Every item runs at once, and each waits for the one after it: they finish last to first. A condition, not
    // sleeps, so a loaded runner that starts threads late cannot reorder them.
    let results = on_threads(4, || {
      run(&items, 4, &Cancel::new(), |&i| {
        let done = finished.lock().map_err(|_| IngestError::Cancelled)?;
        let (mut done, wait) = changed
          .wait_timeout_while(done, Duration::from_secs(10), |done| i < 3 && !done.contains(&(i + 1)))
          .map_err(|_| IngestError::Cancelled)?;
        if wait.timed_out() {
          return Err(IngestError::Cancelled);
        }
        done.push(i);
        changed.notify_all();
        Ok(i)
      })
    });

    assert_eq!(finished.into_inner().unwrap_or_default(), [3, 2, 1, 0]);
    assert!(
      results.iter().all(|(_, result)| result.is_ok()),
      "an item timed out waiting for the next"
    );
    let order: Vec<usize> = results.iter().map(|(index, _)| *index).collect();
    assert_eq!(order, [0, 1, 2, 3]);
  }

  #[test]
  fn results_come_back_in_order_and_failures_are_all_named() {
    let items: Vec<u32> = (0..50).collect();
    let cancel = Cancel::new();
    let results = run(&items, 8, &cancel, |&i| {
      if i % 10 == 3 {
        Err(IngestError::Unrecognised {
          path: "x".into(),
          reason: i.to_string(),
        })
      } else {
        Ok(i * 2)
      }
    });
    assert_eq!(results.len(), 50);
    assert!(results.windows(2).all(|pair| pair[0].0 < pair[1].0));

    match settle(&items, results, &cancel, u32::to_string) {
      Err(IngestError::Files { total, failures }) => {
        assert_eq!(total, 50);
        let names: Vec<&str> = failures.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["3", "13", "23", "33", "43"]);
      }
      other => panic!("expected every failure named, got {other:?}"),
    }
  }

  #[test]
  fn every_item_succeeding_settles_to_the_values_in_slice_order() -> Result<(), IngestError> {
    let items: Vec<u32> = (0..20).rev().collect();
    let cancel = Cancel::new();
    let results = run(&items, 4, &cancel, |&i| Ok(i + 1));

    assert_eq!(
      settle(&items, results, &cancel, u32::to_string)?,
      (1..=20).rev().collect::<Vec<_>>()
    );
    Ok(())
  }

  #[test]
  fn exactly_the_job_count_run_at_once_on_a_pool_with_more_threads() {
    let items: Vec<u32> = (0..6).collect();
    let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let results = on_threads(8, || {
      run(&items, 3, &Cancel::new(), |_| {
        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
        most.fetch_max(now, Ordering::SeqCst);
        // A latch: each job waits (up to a bound) until three run at once, so a run of fewer never reaches three.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while most.load(Ordering::SeqCst) < 3 && std::time::Instant::now() < deadline {
          thread::sleep(Duration::from_millis(1));
        }
        thread::sleep(Duration::from_millis(5));
        running.fetch_sub(1, Ordering::SeqCst);
        Ok(())
      })
    });

    assert_eq!(results.len(), 6);
    assert_eq!(most.load(Ordering::SeqCst), 3, "three at once, never more");
  }

  #[test]
  fn one_job_starts_items_strictly_in_slice_order_and_zero_jobs_means_one() {
    let items: Vec<u32> = (0..10).collect();
    for jobs in [0, 1] {
      let started = Mutex::new(Vec::new());
      let _ = run(&items, jobs, &Cancel::new(), |&i| {
        started.lock().map_err(|_| IngestError::Cancelled)?.push(i);
        Ok(())
      });
      assert_eq!(started.into_inner().unwrap_or_default(), items, "jobs = {jobs}");
    }
  }

  #[test]
  fn no_items_settle_to_nothing() -> Result<(), IngestError> {
    let items: [u32; 0] = [];
    let cancel = Cancel::new();
    let results = run(&items, 8, &cancel, |_| Ok(()));

    assert_eq!(settle(&items, results, &cancel, u32::to_string)?, []);
    Ok(())
  }

  #[test]
  fn a_cancellation_stops_new_items_and_settles_to_cancelled_even_beside_failures() {
    let items: Vec<u32> = (0..100).collect();
    let cancel = Cancel::new();
    let results = run(&items, 1, &cancel, |&i| {
      if i == 4 {
        cancel.cancel();
      }
      if i == 2 {
        return Err(IngestError::Unrecognised {
          path: "x".into(),
          reason: "bad".to_owned(),
        });
      }
      Ok(i)
    });
    assert_eq!(results.len(), 5, "items after the cancellation are never started");

    let settled = settle(&items, results, &cancel, u32::to_string);
    assert!(matches!(settled, Err(IngestError::Cancelled)), "{settled:?}");
  }

  #[test]
  fn an_item_that_reports_cancellation_settles_the_run_as_cancelled() {
    let items = [1_u32, 2];
    let flag = Cancel::new();
    let results = run(&items, 2, &flag, |&i| {
      if i == 2 {
        Err(IngestError::Store(StoreError::Cancelled))
      } else {
        Ok(i)
      }
    });

    assert!(settle(&items, results, &flag, u32::to_string).is_err_and(|error| error.is_cancelled()));
  }

  #[test]
  fn a_cancelled_engine_error_becomes_the_stores_own_cancellation() {
    let cancelled = box_error(IngestError::Cancelled);
    assert!(matches!(
      cancelled.downcast_ref::<StoreError>(),
      Some(StoreError::Cancelled)
    ));

    let other = box_error(IngestError::NotBuilt("x".to_owned()));
    assert!(matches!(
      other.downcast_ref::<IngestError>(),
      Some(IngestError::NotBuilt(_))
    ));
  }

  #[test]
  fn read_json_names_the_file_on_a_missing_file_and_on_bad_json() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("missing.json");
    assert!(matches!(read_json::<u32>(&missing), Err(IngestError::Io { path, .. }) if path == missing));

    let bad = dir.path().join("bad.json");
    fs::write(&bad, b"{not json")?;
    assert!(matches!(read_json::<u32>(&bad), Err(IngestError::Json { path, .. }) if path == bad));

    fs::write(&bad, b"[1, 2]")?;
    assert_eq!(read_json::<Vec<u32>>(&bad)?, [1, 2]);
    Ok(())
  }

  #[test]
  fn the_machine_memory_is_read_where_the_platform_says() {
    if cfg!(any(target_os = "linux", target_os = "macos")) {
      assert!(
        total_memory().is_some_and(|bytes| bytes >= JOB_MEMORY),
        "{:?}",
        total_memory()
      );
    }
  }
}
