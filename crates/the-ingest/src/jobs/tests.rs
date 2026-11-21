//! Tests of the job runner: the default job count, the order of starts and results, the number run at once, and how
//! failures and cancellations settle.

use std::time::Duration;

use the_store::StoreError;

use super::*;
use crate::fetch::MAX_DOWNLOADS;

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
fn the_machine_memory_is_read_where_the_platform_says() {
  if cfg!(any(target_os = "linux", target_os = "macos")) {
    assert!(
      total_memory().is_some_and(|bytes| bytes >= JOB_MEMORY),
      "{:?}",
      total_memory()
    );
  }

  assert_eq!(total_memory(), total_memory(), "asked once, the answer is kept");
}

#[test]
fn meminfo_gives_its_total_in_bytes() {
  let text = "MemFree:  100 kB\nMemTotal:       16384256 kB\nSwapTotal: 0 kB\n";

  assert_eq!(meminfo_total(text), Some(16_384_256 * 1024));
  assert_eq!(meminfo_total("MemFree: 100 kB\n"), None);
  assert_eq!(meminfo_total("MemTotal: lots kB\n"), None);
}

/// Writes `text` to `path`, making its folders.
fn write(path: &Path, text: &str) -> std::io::Result<()> {
  if let Some(parent) = path.parent() {
    std::fs::create_dir_all(parent)?;
  }

  std::fs::write(path, text)
}

#[test]
fn the_smallest_limit_from_the_process_group_up_to_the_mount_caps_the_memory() -> std::io::Result<()> {
  let mount = tempfile::tempdir()?;
  let at = |relative: &str| mount.path().join(relative);

  // Version 2: the process's own group sets no limit, its parent sets the smallest, the root a larger one.
  write(&at("batch/job-7/memory.max"), "max\n")?;
  write(&at("batch/memory.max"), "1073741824\n")?;
  write(&at("memory.max"), "8589934592\n")?;

  assert_eq!(cgroup_limit("0::/batch/job-7\n", mount.path()), Some(1 << 30));

  // A group with no limit anywhere above it sets none; neither does a membership naming no memory controller.
  write(&at("free/memory.max"), "max\n")?;
  std::fs::remove_file(at("memory.max"))?;

  assert_eq!(cgroup_limit("0::/free\n", mount.path()), None);
  assert_eq!(cgroup_limit("3:cpu,cpuacct:/batch\n", mount.path()), None);
  assert_eq!(cgroup_limit("not a membership line\n", mount.path()), None);

  Ok(())
}

#[test]
fn a_version_one_memory_controller_is_read_from_its_own_tree() -> std::io::Result<()> {
  let mount = tempfile::tempdir()?;

  // Inside a container the group's path does not exist under the mount: the limit sits at the tree's root.
  write(&mount.path().join("memory/memory.limit_in_bytes"), "2147483648\n")?;

  let membership = "12:pids:/docker/abc\n7:cpu,memory:/docker/abc\n";
  assert_eq!(cgroup_limit(membership, mount.path()), Some(2 << 30));

  // A path that climbs out is not followed above the tree.
  write(&mount.path().join("memory.limit_in_bytes"), "1\n")?;
  assert_eq!(cgroup_limit("7:memory:/../..\n", mount.path()), Some(2 << 30));

  Ok(())
}

#[test]
fn options_take_the_callers_flag_and_the_jobs_it_asks_for() {
  let cancel = Cancel::new();
  let options = Options::new(cancel.clone());

  assert_eq!(options.jobs, default_jobs());

  cancel.cancel();

  assert!(
    options.cancel.is_cancelled(),
    "the options hold the caller's flag, not a new one"
  );

  assert_eq!(options.clone().with_jobs(Some(7)).jobs, 7);
  assert_eq!(options.clone().with_jobs(Some(0)).jobs, 1);
  assert_eq!(options.with_jobs(None).jobs, default_jobs());
  assert_eq!(Options::default().jobs, default_jobs());
}

#[test]
fn options_download_the_cap_at_once_unless_asked_for_fewer() {
  let options = Options::default();

  assert_eq!(options.downloads, MAX_DOWNLOADS);
  assert_eq!(options.clone().with_downloads(Some(2)).downloads, 2);
  assert_eq!(
    options.clone().with_downloads(Some(0)).downloads,
    1,
    "zero counts as one"
  );

  assert_eq!(
    options.clone().with_downloads(Some(MAX_DOWNLOADS + 9)).downloads,
    MAX_DOWNLOADS,
    "more than the cap counts as the cap"
  );

  assert_eq!(
    options.with_downloads(Some(2)).with_downloads(None).downloads,
    MAX_DOWNLOADS
  );
}

#[test]
fn default_jobs_is_unchanged() {
  // What it was before downloads shared the budget: the cores, capped by half the memory at one budget per job.
  let cores = cores();
  let by_memory = total_memory().map_or(usize::MAX, |bytes| {
    usize::try_from(bytes / 2 / JOB_MEMORY).unwrap_or(usize::MAX)
  });

  assert_eq!(default_jobs(), cores.min(by_memory).max(1));
  assert_eq!(jobs_cap(total_memory(), cores, 0), default_jobs());
}

#[test]
fn buffers_lower_the_jobs_cap() {
  // Ten jobs' worth of memory, given to jobs as one half; the buffers of streams come out of that half.
  let memory = Some(2 * 10 * JOB_MEMORY);

  assert_eq!(STREAM_BYTES, 4 << 20, "four buffers of a mebibyte per stream");
  assert_eq!(jobs_cap(memory, 64, 0), 10);
  assert_eq!(jobs_cap(memory, 64, 1), 9, "one stream's buffers cost a job");
  assert_eq!(jobs_cap(memory, 64, MAX_DOWNLOADS), 9);
  assert_eq!(jobs_cap(memory, 4, MAX_DOWNLOADS), 4, "the cores still cap it");
  assert_eq!(
    jobs_cap(Some(STREAM_BYTES), 64, MAX_DOWNLOADS),
    1,
    "never less than one"
  );
  assert_eq!(jobs_cap(None, 3, MAX_DOWNLOADS), 3, "unknown memory caps nothing");
}
