//! `testguard run`: build, discover, skip what is cached, schedule under the memory budget, measure, judge, report.
//! Each binary that passes is cached the moment it ends, and a binary past its time limit is killed by name.
//! Examples are built once and run as jobs of the same scheduler.

mod build;
mod examples;
mod job;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use rayon::prelude::*;

use crate::budgets::{Budget, Budgets, MIB, Os, Verdict, judge};
use crate::cache::{self, Cache};
use crate::discover::TestBinary;
use crate::error::{GuardError, io_at};
use crate::examples::Example;
use crate::fsio::write_atomic;
use crate::memory::usable_memory;
use crate::report::{Entry, Outcome, Report, Work};
use crate::schedule::{Item, Scheduler};

/// Everything `testguard run` is told.
#[derive(Clone, Debug)]
pub struct Options {
  /// The budgets file; read, and rewritten with `update_budgets`.
  pub budgets: PathBuf,
  /// The result cache folder; no cache when `None`.
  pub cache: Option<PathBuf>,
  /// The fraction of usable memory the running binaries' budgets may add up to.
  pub memory_fraction: f64,
  /// One thread count for every binary, overriding budgets and the fair share; 0 leaves the count unpinned, so each
  /// binary uses every core.
  pub threads: Option<usize>,
  /// One kill limit, in seconds, for every binary, replacing the one derived from its time budget.
  pub timeout_secs: Option<u64>,
  /// Fail before running anything when a discovered binary, bench target or example has no budget entry of its own.
  pub require_budgets: bool,
  /// Where to write the JSON report.
  pub report: Option<PathBuf>,
  /// Rewrite the budgets from this run's measurements.
  pub update_budgets: bool,
  /// The folder whose git-tracked files go into the cache key.
  pub root: PathBuf,
  /// The `cargo test` arguments, then optionally `--` and the arguments for each test binary.
  pub cargo_arguments: Vec<String>,
  /// The examples to run beside the test binaries, each from the workspace root `root` with its own arguments.
  pub examples: Vec<Example>,
}

/// One program to run, before its budget, threads and cache key are known.
struct Run {
  /// What the report calls it: the budget key, with `#2`, `#3` for a repeated example.
  key: String,
  /// The key its budget is filed under.
  budget_key: String,
  /// The executable.
  program: PathBuf,
  /// Its package, for `CARGO_PKG_NAME`.
  package: String,
  /// Its package's folder, for `CARGO_MANIFEST_DIR`.
  manifest_dir: PathBuf,
  /// The working directory.
  directory: PathBuf,
  /// Its arguments.
  arguments: Vec<String>,
  /// Whether it is a test harness: it pins libtest's threads and may be cached, which an example never is.
  libtest: bool,
}

impl Run {
  /// The run of a test binary: from its package's folder, with the arguments after the inner `--`.
  fn of_test(binary: TestBinary, arguments: &[String]) -> Self {
    Self {
      key: binary.key(),
      budget_key: binary.key(),
      directory: binary.manifest_dir.clone(),
      program: binary.executable,
      package: binary.package,
      manifest_dir: binary.manifest_dir,
      arguments: arguments.to_vec(),
      libtest: true,
    }
  }
}

/// One program to run, with what the run needs to know about it.
struct Job {
  /// The program.
  run: Run,
  /// Its budget.
  budget: Budget,
  /// The threads it runs with; 0 is unpinned.
  threads: usize,
  /// Whether its budget was measured on this operating system.
  calibrated: bool,
  /// How long it may run before it is killed.
  limit: Duration,
  /// Its cache key, when there is a cache.
  cache_key: Option<String>,
}

/// The most binaries to run at once and the threads each gets on a machine with `cores` cores.
///
/// Half the cores at most (rounded up), and every binary gets at least two threads, since one thread would serialize
/// libtest; the threads share the cores out evenly, so none sit idle on a small runner.
fn plan_threads(cores: usize) -> (usize, usize) {
  let cores = cores.max(1);

  let max_running = cores.div_ceil(2);
  let fair_share = if cores == 1 {
    1
  } else {
    cores.div_ceil(max_running).max(2)
  };

  (max_running, fair_share)
}

/// Runs the guard; `guard` is this program's own path, which the binaries are measured through.
///
/// # Errors
///
/// A [`GuardError`] if cargo fails to build, a file cannot be read or written, an example was asked for that the build
/// did not make, or (with `require_budgets`) a binary or example has no budget entry. A test that fails, times out or
/// goes over budget is not an error: it is in the returned [`Report`].
pub fn run(options: &Options, guard: &Path) -> Result<Report, GuardError> {
  let mut budgets = Budgets::load(&options.budgets)?;
  let work = Cell::new(Work::default());

  let build::Built { runs, programs, tree } = build::build(options, &budgets, &work)?;

  let cores = thread::available_parallelism().map_or(1, usize::from);
  let (max_running, fair_share) = plan_threads(cores);

  let memory_bytes = usable_memory();
  let capacity = fraction_of(memory_bytes, options.memory_fraction);

  let cache = tree.and_then(|tree| open_cache(options, &programs, tree));

  let os = Os::current();
  let jobs = plan_jobs(runs, &budgets, os, options, fair_share, cache.as_ref())?;

  let mut entries = Vec::new();
  let mut waiting = Vec::new();

  for (index, job) in jobs.iter().enumerate() {
    if let (Some(cache), Some(key)) = (&cache, &job.cache_key)
      && cache.store.contains(key)
    {
      eprintln!("cached: {}", job.run.key);
      entries.push(entry(job, Outcome::Cached, Verdict::Within, 0.0, 0));
    } else {
      waiting.push(Item {
        index,
        memory: job.budget.rss_mib.saturating_mul(MIB),
        wall_secs: job.budget.wall_secs,
      });
    }
  }

  let assemble = |entries: &[Entry]| report_of(entries, memory_bytes, max_running, options, work.get());

  // The largest measurement of each budget key: an example run twice is filed once, under the larger.
  let mut measured_peaks: BTreeMap<String, (u64, f64)> = BTreeMap::new();

  // Each binary is judged, cached and written to the partial report the moment it ends, so a job that is cancelled or
  // timed out later still keeps what finished.
  let on_finished = |index: usize, result: job::JobResult| -> Result<(), GuardError> {
    let job = &jobs[index];
    let measured = result.measured;
    let verdict = judge(measured.max_rss_bytes, measured.wall_secs, job.budget, job.calibrated);

    let outcome = if result.timed_out {
      Outcome::TimedOut
    } else if measured.success() {
      Outcome::Passed
    } else {
      Outcome::Failed
    };

    if outcome == Outcome::Passed {
      if options.update_budgets {
        let peak = measured_peaks.entry(job.run.budget_key.clone()).or_default();

        peak.0 = peak.0.max(measured.max_rss_bytes);
        peak.1 = peak.1.max(measured.wall_secs);
      }

      if let (Some(cache), Some(key)) = (&cache, &job.cache_key)
        && verdict != Verdict::OverMemory
      {
        cache.store.store(key, &job.run.key)?;
      }
    }

    entries.push(entry(job, outcome, verdict, measured.wall_secs, measured.max_rss_bytes));

    if let Some(path) = &options.report {
      assemble(&entries).write_json(path)?;
    }

    Ok(())
  };

  execute_all(&jobs, waiting, capacity, max_running, guard, &work, on_finished)?;

  if options.update_budgets {
    for (key, (rss_bytes, wall_secs)) in &measured_peaks {
      budgets.record(key, *rss_bytes, *wall_secs, os);
    }

    write_budgets(&options.budgets, &budgets)?;
  }

  let report = assemble(&entries);

  if let Some(path) = &options.report {
    report.write_json(path)?;
  }

  Ok(report)
}

/// The report of `entries`, sorted by key.
fn report_of(entries: &[Entry], memory_bytes: u64, max_running: usize, options: &Options, work: Work) -> Report {
  let mut sorted = entries.to_vec();

  sorted.sort_by(|a, b| a.key.cmp(&b.key));

  Report {
    memory_bytes,
    memory_fraction: options.memory_fraction,
    max_running,
    update_budgets: options.update_budgets,
    entries: sorted,
    work,
  }
}

/// One [`Job`] per run: its budget, threads, kill limit and cache key.
fn plan_jobs(
  runs: Vec<Run>,
  budgets: &Budgets,
  os: Os,
  options: &Options,
  fair_share: usize,
  cache: Option<&RunCache>,
) -> Result<Vec<Job>, GuardError> {
  // Each key reads one executable; the reads run in parallel and come back in the order of the runs. An example is
  // never cached.
  let keys: Vec<Option<String>> = match cache {
    Some(cache) => runs
      .par_iter()
      .map(|run| {
        if run.libtest {
          cache.key_for(&run.program, &run.arguments)
        } else {
          Ok(None)
        }
      })
      .collect::<Result<_, _>>()?,
    None => vec![None; runs.len()],
  };

  let mut jobs = Vec::new();

  for (run, cache_key) in runs.into_iter().zip(keys) {
    let resolved = budgets.resolve(&run.budget_key, os);
    let budget = resolved.budget;
    let threads = options.threads.or(budget.threads).unwrap_or(fair_share);
    let limit = options
      .timeout_secs
      .map_or_else(|| job::kill_limit(budget.wall_secs), Duration::from_secs);

    jobs.push(Job {
      run,
      budget,
      threads,
      calibrated: resolved.calibrated,
      limit,
      cache_key,
    });
  }

  Ok(jobs)
}

/// Runs the waiting jobs under the scheduler, calling `on_finished` with each one's job index and result as it ends.
fn execute_all(
  jobs: &[Job],
  waiting: Vec<Item>,
  capacity: u64,
  max_running: usize,
  guard: &Path,
  work: &Cell<Work>,
  mut on_finished: impl FnMut(usize, job::JobResult) -> Result<(), GuardError>,
) -> Result<(), GuardError> {
  let mut scheduler = Scheduler::new(waiting, capacity, max_running);

  let (sender, receiver) = mpsc::channel();

  thread::scope(|scope| -> Result<(), GuardError> {
    loop {
      while let Some(item) = scheduler.start() {
        let sender = sender.clone();
        let job = &jobs[item.index];

        eprintln!("start: {} (killed after {} s)", job.run.key, job.limit.as_secs());

        if !job.run.libtest {
          let mut counted = work.get();

          counted.examples += 1;
          work.set(counted);
        }

        scope.spawn(move || {
          let launch = job::Launch {
            key: &job.run.key,
            program: &job.run.program,
            arguments: &job.run.arguments,
            directory: &job.run.directory,
            manifest_dir: &job.run.manifest_dir,
            package: &job.run.package,
            threads: job.threads,
            libtest: job.run.libtest,
          };

          let result = job::execute(guard, &launch, job.limit);

          // The receiver outlives every thread of this scope.
          drop(sender.send((item, result)));
        });
      }

      if scheduler.running() == 0 {
        return Ok(());
      }

      let Ok((item, result)) = receiver.recv() else {
        return Ok(());
      };

      scheduler.finish(item);

      announce(&jobs[item.index], &result);
      on_finished(item.index, result)?;
    }
  })
}

/// Prints one line for a finished job, and its whole output when it failed.
fn announce(job: &Job, result: &job::JobResult) {
  let measured = &result.measured;

  if measured.success() {
    eprintln!(
      "ok: {} in {:.1} s, peak {:.0} MiB",
      job.run.key,
      measured.wall_secs,
      mib(measured.max_rss_bytes)
    );
  } else {
    eprintln!(
      "{}: {} ({:?}, signal {:?})",
      if result.timed_out { "TIMEOUT" } else { "FAILED" },
      job.run.key,
      measured.exit_code,
      measured.signal
    );
    eprintln!("{}", result.output);
  }
}

/// The entry of a finished or skipped job.
fn entry(job: &Job, outcome: Outcome, verdict: Verdict, wall_secs: f64, max_rss_bytes: u64) -> Entry {
  Entry {
    key: job.run.key.clone(),
    outcome,
    verdict,
    wall_secs,
    max_rss_bytes,
    budget_rss_mib: job.budget.rss_mib,
    budget_wall_secs: job.budget.wall_secs,
    threads: job.threads,
    calibrated: job.calibrated,
  }
}

/// Writes the budgets file, creating its folder.
fn write_budgets(path: &Path, budgets: &Budgets) -> Result<(), GuardError> {
  if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
    std::fs::create_dir_all(parent).map_err(io_at(parent.display()))?;
  }

  let text = budgets.render().map_err(|message| GuardError::Budgets {
    path: path.display().to_string(),
    message,
  })?;

  write_atomic(path, text)
}

/// The cache and the digests of the tracked tree (already computed as `tree`) and of the programs the builds made;
/// `None` (with a note) if there is no cache, no repository, or a program cannot be read.
fn open_cache(options: &Options, programs: &[PathBuf], tree: Result<blake3::Hash, GuardError>) -> Option<RunCache> {
  let dir = options.cache.as_ref()?;

  let opened = Cache::open(dir).and_then(|store| {
    let tree = cache::with_dotenv(&options.root, &tree?);
    let programs = cache::programs_digest(programs)?;

    Ok(RunCache { store, tree, programs })
  });

  match opened {
    Ok(cache) => Some(cache),
    Err(error) => {
      eprintln!("warning: the result cache is off: {error}");

      None
    }
  }
}

/// An open cache with the digest of the tree it keys on.
struct RunCache {
  /// The entries.
  store: Cache,
  /// Digest of the tracked tree.
  tree: blake3::Hash,
  /// Digest of the executables the build made that are not test harnesses.
  programs: blake3::Hash,
}

impl RunCache {
  /// The key of the test binary at `executable` run with `arguments` in this process's environment; `None` when the
  /// run reads data no key covers, so it is never cached.
  fn key_for(&self, executable: &Path, arguments: &[String]) -> Result<Option<String>, GuardError> {
    if cache::reads_untracked_data(arguments) {
      return Ok(None);
    }

    let environment = cache::relevant_environment(std::env::vars());

    cache::key(executable, &self.programs, arguments, &environment, &self.tree).map(Some)
  }
}

/// `fraction` of `bytes`, clamped to `0..=bytes`.
#[expect(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  clippy::cast_sign_loss,
  reason = "a memory size scaled by a clamped fraction: precision beyond a few bytes is irrelevant"
)]
fn fraction_of(bytes: u64, fraction: f64) -> u64 {
  (bytes as f64 * fraction.clamp(0.0, 1.0)) as u64
}

/// Bytes as MiB, for display.
#[expect(clippy::cast_precision_loss, reason = "a figure for display")]
fn mib(bytes: u64) -> f64 {
  bytes as f64 / MIB as f64
}

#[cfg(test)]
mod tests;
