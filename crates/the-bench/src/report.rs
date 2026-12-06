//! The report of one run: saved in the store, linked to the run before it, and compared with it.
//!
//! A [`Report`] is one store artifact of kind [`KIND`] holding [`REPORT_FILE`]. Every run is a new artifact: its
//! recipe carries the machine, the suite and the time of the run. The pin [`HISTORY`] always names the newest report,
//! and each report takes the one that pin named before as an input. So the reports form one chain, and garbage
//! collection keeps the whole history while the pin stands. The pin [`PIN`] names the newest report too, by
//! convention; other tools move it as well, so the chain is never read from it.
//!
//! [`baseline`] walks that chain for the newest report a run can be compared with: the same suite, the same hardware
//! and the same build profile. [`compare`] then gives one [`Delta`] per benchmark both reports hold.
//!
//! ```
//! use the::store::Store;
//! use the_bench::{Home, Options, Report, Suite};
//!
//! # let tmp = the::store::workspace_res()?.ok_or("doctests run inside the workspace")?.join("tmp");
//! # std::fs::create_dir_all(&tmp)?;
//! # let root = tempfile::tempdir_in(tmp)?;
//! let store = Store::open(root.path())?; // `root` is a temporary folder
//! let home = Home::in_store(store.clone());
//!
//! let suite = |suite: &mut Suite| suite.bench("sum", |b| b.iter(|| (0..100_u64).sum::<u64>()));
//! let mut report = the_bench::run_in(&home, "demo", suite, &Options::quick())?.report;
//!
//! let saved = report.save(&store)?;
//! assert_eq!(store.pinned(the_bench::PIN)?, Some(saved.key));
//! assert_eq!(Report::load(&store, &saved.key)?, Some(report));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use the::store::{Determinism, Key, Recipe, Store};

use crate::alloc::Heap;
use crate::error::{BenchError, io};
use crate::machine::Machine;
use crate::options::Options;
use crate::suite::Measurement;

/// The report format this build writes, recorded in [`Report::format`]; a report in another format is not read.
pub const FORMAT: u32 = 1;

/// The kind of a report artifact.
pub const KIND: &str = "bench.report";

/// The pin that names the newest report of any suite.
pub const PIN: &str = "bench-latest";

// Its own pin, because other tools save reports under `bench-latest` without linking them to the one before; read
// from that pin, one such report would end the chain and leave the rest of the history to garbage collection.
/// The pin at the head of the chain of reports: moved by this crate alone.
pub const HISTORY: &str = "bench-history";

// Under `tmp/`, whose sweep removes a file only once it is a day old; the lock touches it every time it is taken.
/// The file, under the store's `tmp/`, whose lock makes saving a report one step for every process sharing a store.
const SAVE_LOCK: &str = "bench-report.lock";

/// The one file of a report artifact.
pub const REPORT_FILE: &str = "report.json";

/// How far back [`baseline`] follows the chain of reports.
const MAX_LINKS: usize = 256;

/// A change in median time smaller than this is never called faster or slower: 3 %.
const NOISE_FLOOR: f64 = 0.03;

// One sample says nothing of how much one run differs from the next, so a single run is never judged.
/// The fewest samples each side of a comparison needs before a change in time gets a verdict.
const MIN_JUDGED_SAMPLES: usize = 3;

/// One run of one suite: what was measured, on what, when and how.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
  /// The report format, [`FORMAT`].
  pub format: u32,
  /// Where and how it was measured.
  pub machine: Machine,
  /// When it was measured, in milliseconds since the Unix epoch.
  pub measured_unix_ms: u64,
  /// The suite: `store`, `formats`, ...
  pub suite: String,
  /// How the run behaved: its filter and its flags.
  pub options: Options,
  /// One measurement per benchmark, in the order they ran.
  pub measurements: Vec<Measurement>,
  /// The report [`HISTORY`] named before this one was saved, whatever its suite or machine: the link that keeps the
  /// whole history reachable from the pin. `None` until saved, and for the first report of a store.
  pub previous: Option<Key>,
}

/// Where a saved report is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Saved {
  /// The report artifact's key.
  pub key: Key,
  /// The path of its `report.json` in the store.
  pub path: PathBuf,
}

impl Report {
  /// Saves the report as a new artifact of `store`, linked to the report [`HISTORY`] named, and moves both
  /// [`HISTORY`] and [`PIN`] to it.
  ///
  /// Reading the pin, publishing and moving the pins happen under a file lock, so two processes saving into one
  /// store each link to the other's report instead of to the same one.
  ///
  /// # Errors
  ///
  /// [`BenchError::Store`] if a pin cannot be read or moved or the artifact cannot be published,
  /// [`BenchError::Io`] if the lock cannot be taken, and [`BenchError::Json`] if the report cannot be written as
  /// JSON.
  pub fn save(&mut self, store: &Store) -> Result<Saved, BenchError> {
    let _lock = save_lock(store)?;

    self.previous = store.pinned(HISTORY)?;

    let params = serde_json::json!({
      "machine": self.machine.id(),
      "suite": self.suite,
      "measured_unix_ms": self.measured_unix_ms,
    });

    let recipe = Recipe::new(KIND, the::store::producer!("the-bench/report", 1)).params(&params)?;

    // As an input, the earlier report stays reachable from the pin: garbage collection follows inputs.
    let recipe = match self.previous {
      Some(previous) => recipe.input(previous),
      None => recipe,
    };

    let text = serde_json::to_vec_pretty(self)?;

    // A measurement is not reproducible, so the first publication of this recipe is the report.
    let (artifact, _) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
      std::fs::write(dir.join(REPORT_FILE), &text)?;

      Ok(())
    })?;

    store.pin(HISTORY, &artifact.key())?;
    store.pin(PIN, &artifact.key())?;

    Ok(Saved {
      key: artifact.key(),
      path: artifact.path(REPORT_FILE)?,
    })
  }

  /// Reads the report saved under `key`, verified by the store.
  ///
  /// `None` when the store does not hold `key`, or holds something there that is not a report in this format (the
  /// chain may reach reports written by other tools or later versions).
  ///
  /// # Errors
  ///
  /// [`BenchError::Store`] if the store cannot be read.
  pub fn load(store: &Store, key: &Key) -> Result<Option<Self>, BenchError> {
    let Some(artifact) = store.get(key)? else {
      return Ok(None);
    };

    if artifact.manifest.recipe.kind != KIND {
      return Ok(None);
    }

    let Ok(text) = std::fs::read(artifact.path(REPORT_FILE)?) else {
      return Ok(None);
    };

    let report = serde_json::from_slice::<Self>(&text).ok();

    Ok(report.filter(|report| report.format == FORMAT))
  }
}

/// What a run is compared with.
#[derive(Clone, Debug, PartialEq)]
pub enum Baseline {
  /// The newest saved report of the same suite, hardware and build profile.
  Found {
    /// Its key.
    key: Key,
    /// The report.
    report: Box<Report>,
  },
  /// Nothing to compare with.
  Missing {
    /// Why, as the end of the sentence "not compared: ...".
    why: String,
  },
}

/// Finds what a full run of `suite` on `machine` is compared with: the newest report in the chain from [`HISTORY`]
/// with the same suite, hardware and build profile that ran every benchmark.
///
/// See [`baseline_for`] for a run that named a filter.
///
/// # Errors
///
/// [`BenchError::Store`] if the pin or the store cannot be read.
pub fn baseline(store: &Store, machine: &Machine, suite: &str) -> Result<Baseline, BenchError> {
  baseline_for(store, machine, suite, &[])
}

/// Finds what a run of `suite` on `machine` that kept the benchmarks matching `filters` is compared with: the newest
/// report in the chain from [`HISTORY`] with the same suite, hardware and build profile that ran every benchmark or
/// ran the same `filters`.
///
/// A report of a filtered run holds only some benchmarks, so it is not a baseline for a run of others: every row it
/// lacks would show no comparison, and the full report behind it would be passed over.
///
/// The walk follows at most 256 links and ends early at a key the store does not hold or cannot read as a report.
///
/// # Errors
///
/// [`BenchError::Store`] if the pin or the store cannot be read.
pub fn baseline_for(store: &Store, machine: &Machine, suite: &str, filters: &[String]) -> Result<Baseline, BenchError> {
  let mut next = store.pinned(HISTORY)?;
  let mut mismatch = None;
  let mut partial = false;

  for _ in 0..MAX_LINKS {
    let Some(key) = next else { break };

    let Some(report) = Report::load(store, &key)? else {
      break;
    };

    if report.suite == suite {
      if !report.options.filters.is_empty() && report.options.filters != filters {
        partial = true;
      } else {
        match machine.differs_from(&report.machine) {
          None => {
            return Ok(Baseline::Found {
              key,
              report: Box::new(report),
            });
          }
          // Only the newest report that does not compare is worth explaining.
          Some(why) => {
            mismatch.get_or_insert(why);
          }
        }
      }
    }

    next = report.previous;
  }

  let why = match mismatch {
    Some(why) => format!("the last {suite} report does not compare: {why}"),
    None if partial => format!("the earlier {suite} reports ran only some benchmarks, not these"),
    None => format!("there is no earlier {suite} report"),
  };

  Ok(Baseline::Missing { why })
}

/// How a benchmark's median time moved against the previous report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
  /// The change is within noise.
  Same,
  /// The median time fell by more than noise.
  Faster,
  /// The median time rose by more than noise.
  Slower,
  /// One side has too few samples to tell a change from noise: a single run, as of a process benchmark.
  NotJudged,
}

/// One benchmark against the same benchmark in the previous report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Delta {
  /// The benchmark.
  pub name: String,
  /// The change in median time as a fraction of the previous median: `-0.12` is 12 % faster.
  pub change: f64,
  /// The change below which the verdict is [`Verdict::Same`], as a fraction.
  pub noise: f64,
  /// Faster, slower or the same.
  pub verdict: Verdict,
  /// Peak heap now minus peak heap before, in bytes, or 0 when the change is within the figure's own variation;
  /// `None` unless both reports have the figure.
  pub peak_bytes: Option<i64>,
  /// Allocations now minus allocations before, or 0 when the change is within the figure's own variation; `None`
  /// unless both reports have the figure.
  pub allocations: Option<i64>,
  /// Counted operations now minus before, or 0 when the change is within the two counts' own ranges; `None` unless
  /// both reports count the same unit.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ops: Option<i64>,
}

// Noise is the larger of a fixed floor and twice the two runs' own spread. Times within it are not told apart, so a
// noisy benchmark needs a larger change before it is called faster or slower. Heap figures are counts: exact for a
// body on one thread, so any change is real, but moving with thread timing for a body on several. So a heap change
// counts only beyond the range the two reports' counted runs spread over.
/// Compares every benchmark that both reports hold, in `current`'s order.
///
/// The verdict is [`Verdict::Same`] when the change in median time is within noise:
/// `max(3 %, 2 * (mad_previous + mad_current) / median_previous)`, and [`Verdict::NotJudged`] when either side has
/// fewer than three samples. A heap change is reported when it is larger than the two figures' ranges together.
#[must_use]
pub fn compare(previous: &Report, current: &Report) -> Vec<Delta> {
  let before: HashMap<&str, &Measurement> = previous
    .measurements
    .iter()
    .map(|measurement| (measurement.name.as_str(), measurement))
    .collect();

  current
    .measurements
    .iter()
    .filter_map(|now| delta(before.get(now.name.as_str())?, now))
    .collect()
}

/// `now` against `before`; `None` when the earlier median is not a positive time.
fn delta(before: &Measurement, now: &Measurement) -> Option<Delta> {
  let median = before.time.median_ns;

  if median.is_nan() || median <= 0.0 {
    return None;
  }

  let change = (now.time.median_ns - median) / median;
  let noise = NOISE_FLOOR.max(2.0 * (before.time.mad_ns + now.time.mad_ns) / median);

  let verdict = if before.time.samples.min(now.time.samples) < MIN_JUDGED_SAMPLES {
    Verdict::NotJudged
  } else if change.abs() <= noise {
    Verdict::Same
  } else if change < 0.0 {
    Verdict::Faster
  } else {
    Verdict::Slower
  };

  let heaps = before.heap.zip(now.heap);
  let range = range_sum(before, now);

  Some(Delta {
    name: now.name.clone(),
    change,
    noise,
    verdict,
    peak_bytes: heaps.map(|(was, is)| beyond(difference(is.peak_bytes, was.peak_bytes), range.peak_bytes)),
    allocations: heaps.map(|(was, is)| beyond(difference(is.allocations, was.allocations), range.allocations)),
    ops: ops_change(before, now),
  })
}

/// The two measurements' heap ranges added up, figure by figure; a missing range counts as none.
fn range_sum(before: &Measurement, now: &Measurement) -> Heap {
  let (was, is) = (
    before.heap_range.unwrap_or_default(),
    now.heap_range.unwrap_or_default(),
  );

  Heap {
    peak_bytes: was.peak_bytes.saturating_add(is.peak_bytes),
    allocations: was.allocations.saturating_add(is.allocations),
    allocated_bytes: was.allocated_bytes.saturating_add(is.allocated_bytes),
  }
}

/// The change in counted operations, when both measurements count the same unit; 0 within the two ranges added up.
fn ops_change(before: &Measurement, now: &Measurement) -> Option<i64> {
  let (was, is) = (before.ops.as_ref()?, now.ops.as_ref()?);

  (was.what == is.what).then(|| beyond(difference(is.count, was.count), was.range.saturating_add(is.range)))
}

/// `change` when it is larger than `range`, else 0.
fn beyond(change: i64, range: u64) -> i64 {
  if change.unsigned_abs() > range { change } else { 0 }
}

/// Holds the lock that makes saving a report one step; released when dropped.
///
/// # Errors
///
/// [`BenchError::Io`] if the lock file cannot be opened, touched or locked.
fn save_lock(store: &Store) -> Result<std::fs::File, BenchError> {
  let dir = store.root().join("tmp");
  let path = dir.join(SAVE_LOCK);

  std::fs::create_dir_all(&dir).map_err(io(&dir))?;

  let file = std::fs::OpenOptions::new()
    .create(true)
    .truncate(false)
    .write(true)
    .open(&path)
    .map_err(io(&path))?;

  file.lock().map_err(io(&path))?;

  // A file in use stays young, so the sweep of `tmp/` never takes it from under a saver.
  file.set_modified(std::time::SystemTime::now()).map_err(io(&path))?;

  Ok(file)
}

/// `now - before` as a signed number, saturating at the ends of `i64`.
fn difference(now: u64, before: u64) -> i64 {
  let size = i64::try_from(now.abs_diff(before)).unwrap_or(i64::MAX);

  if now >= before { size } else { -size }
}

#[cfg(test)]
mod tests;
