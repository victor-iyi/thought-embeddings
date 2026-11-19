//! `the runs prune`: forgets the runs a filter names, removes stale live folders, and with `local` the old tuning
//! folders and partial downloads; then says what a collection would free. Without `apply` it only reports.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use rayon::prelude::*;
use serde::Serialize;
use the_store::{GcOptions, GcReport, Key, Store};

use super::{of_run, remove_live};
use crate::artifacts::RUN_KIND;
use crate::error::{RunsError, io};
use crate::list::{self, State};
use crate::live::{self, AREA};

/// How old a live folder whose run is finished or unknown must be before it is removed.
pub const STALE_AFTER: Duration = Duration::from_hours(7 * 24);

/// How old a tuning folder no device of this machine reports must be before it is removed.
pub const TUNING_AFTER: Duration = Duration::from_hours(30 * 24);

/// How old a partial download must be before it is removed.
pub const DOWNLOADS_AFTER: Duration = Duration::from_hours(7 * 24);

// The store names every local area; these are the two `prune` empties, under the names this module has always
// exported.
pub use the_store::areas::{COMPUTE, DOWNLOADS};

/// What `prune` looks at.
#[derive(Clone, Debug)]
pub struct PruneOptions {
  /// Forget scratch runs.
  pub scratch: bool,
  /// Forget failed runs.
  pub failed: bool,
  /// Forget only the runs named above whose last update is older than this.
  pub older_than: Option<Duration>,
  /// The tuning fingerprints of this machine's devices: `Some` also prunes the local areas (`--local`).
  pub local: Option<Vec<String>>,
  /// Change pins and remove folders; otherwise only report.
  pub apply: bool,
  /// The clock ages are measured against.
  pub now: SystemTime,
}

impl Default for PruneOptions {
  fn default() -> Self {
    Self {
      scratch: false,
      failed: false,
      older_than: None,
      local: None,
      apply: false,
      now: SystemTime::now(),
    }
  }
}

/// A run `prune` names, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Pruned {
  /// The run.
  pub run: Key,
  /// Its name.
  pub name: String,
  /// Its state.
  pub state: State,
  /// The pins it holds (cleared, when applied).
  pub pins: Vec<String>,
  /// Whether it has a live folder (removed, when applied).
  pub live: bool,
}

/// What `prune` found, and did when applied.
#[derive(Clone, Debug, Serialize)]
pub struct PruneReport {
  /// The runs the filters name.
  pub runs: Vec<Pruned>,
  /// Live folders whose lock is free and whose run is finished or unknown, older than [`STALE_AFTER`].
  pub stale: Vec<PathBuf>,
  /// Tuning folders no current fingerprint names, older than [`TUNING_AFTER`].
  pub tuning: Vec<PathBuf>,
  /// Partial downloads older than [`DOWNLOADS_AFTER`].
  pub downloads: Vec<PathBuf>,
  /// The bytes each local area holds, before any removal.
  pub areas: BTreeMap<String, u64>,
  /// What a collection would free once the pins have changed; `None` when nothing was applied.
  pub collectable: Option<GcReport>,
  /// Whether anything was changed.
  pub applied: bool,
}

/// `the runs prune`: names the runs `options` select, the stale live folders and, with `options.local`, the old
/// local folders; with `options.apply` forgets those runs (pins and live folder), removes those folders and reports
/// what a collection would then free. A live run is never named. No artifact is deleted.
///
/// A run is named when it is scratch (`scratch`) or failed (`failed`), and older than `older_than` when that is
/// given. With neither `scratch` nor `failed`, no run is named.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] when a folder cannot be listed or removed.
pub fn prune(store: &Store, options: &PruneOptions) -> Result<PruneReport, RunsError> {
  let areas = store.status()?.local;
  let runs = named_runs(store, options)?;
  let stale = stale_folders(store, options.now)?;

  let (tuning, downloads) = match &options.local {
    Some(fingerprints) => (
      old_tuning(store, fingerprints, options.now)?,
      old_downloads(store, options.now)?,
    ),
    None => (Vec::new(), Vec::new()),
  };

  if !options.apply {
    return Ok(PruneReport {
      runs,
      stale,
      tuning,
      downloads,
      areas,
      collectable: None,
      applied: false,
    });
  }

  // One run after another: forgetting clears pins, and the first failure stops before more runs are forgotten. A run
  // whose lock is held now (it started after the listing, or holds it while its status says failed) is left alone and
  // left out of the report.
  let mut forgotten = Vec::with_capacity(runs.len());

  for run in runs {
    match super::forget(store, &run.run) {
      Ok(forgot) => {
        tracing::info!(run = %run.run, pins = forgot.pins.len(), live = forgot.live, "forgot a run");
        forgotten.push(run);
      }
      Err(RunsError::LiveRun { run }) => tracing::info!(%run, "a run named for pruning is live; left alone"),
      Err(error) => return Err(error),
    }
  }

  let runs = forgotten;

  // Folders are removed on the caller's pool, each on its own; the first failure in listing order is the one reported.
  let removed: Vec<_> = stale.par_iter().map(|path| remove_stale(store, path)).collect();
  removed.into_iter().collect::<Result<(), _>>()?;

  let removed: Vec<_> = tuning.par_iter().chain(&downloads).map(|path| remove(path)).collect();
  removed.into_iter().collect::<Result<(), _>>()?;

  let collectable = store.gc(GcOptions::default())?;

  Ok(PruneReport {
    runs,
    stale,
    tuning,
    downloads,
    areas,
    collectable: Some(collectable),
    applied: true,
  })
}

/// Removes the stale live folder `path`: through the run's lock when its name is a run's key, else as a plain folder.
///
/// # Errors
///
/// The errors of [`remove_live`] but [`RunsError::LiveRun`] (a folder that came alive is left alone), and
/// [`RunsError::Io`] when a plain folder cannot be removed.
fn remove_stale(store: &Store, path: &Path) -> Result<(), RunsError> {
  let run = path
    .file_name()
    .and_then(|name| name.to_str())
    .and_then(|name| name.parse::<Key>().ok());

  // A run's folder goes with its lock in hand, so a trainer that started since the listing keeps it.
  match run {
    Some(run) => match remove_live(store, &run) {
      Ok(_) => Ok(()),
      Err(RunsError::LiveRun { run }) => {
        tracing::info!(%run, "a stale live folder came alive; left alone");

        Ok(())
      }
      Err(error) => Err(error),
    },
    None => remove(path),
  }
}

/// The runs the filters of `options` name; never a live one.
///
/// # Errors
///
/// The errors of [`list::list`].
fn named_runs(store: &Store, options: &PruneOptions) -> Result<Vec<Pruned>, RunsError> {
  if !options.scratch && !options.failed {
    return Ok(Vec::new());
  }

  let now = unix_ms(options.now);
  let mut named = Vec::new();

  for summary in list::list(store)? {
    let chosen = (options.scratch && summary.scratch) || (options.failed && summary.state == State::Failed);
    let old = options.older_than.is_none_or(|age| {
      now.saturating_sub(summary.updated_unix_ms) >= u64::try_from(age.as_millis()).unwrap_or(u64::MAX)
    });
    let live = matches!(
      summary.state,
      State::Preparing | State::Running | State::Paused | State::Finishing
    );

    if !chosen || !old || live {
      continue;
    }

    named.push(Pruned {
      run: summary.key,
      pins: of_run(store, &summary.key)?.into_iter().map(|(name, _)| name).collect(),
      live: live::folder(store, &summary.key)?.exists(),
      name: summary.name,
      state: summary.state,
    });
  }

  Ok(named)
}

/// Live folders whose lock is free and whose run is finished or unknown, older than [`STALE_AFTER`].
///
/// # Errors
///
/// [`RunsError::Io`] when the live area cannot be listed, and the store's errors.
fn stale_folders(store: &Store, now: SystemTime) -> Result<Vec<PathBuf>, RunsError> {
  let area = store.local(AREA)?;
  let local = store.without_tier();
  let mut stale = Vec::new();

  for (path, name) in entries(&area)? {
    let run: Option<Key> = name.parse().ok();

    let (finished, known, held, heartbeat) = match &run {
      Some(run) => {
        let observed = live::observe(store, run)?;
        let record = local
          .manifest(run)?
          .is_some_and(|manifest| manifest.recipe.kind == RUN_KIND);
        let status = observed.as_ref().and_then(|seen| seen.status.as_ref());

        (
          record || status.is_some_and(|status| status.state == State::Finished),
          !of_run(store, run)?.is_empty(),
          observed.as_ref().is_some_and(|seen| seen.live),
          status.map(|status| status.heartbeat),
        )
      }
      None => (false, false, false, None),
    };

    if held || (!finished && known) {
      continue;
    }

    // The heartbeat says when the run last lived; a folder with none is as old as its newest file.
    let last = match heartbeat {
      Some(heartbeat) => heartbeat,
      None => unix_ms(newest(&path)?),
    };

    if older(now, last, STALE_AFTER) {
      stale.push(path);
    }
  }

  Ok(stale)
}

/// Tuning folders under the `compute` area whose name no fingerprint in `fingerprints` equals, older than
/// [`TUNING_AFTER`].
///
/// # Errors
///
/// [`RunsError::Io`] when the area cannot be listed, and the store's errors.
fn old_tuning(store: &Store, fingerprints: &[String], now: SystemTime) -> Result<Vec<PathBuf>, RunsError> {
  let mut old = Vec::new();

  for (path, name) in entries(&store.local(COMPUTE)?)? {
    if fingerprints.contains(&name) {
      continue;
    }

    if older(now, unix_ms(newest(&path)?), TUNING_AFTER) {
      old.push(path);
    }
  }

  Ok(old)
}

/// Partial downloads under the `downloads` area older than [`DOWNLOADS_AFTER`].
///
/// # Errors
///
/// [`RunsError::Io`] when the area cannot be listed, and the store's errors.
fn old_downloads(store: &Store, now: SystemTime) -> Result<Vec<PathBuf>, RunsError> {
  let mut old = Vec::new();

  for (path, _) in entries(&store.local(DOWNLOADS)?)? {
    if older(now, unix_ms(newest(&path)?), DOWNLOADS_AFTER) {
      old.push(path);
    }
  }

  Ok(old)
}

/// The entries of `dir`, with their names, sorted by name.
///
/// # Errors
///
/// [`RunsError::Io`] when it cannot be listed.
fn entries(dir: &Path) -> Result<Vec<(PathBuf, String)>, RunsError> {
  let mut found = Vec::new();

  for entry in fs::read_dir(dir).map_err(io(dir))? {
    let entry = entry.map_err(io(dir))?;

    if let Ok(name) = entry.file_name().into_string() {
      found.push((entry.path(), name));
    }
  }

  found.sort();

  Ok(found)
}

/// The newest modification time of `path` and everything under it.
///
/// # Errors
///
/// [`RunsError::Io`] when something cannot be read.
fn newest(path: &Path) -> Result<SystemTime, RunsError> {
  let metadata = fs::symlink_metadata(path).map_err(io(path))?;
  let mut newest = metadata.modified().map_err(io(path))?;

  // Depth first, one folder at a time: a tuning folder or a download is a handful of files.
  if metadata.is_dir() {
    for (child, _) in entries(path)? {
      newest = newest.max(self::newest(&child)?);
    }
  }

  Ok(newest)
}

/// Removes a file or a folder; already gone counts as done.
///
/// # Errors
///
/// [`RunsError::Io`] when it exists and cannot be removed.
fn remove(path: &Path) -> Result<(), RunsError> {
  let removed = if path.is_dir() {
    fs::remove_dir_all(path)
  } else {
    fs::remove_file(path)
  };

  match removed {
    Ok(()) => Ok(()),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
    Err(source) => Err(RunsError::Io {
      path: path.to_path_buf(),
      source,
    }),
  }
}

/// Whether `then` (milliseconds since the Unix epoch) is at least `age` before `now`.
fn older(now: SystemTime, then: u64, age: Duration) -> bool {
  unix_ms(now).saturating_sub(then) >= u64::try_from(age.as_millis()).unwrap_or(u64::MAX)
}

/// Milliseconds since the Unix epoch; 0 for a time before it.
fn unix_ms(time: SystemTime) -> u64 {
  time
    .duration_since(SystemTime::UNIX_EPOCH)
    .map_or(0, |elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
}
