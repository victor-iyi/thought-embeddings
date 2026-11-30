//! [`matrix`]: one worker process per device, all on one plan. The launcher checks the disk bound, starts `the train
//! worker` once per device with the host pool split between them, forwards the first interrupt, waits, and lists the
//! plan's runs.

mod wait;

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use rayon::prelude::*;
use the_runs::list::RunSummary;
use the_runs::live::host_name;
use the_store::{Cancel, GcOptions, Key, Store};

use super::MatrixError;
use super::bound::{Bound, bound_of};
use super::read::pin;
use crate::error::TrainError;
use crate::plan::{Plan, PlannedRun};
use crate::recipe::Exec;

/// Where a matrix runs: one worker process per device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fleet {
  /// The devices, one worker each, as `the devices` names them (`cuda:0`, `metal`, `flex`); a device may repeat.
  pub devices: Vec<String>,
  /// Runs each worker trains at once, handed to it as `--slots N`; 0 hands none, so each follows the recipe's
  /// `exec.slots`.
  pub slots: usize,
  /// Whether the workers work through the store's tier.
  pub remote: bool,
  /// The tier's folder, handed to each worker as `--remote DIR`; `None` hands the bare `--remote`, which names the
  /// worker's default tier. Read only when [`Fleet::remote`] is set.
  pub tier: Option<PathBuf>,
  /// The executable started as `EXE train worker ..`: the `the` binary (`std::env::current_exe`), or a test's
  /// helper.
  pub exe: PathBuf,
  /// Start although the disk bound does not fit.
  pub force: bool,
  /// The free bytes of the store's disk, as the caller measured them; the bound is compared with it.
  pub free_bytes: u64,
}

/// How one worker process ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerExit {
  /// The device it worked on.
  pub device: String,
  /// Its name on the tier.
  pub owner: String,
  /// Its exit code; `None` when a signal ended it.
  pub code: Option<i32>,
}

/// What a matrix did.
#[derive(Clone, Debug)]
pub struct MatrixOutcome {
  /// The runs finished before the matrix started: no worker was asked to do them.
  pub hits: Vec<Key>,
  /// The disk bound the pending runs were checked against; `None` when nothing was pending.
  pub bound: Option<Bound>,
  /// Each worker, in device order; none when nothing was pending.
  pub workers: Vec<WorkerExit>,
  /// Every run of the plan as it stands at the end, in plan order.
  pub summary: Vec<RunSummary>,
  /// The bytes `the store gc --apply` would free at the end.
  pub collectable: u64,
}

/// Runs `plan` on `fleet`: one long-lived worker process per device, each walking the whole plan.
///
/// The runs whose record this store or its tier holds are hits, and a plan with nothing pending starts no worker. The
/// disk bound of the pending runs (one attempt each, under `exec`'s checkpoint interval) must fit
/// [`Fleet::free_bytes`] unless [`Fleet::force`]. Each child is `EXE train worker --plan KEY --device D [--slots N]
/// --name OWNER --store ROOT [--remote [DIR]]`, on this store's root, with `RAYON_NUM_THREADS` set to its share of the
/// host's cores, its stdout discarded and its stderr this process's. The first interrupt (`cancel`) is forwarded to
/// every child once; the launcher then waits for them.
///
/// Not verifiable on this machine: workers on several GPUs (the tests start Flex workers only).
///
/// # Errors
///
/// [`MatrixError::Disk`] when the bound does not fit, [`MatrixError::Worker`] when a child cannot be started or waited
/// for, and the store's errors.
pub fn matrix(
  store: &Store,
  plan: &Plan,
  fleet: &Fleet,
  exec: &Exec,
  cancel: &Cancel,
) -> Result<MatrixOutcome, TrainError> {
  let reading = if fleet.remote {
    store.clone()
  } else {
    store.without_tier()
  };

  // The plan's rows, read once for the bound and the listing; the plan pinned here, as its planner pins it.
  let rows = the_runs::plan::read(store, &plan.key)?.runs;
  pin(store, plan)?;

  let keys: Vec<Key> = plan.runs.iter().map(|run| run.key).collect();
  let held = prescan(&reading, &keys, fleet.remote, cancel)?;
  let mut hits = Vec::new();
  let mut pending: Vec<&PlannedRun> = Vec::new();

  for (run, held) in plan.runs.iter().zip(held) {
    if held {
      hits.push(run.key);
    } else {
      pending.push(run);
    }
  }

  let mut workers = Vec::new();
  let mut checked = None;

  if !pending.is_empty() {
    let found = bound_of(&reading, &rows, &pending, exec);
    let found = match found {
      Err(error) if fleet.force => {
        tracing::warn!(
          error = %the_store::WithCauses(&error),
          "the disk bound was not computed; starting anyway, as asked"
        );
        None
      }
      found => Some(found?),
    };

    if let Some(found) = &found {
      tracing::info!(
        runs = found.runs,
        states = found.states,
        bytes = found.bytes,
        free = fleet.free_bytes,
        estimated_seconds = ?found.seconds,
        "disk bound of the pending runs, one attempt each"
      );

      if found.bytes > fleet.free_bytes && !fleet.force {
        return Err(
          MatrixError::Disk {
            need: found.bytes,
            free: fleet.free_bytes,
            runs: found.runs,
          }
          .into(),
        );
      }
    }

    checked = found;
    workers = launch(store, plan, fleet, cancel)?;
  }

  let summary = the_runs::list::plan(&reading, &rows)?;
  let collectable = store.gc(GcOptions::default())?.unreachable_bytes;

  tracing::info!(collectable, "bytes `the store gc --apply` would free now");

  Ok(MatrixOutcome {
    hits,
    bound: checked,
    workers,
    summary,
    collectable,
  })
}

/// Starts one worker per device on `store` and waits for them all, forwarding the first interrupt once.
///
/// # Errors
///
/// [`MatrixError::Worker`] when a child cannot be started or waited for; the children started are interrupted
/// first.
fn launch(store: &Store, plan: &Plan, fleet: &Fleet, cancel: &Cancel) -> Result<Vec<WorkerExit>, TrainError> {
  let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
  let threads = (cores / fleet.devices.len().max(1)).max(1);

  // The root as an absolute path, so a child names this very store whatever folder it starts in.
  let root = std::path::absolute(store.root()).unwrap_or_else(|_| store.root().to_path_buf());
  let mut children: Vec<(WorkerExit, Child)> = Vec::with_capacity(fleet.devices.len());

  for (index, device) in fleet.devices.iter().enumerate() {
    let owner = format!("{}-{index}-{device}", host_name());
    let mut command = Command::new(&fleet.exe);

    // A worker's stdout would interleave with the launcher's own report; its stderr carries its logs and stays shared.
    command
      .args(["train", "worker", "--plan", &plan.key.to_hex()])
      .args(["--device", device.as_str()])
      .args(["--name", owner.as_str()])
      .arg("--store")
      .arg(&root)
      .env("RAYON_NUM_THREADS", threads.to_string())
      .stdin(Stdio::null())
      .stdout(Stdio::null());

    if fleet.slots > 0 {
      command.args(["--slots", &fleet.slots.to_string()]);
    }

    // The bare flag after the subcommand names the worker's default tier.
    if fleet.remote {
      command.arg("--remote");

      if let Some(tier) = &fleet.tier {
        command.arg(tier);
      }
    }

    match command.spawn() {
      Ok(child) => children.push((
        WorkerExit {
          device: device.clone(),
          owner,
          code: None,
        },
        child,
      )),
      Err(error) => {
        // The started ones are interrupted and waited for, so none is left running unwatched.
        if let Err(waited) = wait::interrupt_all(children, cancel) {
          tracing::warn!(%waited, "a worker started before the failed one could not be waited for");
        }

        return Err(
          MatrixError::Worker {
            device: device.clone(),
            reason: format!("cannot start {}: {error}", fleet.exe.display()),
          }
          .into(),
        );
      }
    }
  }

  tracing::info!(workers = children.len(), threads, plan = %plan.key, "matrix started");

  wait::wait_all(children, cancel, Child::wait)
}

/// Whether each of `keys` has its record: in the local store, then, for `remote` on a store with a tier, on the
/// tier, asked for every key the local store lacks at once. Rows in the order of `keys`.
///
/// # Errors
///
/// The store's errors.
fn prescan(reading: &Store, keys: &[Key], remote: bool, cancel: &Cancel) -> Result<Vec<bool>, TrainError> {
  let local = reading.without_tier();
  let mut held: Vec<bool> = keys
    .par_iter()
    .map(|key| local.manifest(key).map(|manifest| manifest.is_some()))
    .collect::<Result<_, _>>()?;

  if remote && reading.has_remote() {
    let absent: Vec<usize> = (0..keys.len()).filter(|&row| !held[row]).collect();
    let asked: Vec<Key> = absent.iter().map(|&row| keys[row]).collect();

    for (&row, found) in absent.iter().zip(reading.tier_manifests(&asked, cancel)?) {
      held[row] = found.is_some();
    }
  }

  Ok(held)
}

#[cfg(all(test, feature = "testing"))]
mod tests;
