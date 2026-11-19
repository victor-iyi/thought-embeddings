//! [`matrix`]: one worker process per device, all on one plan. The launcher checks the disk bound, starts `the train
//! worker` once per device with the host pool split between them, forwards the first interrupt, waits, and lists the
//! plan's runs.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use the_runs::list::RunSummary;
use the_runs::live::host_name;
use the_store::{Cancel, GcOptions, Key, Store};

use super::MatrixError;
use super::bound::{Bound, bound_of};
use super::read::pin;
use crate::error::TrainError;
use crate::plan::{Plan, PlannedRun};
use crate::recipe::Exec;

/// How often the launcher looks at its children and its interrupt.
const POLL: Duration = Duration::from_millis(100);

/// Where a matrix runs: one worker process per device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fleet {
  /// The devices, one worker each, as `the devices` names them (`cuda:0`, `metal`, `flex`); a device may repeat.
  pub devices: Vec<String>,
  /// Runs each worker trains at once.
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
/// [`Fleet::free_bytes`] unless [`Fleet::force`]. Each child is `EXE train worker --plan KEY --device D --slots N
/// --name OWNER --store ROOT [--remote [DIR]]`, on this store's root, with `RAYON_NUM_THREADS` set to its share of the
/// host's cores, its stdout discarded and its stderr this process's. The first interrupt (`cancel`) is forwarded to
/// every child once; the launcher then waits for them.
///
/// Not verifiable on this machine: workers on several GPUs (the tests start Flex workers only).
///
/// # Errors
///
/// [`MatrixError::Disk`] when the bound does not fit, [`MatrixError::NoBound`] for a model with no closed form,
/// [`MatrixError::Worker`] when a child cannot be started or waited for, and the store's errors.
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

  let mut hits = Vec::new();
  let mut pending: Vec<&PlannedRun> = Vec::new();

  // One manifest read per run, local then the tier's, in plan order.
  for run in &plan.runs {
    if reading.manifest(&run.key)?.is_some() {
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
        tracing::warn!(%error, "the disk bound was not computed; starting anyway, as asked");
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
      .args(["--slots", &fleet.slots.max(1).to_string()])
      .args(["--name", owner.as_str()])
      .arg("--store")
      .arg(&root)
      .env("RAYON_NUM_THREADS", threads.to_string())
      .stdin(Stdio::null())
      .stdout(Stdio::null());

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
        interrupt(&mut children);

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

  let mut forwarded = false;
  let mut exits: Vec<Option<WorkerExit>> = vec![None; children.len()];

  while exits.iter().any(Option::is_none) {
    if cancel.is_cancelled() && !forwarded {
      forwarded = true;
      tracing::info!("interrupt: forwarded once to every worker; waiting for them to stop");
      interrupt(&mut children);
    }

    for ((exit, child), done) in children.iter_mut().zip(exits.iter_mut()) {
      if done.is_some() {
        continue;
      }

      let status = child.try_wait().map_err(|error| MatrixError::Worker {
        device: exit.device.clone(),
        reason: format!("cannot wait for it: {error}"),
      })?;

      if let Some(status) = status {
        tracing::info!(device = %exit.device, owner = %exit.owner, code = ?status.code(), "worker ended");
        *done = Some(WorkerExit {
          code: status.code(),
          ..exit.clone()
        });
      }
    }

    std::thread::sleep(POLL);
  }

  Ok(exits.into_iter().flatten().collect())
}

/// Asks every child that is still running to stop as an interrupt would: `SIGINT` on Unix, where the worker seals
/// and leaves; elsewhere the child is ended.
fn interrupt(children: &mut [(WorkerExit, Child)]) {
  for (exit, child) in children {
    if matches!(child.try_wait(), Ok(Some(_))) {
      continue;
    }

    let sent = if cfg!(unix) {
      Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .is_ok_and(|status| status.success())
    } else {
      child.kill().is_ok()
    };

    if !sent {
      tracing::warn!(device = %exit.device, pid = child.id(), "the interrupt could not be forwarded");
    }
  }
}
