//! The launcher's wait for its worker processes: one waiter thread per child, a watcher that forwards the first
//! interrupt, and the exits handed back in device order.

use std::io;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Mutex, PoisonError};

use the_store::Cancel;

use super::WorkerExit;
use crate::error::TrainError;
use crate::matrix::MatrixError;

/// A started child as its waiter and the interrupter share it.
struct Watched {
  /// Its device.
  device: String,
  /// Its process id.
  pid: u32,
  /// Set by its waiter once `wait` returned: an interrupt is sent only while it is unset, so never to a process id
  /// the system may have given to another process.
  reaped: Mutex<bool>,
}

/// Waits for every child of `children`, each on a waiter thread of its own (`the-wait-<index>`) that calls `wait`,
/// and returns their exits in device order. The first interrupt (`cancel`) is forwarded once to every child not yet
/// reaped; a failed wait interrupts every other child the same way, and the call still waits for each one.
///
/// # Errors
///
/// [`MatrixError::Worker`] for the lowest device index whose wait failed, once every waiter has reported.
pub(super) fn wait_all(
  children: Vec<(WorkerExit, Child)>,
  cancel: &Cancel,
  wait: fn(&mut Child) -> io::Result<ExitStatus>,
) -> Result<Vec<WorkerExit>, TrainError> {
  watch(children, cancel, wait, false)
}

/// Interrupts every child of `children` at once, then waits for them as [`wait_all`] does: the children already
/// started when another failed to start.
///
/// # Errors
///
/// As [`wait_all`].
pub(super) fn interrupt_all(
  children: Vec<(WorkerExit, Child)>,
  cancel: &Cancel,
) -> Result<Vec<WorkerExit>, TrainError> {
  watch(children, cancel, Child::wait, true)
}

/// [`wait_all`], every child interrupted first when `now`.
///
/// # Errors
///
/// As [`wait_all`].
fn watch(
  children: Vec<(WorkerExit, Child)>,
  cancel: &Cancel,
  wait: fn(&mut Child) -> io::Result<ExitStatus>,
  now: bool,
) -> Result<Vec<WorkerExit>, TrainError> {
  let watched: Vec<Watched> = children
    .iter()
    .map(|(exit, child)| Watched {
      device: exit.device.clone(),
      pid: child.id(),
      reaped: Mutex::new(false),
    })
    .collect();
  let mut exits: Vec<WorkerExit> = children.iter().map(|(exit, _)| exit.clone()).collect();
  let interrupted = AtomicBool::new(false);
  let interrupt = || {
    if !interrupted.swap(true, Ordering::SeqCst) {
      watched.iter().for_each(forward);
    }
  };

  // The watcher's own token: fired at the end so the watcher leaves; it forwards only a fire of `cancel` itself.
  let watching = cancel.child();
  let mut failed: Vec<(usize, io::Error)> = Vec::new();

  std::thread::scope(|scope| {
    let (reports, received) = sync_channel::<(usize, io::Result<ExitStatus>)>(children.len().max(1));

    for (index, (_, mut child)) in children.into_iter().enumerate() {
      let report = reports.clone();
      let watched = &watched[index];
      let started = std::thread::Builder::new()
        .name(format!("the-wait-{index}"))
        .spawn_scoped(scope, move || {
          let status = wait(&mut child);
          *watched.reaped.lock().unwrap_or_else(PoisonError::into_inner) = true;

          // The launcher holds the receiver until every waiter reported.
          let _sent = report.send((index, status));
        });

      if let Err(error) = started {
        let _sent = reports.send((index, Err(error)));
      }
    }

    drop(reports);

    let on_interrupt = {
      let watching = &watching;
      let interrupt = &interrupt;

      std::thread::Builder::new()
        .name("the-interrupt".to_owned())
        .spawn_scoped(scope, move || {
          watching.wait();

          if cancel.is_cancelled() {
            tracing::info!("interrupt: forwarded once to every worker; waiting for them to stop");
            interrupt();
          }
        })
    };

    if let Err(error) = &on_interrupt {
      tracing::warn!(
        error = %the_store::WithCauses(error),
        "no thread watches for an interrupt; the workers get none forwarded"
      );
    }

    if now {
      interrupt();
    }

    for (index, status) in received {
      match status {
        Ok(status) => {
          let exit = &mut exits[index];

          tracing::info!(device = %exit.device, owner = %exit.owner, code = ?status.code(), "worker ended");
          exit.code = status.code();
        }
        Err(error) => {
          tracing::warn!(
            device = %watched[index].device,
            error = %the_store::WithCauses(&error),
            "a worker could not be waited for; stopping the others"
          );
          failed.push((index, error));
          interrupt();
        }
      }
    }

    watching.cancel();
  });

  match failed.into_iter().min_by_key(|(index, _)| *index) {
    Some((index, error)) => Err(
      MatrixError::Worker {
        device: watched[index].device.clone(),
        reason: format!("cannot wait for it: {error}"),
      }
      .into(),
    ),
    None => Ok(exits),
  }
}

/// Asks `child` to stop as an interrupt would, unless it was reaped: `SIGINT` on Unix, where the worker seals and
/// leaves; elsewhere the process is ended (`taskkill`), since its waiter owns it.
fn forward(child: &Watched) {
  let reaped = child.reaped.lock().unwrap_or_else(PoisonError::into_inner);

  if *reaped {
    return;
  }

  let pid = child.pid.to_string();
  let sent = if cfg!(unix) {
    Command::new("kill").args(["-INT", &pid]).status()
  } else {
    Command::new("taskkill").args(["/PID", &pid, "/F"]).status()
  };

  if !sent.is_ok_and(|status| status.success()) {
    tracing::warn!(device = %child.device, pid = child.pid, "the interrupt could not be forwarded");
  }

  drop(reaped);
}

#[cfg(all(test, unix))]
mod tests;
