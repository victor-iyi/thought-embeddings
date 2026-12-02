//! Ending jobs: one asked to stop (SIGTERM, then SIGKILL after the grace), one killed at once, and every job at the
//! server's stop, which admits no job first, asks each to stop, waits the grace for them and kills what is left.

use std::sync::Arc;
use std::time::Instant;

use the_runs::control::Request as RunRequest;

use super::child::{Signal, signal};
use super::jobs::{Handle, PausedBy};
use super::routes::{ByRun, by_run, publish};
use super::{DRAIN, STOP_POLL};
use crate::http::Shared;

/// Asks job `handle` to stop with SIGTERM to its process group (and SIGCONT, so a paused one can act on it), then
/// kills it if it still runs after [`crate::Limits::job_grace`].
pub(crate) fn terminate(shared: &Arc<Shared>, handle: &Handle) {
  if signal_stop(handle) {
    kill_after_grace(shared, handle);
  }
}

/// SIGTERM, then SIGCONT, to job `handle`'s process group; one that cannot be signalled is killed. Whether it was
/// asked.
fn signal_stop(handle: &Handle) -> bool {
  match signal(handle.pid, Signal::Terminate).and_then(|()| signal(handle.pid, Signal::Continue)) {
    Ok(()) => true,
    Err(refusal) => {
      tracing::debug!(job = %handle.id, %refusal, "a job could not be asked to stop; it is killed");
      kill(handle);

      false
    }
  }
}

/// Kills job `handle` if it still runs after [`crate::Limits::job_grace`], from a task of the runtime.
fn kill_after_grace(shared: &Arc<Shared>, handle: &Handle) {
  let grace = shared.limits.job_grace;
  let (shared, handle) = (Arc::clone(shared), handle.clone());

  match the_io::try_runtime() {
    Ok(runtime) => {
      // Detached: it only kills the job if it outlives its grace.
      drop(runtime.spawn(async move {
        tokio::time::sleep(grace).await;

        if shared.jobs.handle(&handle.id).is_some_and(|now| now.state.active()) {
          tracing::warn!(job = %handle.id, ?grace, "a job did not stop in time; it is killed");
          kill(&handle);
        }
      }));
    }
    Err(error) => tracing::warn!(job = %handle.id, %error, "no runtime to time a job's stop; it may outlive it"),
  }
}

/// Asks job `handle` to stop: through its run's own stop when it trains a live run it was not paused from by a
/// signal (the trainer saves a state and leaves), else with [`signal_stop`]. Whether it was asked.
async fn ask_stop(shared: &Arc<Shared>, handle: &Handle) -> bool {
  if let (Some(run), false) = (handle.run, handle.paused_by == Some(PausedBy::Signal))
    && matches!(by_run(shared, run, RunRequest::Stop).await, ByRun::Done)
  {
    return true;
  }

  signal_stop(handle)
}

/// Cancels running job `handle`: asks it to stop, then kills it if it outlives the grace.
pub(crate) async fn cancel(shared: &Arc<Shared>, handle: &Handle) {
  if ask_stop(shared, handle).await {
    kill_after_grace(shared, handle);
  }
}

/// Kills job `handle` at once: SIGKILL to its process group, then its own process.
pub(crate) fn kill(handle: &Handle) {
  if let Err(refusal) = signal(handle.pid, Signal::Kill) {
    tracing::debug!(job = %handle.id, %refusal, "a job's process group could not be killed; it may have exited");
  }

  handle.kill.cancel();
}

/// Waits, polling every [`STOP_POLL`], until no job runs or `until` passes; whether every job ended.
async fn ended(shared: &Shared, until: Instant) -> bool {
  loop {
    if shared.jobs.active() == 0 {
      return true;
    }

    if Instant::now() >= until {
      return false;
    }

    tokio::time::sleep(STOP_POLL).await;
  }
}

/// Stops every job for the server's stop: admits no job from now on, asks each running one to stop, waits up to
/// [`crate::Limits::job_grace`] for them, then kills what is left and waits up to [`DRAIN`] for it to go.
pub(crate) async fn shutdown(shared: &Arc<Shared>) {
  let running = shared.jobs.close();
  publish(shared);

  if running.is_empty() {
    return;
  }

  let grace = shared.limits.job_grace;
  let until = Instant::now() + grace;
  tracing::info!(
    jobs = running.len(),
    ?grace,
    "the server stops; its jobs are asked to stop"
  );

  let mut asks = tokio::task::JoinSet::new();

  for handle in &running {
    let (shared, handle) = (Arc::clone(shared), handle.clone());
    asks.spawn(async move { ask_stop(&shared, &handle).await });
  }

  // The asks run beside the wait: a trainer that acknowledges late must not hold up the others.
  let waited = async {
    while asks.join_next().await.is_some() {}

    ended(shared, until).await
  };

  if tokio::time::timeout(grace, waited).await.unwrap_or(false) {
    return;
  }

  for handle in &running {
    if shared.jobs.handle(&handle.id).is_some_and(|now| now.state.active()) {
      tracing::warn!(job = %handle.id, ?grace, "a job did not stop in time; it is killed");
      kill(handle);
    }
  }

  if !ended(shared, Instant::now() + DRAIN).await {
    tracing::warn!(jobs = shared.jobs.active(), "jobs were killed but not seen to exit");
  }
}

/// What the server's stop does when it may not wait: no job is admitted, each running one is sent SIGTERM and killed
/// after the grace by a task of the runtime.
pub(crate) fn stop_now(shared: &Arc<Shared>) {
  for handle in shared.jobs.close() {
    terminate(shared, &handle);
  }

  publish(shared);
}
