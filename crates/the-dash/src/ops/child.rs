//! A job's process: started in a process group of its own, in the workspace, on the dashboard's store; its pipes read
//! on the runtime into the job's ring and announced on the stream at a bounded rate; its exit recorded, and the next
//! queued job started in its slot. A job that trains one run looks, off the runtime, for the run its process holds,
//! then follows that run's state, so a pause made anywhere shows on the job.

use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use the_store::io::Lane;
use the_store::{Cancel, Key, Store};
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::process::{Child, Command};
use tokio::time::MissedTickBehavior;

use super::job::JobId;
use super::jobs::Start;
use super::{DISCOVER_EVERY, DISCOVER_FOR, DRAIN, FOLLOW_EVERY, LOG_EVERY, PIPE_READ};
use crate::http::Shared;

/// A signal sent to a job's process group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Signal {
  /// SIGSTOP: paused.
  Stop,
  /// SIGCONT: resumed.
  Continue,
  /// SIGTERM: asked to stop; the binary stops at its next checkpoint.
  Terminate,
  /// SIGKILL: ended at once.
  Kill,
}

/// Sends `signal` to the process group of `pid`, which a job's process leads.
///
/// # Errors
///
/// The words of the refusal: no process, or the system refused the signal.
#[cfg(unix)]
pub(crate) fn signal(pid: Option<u32>, signal: Signal) -> Result<(), String> {
  use nix::sys::signal::{Signal as Sig, killpg};
  use nix::unistd::Pid;

  let pid = pid.ok_or("the job's process has not started")?;
  let group = i32::try_from(pid).map_err(|_| format!("the process id {pid} is out of range"))?;
  let sent = match signal {
    Signal::Stop => Sig::SIGSTOP,
    Signal::Continue => Sig::SIGCONT,
    Signal::Terminate => Sig::SIGTERM,
    Signal::Kill => Sig::SIGKILL,
  };

  killpg(Pid::from_raw(group), sent).map_err(|error| format!("{sent} to process group {pid} failed: {error}"))
}

/// Refuses every signal: only a Unix system pauses a process group.
///
/// # Errors
///
/// Always.
#[cfg(not(unix))]
pub(crate) fn signal(_: Option<u32>, signal: Signal) -> Result<(), String> {
  Err(format!("{signal:?} needs a Unix system; this one can only end a job"))
}

/// Starts job `id` on the runtime, if it is still there; the task records its end and starts the next queued job.
pub(crate) fn launch(shared: &Arc<Shared>, id: &JobId) {
  let Some(start) = shared.jobs.start_of(id) else {
    return;
  };

  match the_io::try_runtime() {
    Ok(runtime) => {
      // Detached: the task reports its own end on the stream.
      drop(runtime.spawn(supervise(Arc::clone(shared), start)));
    }
    Err(error) => {
      shared.jobs.append(
        id,
        format!("the job did not start: the runtime is not available: {error}\n").as_bytes(),
      );
      shared.jobs.ended(id, None);
      super::routes::publish(shared);
    }
  }
}

/// Runs one job's process to its end.
async fn supervise(shared: Arc<Shared>, start: Start) {
  let Start {
    id,
    args,
    kill,
    trains_one_run,
  } = start;
  // A file system may keep times to the second: a folder the process touches at once must not read as older.
  let since = SystemTime::now()
    .checked_sub(Duration::from_secs(2))
    .unwrap_or(SystemTime::UNIX_EPOCH);

  // Killed before it started: the server stopped between its admission and now.
  let spawned = if kill.is_cancelled() {
    Err("the dashboard is stopping".to_owned())
  } else {
    spawn(&shared, &args)
  };

  match spawned {
    Ok(mut child) => {
      let pid = child.id();
      shared.jobs.started(&id, pid);
      super::routes::publish(&shared);
      tracing::info!(job = %id, ?pid, "a job of the dashboard started");

      let done = Cancel::new();

      if let (true, Some(pid), Ok(runtime)) = (trains_one_run, pid, the_io::try_runtime()) {
        drop(runtime.spawn(watch(Arc::clone(&shared), id.clone(), pid, since, done.clone())));
      }

      let status = pump(&shared, &id, &mut child, &kill).await;
      done.cancel();

      let code = status.and_then(|status| status.code());
      tracing::info!(job = %id, ?code, "a job of the dashboard ended");
      shared.jobs.ended(&id, code);
    }
    Err(error) => {
      shared
        .jobs
        .append(&id, format!("the job did not start: {error}\n").as_bytes());
      shared.jobs.ended(&id, None);
    }
  }

  super::routes::send_log(&shared, &id);
  super::routes::publish(&shared);

  while let Some(next) = shared.jobs.next_queued() {
    launch(&shared, &next);
  }
}

/// The job's process: `the --store ROOT ARGS...` in the workspace, in a process group of its own, its output piped.
///
/// # Errors
///
/// The words of the failure: the binary is unknown or did not start.
fn spawn(shared: &Shared, args: &[String]) -> Result<Child, String> {
  let exe = crate::control::exe(shared).map_err(|refusal| String::from_utf8_lossy(&refusal.body).into_owned())?;
  let root = shared.store.root();
  let workspace = the_store::find_workspace(root).unwrap_or(root);

  let mut command = Command::new(&exe);
  command
    .arg("--store")
    .arg(root)
    .args(args)
    .current_dir(workspace)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

  // Its own group: a pause, a resume or a stop reaches every process the job starts (a matrix's workers), and a
  // Ctrl-C at the dashboard's terminal does not reach the job.
  #[cfg(unix)]
  command.process_group(0);

  command
    .spawn()
    .map_err(|error| format!("`{}` did not start: {error}", exe.display()))
}

/// Reads the child's pipes into the job's ring until both close and the child exits, sending new output every
/// [`LOG_EVERY`]; kills the child when `kill` fires. A pipe a grandchild keeps open is read for [`DRAIN`] past the
/// child's exit, then let go. The child's status, `None` when it could not be read.
async fn pump(shared: &Shared, id: &JobId, child: &mut Child, kill: &Cancel) -> Option<ExitStatus> {
  let mut out = child.stdout.take();
  let mut err = child.stderr.take();
  let (mut out_buffer, mut err_buffer) = (vec![0_u8; PIPE_READ], vec![0_u8; PIPE_READ]);
  let mut tick = tokio::time::interval(LOG_EVERY);
  tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

  let mut status = None;
  let mut exited = false;
  let mut killed = false;
  let mut drained_at: Option<tokio::time::Instant> = None;

  loop {
    if exited && out.is_none() && err.is_none() {
      break;
    }

    let drained = async {
      match drained_at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
      }
    };

    tokio::select! {
      read = read_some(&mut out, &mut out_buffer) => match read {
        Some(read) => if shared.jobs.append(id, &out_buffer[..read]) {
          super::routes::publish(shared);
        },
        None => out = None,
      },
      read = read_some(&mut err, &mut err_buffer) => match read {
        Some(read) => if shared.jobs.append(id, &err_buffer[..read]) {
          super::routes::publish(shared);
        },
        None => err = None,
      },
      _ = tick.tick() => super::routes::send_log(shared, id),
      waited = child.wait(), if !exited => {
        exited = true;
        status = waited.ok();
        drained_at = Some(tokio::time::Instant::now() + DRAIN);
      }
      () = kill.cancelled(), if !killed => {
        killed = true;

        // The whole group: a matrix's workers are children of the job's process, not of this server.
        if !exited && let Err(refusal) = signal(child.id(), Signal::Kill) {
          tracing::debug!(job = %id, %refusal, "the job's process group could not be killed; it may have exited");
        }

        if let Err(error) = child.start_kill() {
          tracing::debug!(job = %id, %error, "the job's process could not be killed; it may have exited");
        }
      }
      () = drained => break,
    }
  }

  status
}

/// The bytes read from `pipe` into `buffer`; `None` at its end or on an error. Waits for ever on a pipe let go.
async fn read_some(pipe: &mut Option<impl AsyncRead + Unpin>, buffer: &mut [u8]) -> Option<usize> {
  let Some(pipe) = pipe else {
    return std::future::pending().await;
  };

  match pipe.read(buffer).await {
    Ok(0) | Err(_) => None,
    Ok(read) => Some(read),
  }
}

/// Watches the run job `id` trains until `done` fires: while the run is unknown, looks every [`DISCOVER_EVERY`] (for
/// at most [`DISCOVER_FOR`]) for the run process `pid` holds, and records it, so the job pauses, resumes and stops
/// through the run's own control; once the run is known, from the job's output or this look, takes its state every
/// [`FOLLOW_EVERY`] (from the server's scan while a stream keeps it running, else by a read on the store's call lane)
/// and shows a pause or a resume made anywhere on the job.
async fn watch(shared: Arc<Shared>, id: JobId, pid: u32, since: SystemTime, done: Cancel) {
  let until = Instant::now() + DISCOVER_FOR;

  loop {
    let known = shared.jobs.run_of(&id);
    let every = if known.is_some() { FOLLOW_EVERY } else { DISCOVER_EVERY };

    tokio::select! {
      () = done.cancelled() => return,
      () = tokio::time::sleep(every) => {}
    }

    let store = shared.store.clone();
    let changed = match known {
      // While a stream is open the scan thread reads every run's state anyway: take it from there.
      Some(run) if shared.hub.subscribed() => shared.hub.scanned().is_some_and(|scanned| {
        scanned
          .listed
          .iter()
          .find(|summary| summary.key == run)
          .is_some_and(|summary| shared.jobs.follow(&id, summary.state, scanned.at))
      }),
      Some(run) => {
        let seen = Instant::now();
        let state = the_io::blocking(Lane::Call, &done, move |_| {
          the_runs::live::observe(&store, &run)
            .ok()
            .flatten()
            .filter(|observed| observed.live)
            .map(|observed| observed.state)
        })
        .await;

        match state {
          Ok(Some(state)) => shared.jobs.follow(&id, state, seen),
          Ok(None) => false,
          Err(_) => return,
        }
      }
      None if Instant::now() < until => {
        match the_io::blocking(Lane::Call, &done, move |_| held_by(&store, pid, since)).await {
          Ok(Some(run)) => {
            tracing::info!(job = %id, %run, "a job's run is known; it is controlled through the run");
            shared.jobs.trains(&id, run);
            true
          }
          Ok(None) => false,
          Err(_) => return,
        }
      }
      None => return,
    };

    if changed {
      super::routes::publish(&shared);
    }
  }
}

/// The live run of `store` that process `pid` holds, among the live folders changed since `since`.
pub(crate) fn held_by(store: &Store, pid: u32, since: SystemTime) -> Option<Key> {
  let folders = std::fs::read_dir(store.local(the_runs::live::AREA).ok()?).ok()?;

  folders.flatten().find_map(|folder| {
    // A run's folder changes when its trainer takes the lock and writes its status: an older one is not this job's.
    let fresh = folder
      .metadata()
      .and_then(|metadata| metadata.modified())
      .is_ok_and(|modified| modified >= since);
    let run = folder.file_name().to_str()?.parse::<Key>().ok()?;

    if !fresh {
      return None;
    }

    let observed = the_runs::live::observe(store, &run).ok()??;
    let ours = observed.holder.pid == Some(pid) || observed.status.is_some_and(|status| status.pid == pid);

    (observed.live && ours).then_some(run)
  })
}
