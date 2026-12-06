//! Running one test binary or example under a measuring child, with a kill timeout and bounded output.

use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;

use crate::measure::{Measured, parse_result};

/// The most output, in bytes, kept from one stream of a binary: the end of it, where a failure is.
const OUTPUT_TAIL_BYTES: usize = 1 << 20;

/// The least a binary may run before it is killed, however small its time budget.
const MIN_KILL_SECS: u64 = 120;

/// The variable the dynamic loader searches for libraries, the one cargo sets when it runs a test.
const DYLIB_PATH_VAR: &str = if cfg!(target_os = "macos") {
  "DYLD_FALLBACK_LIBRARY_PATH"
} else {
  "LD_LIBRARY_PATH"
};

/// The toolchain's library folder (`rustc --print target-libdir`), read once; `None` when rustc cannot say.
fn target_libdir() -> Option<&'static Path> {
  static LIBDIR: OnceLock<Option<PathBuf>> = OnceLock::new();

  LIBDIR
    .get_or_init(|| {
      let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
      let output = Command::new(rustc).args(["--print", "target-libdir"]).output().ok()?;

      if !output.status.success() {
        return None;
      }

      let text = String::from_utf8(output.stdout).ok()?;

      Some(PathBuf::from(text.trim()))
    })
    .as_deref()
}

/// The loader's search path with `libdir` ahead of what `current` already holds.
fn dylib_path(libdir: &Path, current: Option<&OsStr>) -> Option<OsString> {
  let mut folders = vec![libdir.to_path_buf()];

  folders.extend(current.into_iter().flat_map(std::env::split_paths));

  std::env::join_paths(folders).ok()
}

/// What running one binary gave back.
#[derive(Debug)]
pub(crate) struct JobResult {
  /// The measurement; when no result line came back it holds the wall time and no exit code.
  pub(crate) measured: Measured,
  /// The end of what the binary printed (or the reason it could not run), for showing when it failed.
  pub(crate) output: String,
  /// Whether the binary was killed for running past its limit.
  pub(crate) timed_out: bool,
}

/// The time a binary may run before it is killed: three times its time budget, and never under two minutes.
pub(crate) fn kill_limit(wall_secs: u64) -> Duration {
  Duration::from_secs(wall_secs.saturating_mul(3).max(MIN_KILL_SECS))
}

/// How a supervised child ended.
#[derive(Debug)]
pub(crate) struct Supervised {
  /// Its exit status, or `None` if it was killed for running past the limit.
  pub(crate) status: Option<ExitStatus>,
  /// The end of its standard output.
  pub(crate) stdout: String,
  /// The end of its error output.
  pub(crate) stderr: String,
  /// Wall time, in seconds.
  pub(crate) wall_secs: f64,
}

/// Runs `command` in a process group of its own and kills the whole group if it runs past `limit`.
///
/// Both streams are read as the child runs and only their last [`OUTPUT_TAIL_BYTES`] are kept.
///
/// # Errors
///
/// The operating system's error if the command cannot start.
pub(crate) fn supervise(command: &mut Command, limit: Duration) -> std::io::Result<Supervised> {
  let started = Instant::now();

  let mut child = command
    .process_group(0)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()?;

  let stdout = child.stdout.take().map(|pipe| thread::spawn(move || read_tail(pipe)));
  let stderr = child.stderr.take().map(|pipe| thread::spawn(move || read_tail(pipe)));

  // The child is the leader of its own group, so its pid is the group's id.
  let group = i32::try_from(child.id()).ok().map(Pid::from_raw);

  // A waiter thread owns the child, so the supervisor learns of its exit at once instead of at the next poll.
  let (sender, receiver) = mpsc::channel();

  let waiter = thread::spawn(move || {
    // The supervisor holds the receiver until it has the status.
    drop(sender.send(child.wait()));
  });

  let status = match receiver.recv_timeout(limit) {
    Ok(status) => Some(status?),
    Err(RecvTimeoutError::Timeout) => {
      // The group, not just the child: the measuring child's own child is the test binary. The kill goes to the group
      // id taken at spawn, since the waiter owns the `Child`. The one window is a child that exits and is reaped at
      // this very instant: its group id is then free only once every process of the group is gone, and `killpg` on a
      // group that is already gone is the goal, so a failure here changes nothing.
      if let Some(group) = group {
        killpg(group, Signal::SIGKILL).unwrap_or(());
      }

      receiver.recv().map_err(std::io::Error::other)??;

      None
    }
    Err(RecvTimeoutError::Disconnected) => {
      return Err(std::io::Error::other(
        "the thread waiting for the child ended without its status",
      ));
    }
  };

  drop(waiter.join());

  let wall_secs = started.elapsed().as_secs_f64();

  let join = |reader: Option<thread::JoinHandle<Vec<u8>>>| {
    let bytes = reader.and_then(|handle| handle.join().ok()).unwrap_or_default();

    String::from_utf8_lossy(&bytes).into_owned()
  };

  Ok(Supervised {
    status,
    stdout: join(stdout),
    stderr: join(stderr),
    wall_secs,
  })
}

/// Reads `pipe` to its end and returns the last [`OUTPUT_TAIL_BYTES`] of it.
fn read_tail(mut pipe: impl Read) -> Vec<u8> {
  let mut kept = Vec::new();
  let mut chunk = vec![0_u8; 1 << 16];

  while let Ok(read) = pipe.read(&mut chunk)
    && read > 0
  {
    kept.extend_from_slice(&chunk[..read]);

    // Trimmed in batches, so the buffer stays under twice the bound and each byte is moved once or twice.
    if kept.len() > 2 * OUTPUT_TAIL_BYTES {
      kept.drain(..kept.len() - OUTPUT_TAIL_BYTES);
    }
  }

  if kept.len() > OUTPUT_TAIL_BYTES {
    kept.drain(..kept.len() - OUTPUT_TAIL_BYTES);
  }

  kept
}

/// A result for a binary that could not be measured: no exit code, and the reason as its output.
fn unmeasured(wall_secs: f64, output: String, timed_out: bool) -> JobResult {
  JobResult {
    measured: Measured {
      exit_code: None,
      signal: None,
      wall_secs,
      max_rss_bytes: 0,
    },
    output,
    timed_out,
  }
}

/// What to run through the measuring child, and where and with what.
pub(crate) struct Launch<'a> {
  /// The key it is reported under.
  pub(crate) key: &'a str,
  /// The executable.
  pub(crate) program: &'a Path,
  /// Its arguments.
  pub(crate) arguments: &'a [String],
  /// The working directory.
  pub(crate) directory: &'a Path,
  /// The folder of its package, for `CARGO_MANIFEST_DIR`.
  pub(crate) manifest_dir: &'a Path,
  /// Its package, for `CARGO_PKG_NAME`.
  pub(crate) package: &'a str,
  /// The threads it runs with; 0 leaves them unpinned.
  pub(crate) threads: usize,
  /// Whether libtest's thread count is pinned too (a test harness, not an example).
  pub(crate) libtest: bool,
}

/// Runs `launch` through `testguard measure` (`guard`, this program), the way cargo would: with the package's manifest
/// variables and `threads` for rayon (and for libtest when it is a test harness; 0 leaves them unset: all cores).
///
/// A program that cannot start, gives no result, or runs past `limit` is a failed [`JobResult`], never an error, so
/// one broken program does not end the run and lose the passes of the others.
pub(crate) fn execute(guard: &Path, launch: &Launch<'_>, limit: Duration) -> JobResult {
  let mut command = Command::new(guard);

  command
    .arg("measure")
    .arg("--")
    .arg(launch.program)
    .args(launch.arguments)
    .current_dir(launch.directory)
    .env("CARGO_MANIFEST_DIR", launch.manifest_dir)
    .env("CARGO_PKG_NAME", launch.package);

  // A proc-macro crate's test binary links the standard library dynamically, so it finds it only where cargo would
  // point the loader: the toolchain's library folder.
  if let Some(libdir) = target_libdir()
    && let Some(path) = dylib_path(libdir, std::env::var_os(DYLIB_PATH_VAR).as_deref())
  {
    command.env(DYLIB_PATH_VAR, path);
  }

  if launch.threads > 0 {
    command.env("RAYON_NUM_THREADS", launch.threads.to_string());

    if launch.libtest {
      command.env("RUST_TEST_THREADS", launch.threads.to_string());
    }
  }

  let supervised = match supervise(&mut command, limit) {
    Ok(supervised) => supervised,
    Err(error) => {
      return unmeasured(0.0, format!("cannot start `{}`: {error}", guard.display()), false);
    }
  };

  let Some(status) = supervised.status else {
    let output = format!(
      "{}\nkilled after {:.0} s: {} did not finish within its limit of {} s",
      supervised.stderr,
      supervised.wall_secs,
      launch.key,
      limit.as_secs()
    );

    return unmeasured(supervised.wall_secs, output, true);
  };

  match parse_result(&supervised.stdout) {
    Ok(measured) => JobResult {
      measured,
      output: supervised.stderr,
      timed_out: false,
    },
    Err(_) => unmeasured(
      supervised.wall_secs,
      format!(
        "the measuring child for {} ended with {status} and no result:\n{}",
        launch.key, supervised.stderr
      ),
      false,
    ),
  }
}

#[cfg(test)]
mod tests;
