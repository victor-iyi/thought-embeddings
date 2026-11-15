//! Running one test binary under a measuring child, with a kill timeout and bounded output.

use std::io::Read;
use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;

use crate::discover::TestBinary;
use crate::measure::{Measured, parse_result};

/// The most output, in bytes, kept from one stream of a binary: the end of it, where a failure is.
const OUTPUT_TAIL_BYTES: usize = 1 << 20;

/// How often a running child is checked against its time limit.
const POLL: Duration = Duration::from_millis(25);

/// The least a binary may run before it is killed, however small its time budget.
const MIN_KILL_SECS: u64 = 120;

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

  let status = loop {
    if let Some(status) = child.try_wait()? {
      break Some(status);
    }

    if started.elapsed() >= limit {
      // The group, not just the child: the measuring child's own child is the test binary.
      if let Ok(pid) = i32::try_from(child.id()) {
        // A group that is already gone is the goal, so a failure here changes nothing.
        killpg(Pid::from_raw(pid), Signal::SIGKILL).unwrap_or(());
      }

      drop(child.kill());
      child.wait()?;

      break None;
    }

    thread::sleep(POLL);
  };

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

/// Runs `binary` through `testguard measure` (`guard`, this program), the way cargo would: from the package's folder,
/// with its manifest variables, and with `threads` for libtest and rayon (0 leaves both unset: all cores).
///
/// A binary that cannot start, gives no result, or runs past `limit` is a failed [`JobResult`], never an error, so one
/// broken binary does not end the run and lose the passes of the others.
pub(crate) fn execute(
  guard: &Path,
  binary: &TestBinary,
  arguments: &[String],
  threads: usize,
  limit: Duration,
) -> JobResult {
  let mut command = Command::new(guard);

  command
    .arg("measure")
    .arg("--")
    .arg(&binary.executable)
    .args(arguments)
    .current_dir(&binary.manifest_dir)
    .env("CARGO_MANIFEST_DIR", &binary.manifest_dir)
    .env("CARGO_PKG_NAME", &binary.package);

  if threads > 0 {
    command
      .env("RUST_TEST_THREADS", threads.to_string())
      .env("RAYON_NUM_THREADS", threads.to_string());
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
      binary.key(),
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
        binary.key(),
        supervised.stderr
      ),
      false,
    ),
  }
}

#[cfg(test)]
mod tests;
