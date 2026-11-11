//! Interrupts end to end, with real signals; each promise is tested where nothing else yields the same outcome.
//!
//! - One interrupt during a command with no checkpoint lets it finish, then `the` exits 130: only the end of `main`
//!   remembers the interrupt (the report is saved, so the command ran to its end).
//! - A second interrupt exits 130 before that command finishes: only the handler's hard exit can do that (no report
//!   is saved).
//! - An interrupted `the ingest build` exits 130 and says a rerun does only the rest, rather than failing.
//!
//! Each test sends its first signal once the store exists, which `the` opens only after installing its handler. The
//! second signal waits for the first one's warning in the JSON log, so two signals never merge into one. Releasing the
//! telemetry guard before the hard exit is not proven here: the log's writer thread usually lands the warning first.
#![cfg(unix)]

mod common;

use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use common::results_file;
use the::store::Store;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// How long any one wait (startup, a log line, an exit) may take before the test gives up.
const PATIENCE: Duration = Duration::from_secs(60);

/// The warning the first interrupt logs.
const WARNING: &str = "interrupted: stopping at the next checkpoint";

// Generating and hashing this much keeps `the bench` busy for seconds after its store exists (2.1 s wall for the whole
// run in a debug build on an M-series Mac), far longer than one log line takes to land.
/// The `--mib` the bench tests ask for.
const BENCH_MIB: &str = "512";

// About 12 ms each with `--jobs 1` in a debug build (200 took 2.4 s on an M-series Mac), so the build is still
// running when the interrupt lands milliseconds after the store exists.
/// The fixture units the interrupted build is given.
const UNITS: u64 = 100;

/// Starts `the --store <store> --log-json <log> --color never -q <args>` with a cleaned environment, stderr piped.
fn spawn(store: &Path, log: &Path, args: &[&str]) -> std::io::Result<Child> {
  common::binary()
    .arg("--store")
    .arg(store)
    .arg("--log-json")
    .arg(log)
    .args(["--color", "never", "-q"])
    .args(args)
    .env_remove("THE_LOG")
    .env_remove("THE_STORE")
    .env_remove("THE_DATA")
    .stdout(Stdio::null())
    .stderr(Stdio::piped())
    .spawn()
}

/// Sends SIGINT to `child`.
fn interrupt(child: &Child) -> TestResult {
  let sent = Command::new("kill").args(["-INT", &child.id().to_string()]).status()?;
  assert!(sent.success(), "kill -INT");

  Ok(())
}

/// Waits until `ready` holds, failing (and killing `child`) if it exits first or [`PATIENCE`] runs out.
fn wait_for(child: &mut Child, what: &str, mut ready: impl FnMut() -> bool) -> TestResult {
  let started = Instant::now();

  while !ready() {
    if let Some(status) = child.try_wait()? {
      return Err(format!("the binary exited ({status:?}) before {what}").into());
    }

    if started.elapsed() > PATIENCE {
      child.kill()?;
      return Err(format!("the binary never reached {what}").into());
    }

    std::thread::sleep(Duration::from_millis(2));
  }

  Ok(())
}

/// Waits for `child` to exit and returns its status with its stderr, killing it and failing after [`PATIENCE`].
fn finish(child: &mut Child) -> Result<(ExitStatus, String), Box<dyn std::error::Error>> {
  let started = Instant::now();

  let status = loop {
    if let Some(status) = child.try_wait()? {
      break status;
    }

    if started.elapsed() > PATIENCE {
      child.kill()?;
      return Err("the binary did not exit".into());
    }

    std::thread::sleep(Duration::from_millis(5));
  };

  let mut stderr = String::new();

  if let Some(mut pipe) = child.stderr.take() {
    std::io::Read::read_to_string(&mut pipe, &mut stderr)?;
  }

  Ok((status, stderr))
}

/// Whether the JSON log at `log` holds the first interrupt's warning.
fn warned(log: &Path) -> bool {
  std::fs::read_to_string(log).is_ok_and(|events| {
    events
      .lines()
      .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
      .any(|event| event["level"] == "WARN" && event["message"].as_str().is_some_and(|m| m.starts_with(WARNING)))
  })
}

/// Whether `store` holds the `bench-latest` pin, which `the bench` sets as its very last step.
fn bench_saved(store: &Path) -> Result<bool, Box<dyn std::error::Error>> {
  Ok(
    Store::open(store)?
      .pins()?
      .iter()
      .any(|(name, _)| name == "bench-latest"),
  )
}

#[test]
fn one_interrupt_lets_a_command_without_checkpoints_finish_then_exits_130() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (store, log) = (dir.path().join("store"), dir.path().join("run.jsonl"));
  let mut child = spawn(&store, &log, &["bench", "--mib", BENCH_MIB, "--artifact-mib", "1"])?;
  wait_for(&mut child, "its store", || store.exists())?;
  interrupt(&child)?;

  let (status, stderr) = finish(&mut child)?;

  assert_eq!(status.code(), Some(130), "{status:?}: {stderr}");
  assert!(warned(&log), "the interrupt was caught, not fatal");

  assert!(
    bench_saved(&store)?,
    "bench has no checkpoint: it finished and saved its report"
  );

  Ok(())
}

#[test]
fn a_second_interrupt_exits_130_before_the_command_finishes() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (store, log) = (dir.path().join("store"), dir.path().join("run.jsonl"));
  let mut child = spawn(&store, &log, &["bench", "--mib", BENCH_MIB, "--artifact-mib", "1"])?;
  wait_for(&mut child, "its store", || store.exists())?;
  interrupt(&child)?;
  wait_for(&mut child, "the first interrupt's warning", || warned(&log))?;
  interrupt(&child)?;

  let (status, stderr) = finish(&mut child)?;

  assert_eq!(status.code(), Some(130), "{status:?}: {stderr}");

  assert!(
    !bench_saved(&store)?,
    "the second interrupt ended the run before the bench saved its report"
  );

  Ok(())
}

#[test]
fn an_interrupted_build_exits_130_keeps_its_finished_units_and_a_rerun_does_only_the_rest() -> TestResult {
  let dir = tempfile::tempdir()?;

  let (store, log, source) = (
    dir.path().join("store"),
    dir.path().join("run.jsonl"),
    dir.path().join("zuco1"),
  );

  std::fs::create_dir(&source)?;

  for n in 0..UNITS {
    std::fs::write(source.join(format!("resultsS{n:03}_NR.mat")), results_file("x"))?;
  }

  let source = source.to_str().ok_or("utf-8")?;
  let mut child = spawn(&store, &log, &["ingest", "build", "--source", source, "--jobs", "1"])?;
  wait_for(&mut child, "its store", || store.exists())?;
  interrupt(&child)?;

  let (status, stderr) = finish(&mut child)?;

  assert_eq!(status.code(), Some(130), "{status:?}: {stderr}");

  assert!(
    stderr.contains("interrupted: finished units are in the store; rerun to do only the rest"),
    "{stderr}"
  );

  let finished = std::fs::read_to_string(&log)?
    .lines()
    .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
    .find_map(|event| {
      (event["message"] == "cancelled; finished units are kept, a rerun does only the rest")
        .then(|| event["finished"].as_u64())
    })
    .flatten()
    .ok_or("the engine logged how many units finished")?;

  assert!(
    finished < UNITS,
    "the interrupt landed before the build ended ({finished} of {UNITS})"
  );

  let rerun = common::the(&store, &["--json", "ingest", "build", "--source", source])?;
  assert!(rerun.status.success(), "{}", common::text(&rerun.stderr));

  let summary: serde_json::Value = serde_json::from_slice(&rerun.stdout)?;
  // With `--jobs 1` one unit may be in flight when the interrupt lands; its parsed artifact is kept even though the
  // unit did not finish, so the rerun parses that one unit less. Nothing finished is redone.
  let rest = UNITS - finished;

  for step in ["parsed", "lowered"] {
    let done = summary[step].as_u64().ok_or(step)?;

    assert!(
      done <= rest && done + 1 >= rest,
      "the rerun {step} {done} units; {rest} had not finished"
    );
  }

  Ok(())
}
