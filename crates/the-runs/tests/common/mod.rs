//! What the crate's test binaries share: run keys, statuses, tier stores, child processes, and an attempt driven the
//! way every start and seal drives one.

// Each test binary compiles this module on its own and uses only some of it.
#![allow(dead_code, reason = "each test binary uses a subset of these helpers")]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde_json::json;
use the_runs::RunsError;
use the_runs::artifacts::{StatePart, publish_state, run_recipe};
use the_runs::attempt::{self, Seal, Sealed};
use the_runs::event::{Event, ScalarName, Why};
use the_runs::journal::EventSink;
use the_runs::live::{self, Live, Opened, State, Status};
use the_runs::pins::Keep;
use the_runs::segment::Joined;
use the_runs::testing;
use the_store::{Artifact, DirTier, Key, Store, StoreError};

/// What every test returns.
pub type Checked = Result<(), Box<dyn std::error::Error>>;

/// The numerics epoch the runs these helpers key are keyed by.
pub const EPOCH: &str = "test-epoch";

/// Set in a child process: the store root it works in.
const CHILD: &str = "RUNS_TEST_CHILD";

/// What a child prints once it is ready.
const READY: &str = "CHILD-READY";

/// A run's key, by name.
pub fn run_key(name: &str) -> Result<Key, StoreError> {
  Ok(run_recipe(&json!({ "name": name }), &[], EPOCH)?.key())
}

/// A status in `state` at `units`, answering `control_ack`, with this process as the trainer.
pub fn status(state: State, units: u64, control_ack: u64) -> Status {
  Status {
    state,
    units,
    total: None,
    rate: None,
    eta_s: None,
    heartbeat: 0,
    segment: None,
    state_key: None,
    control_ack,
    pid: std::process::id(),
    host: live::host_name().to_owned(),
    device: None,
  }
}

/// A store at `root` on the tier folder `drive`.
pub fn tiered(root: &Path, drive: &Path) -> Result<Store, StoreError> {
  Ok(Store::open(root)?.with_remote(DirTier::open(drive)?))
}

/// The names in a store's `quarantine/` folder; none when it does not exist.
pub fn quarantine(store: &Store) -> Result<Vec<String>, std::io::Error> {
  let dir = store.root().join("quarantine");

  if !dir.exists() {
    return Ok(Vec::new());
  }

  let mut names = std::fs::read_dir(dir)?
    .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
    .collect::<Result<Vec<_>, _>>()?;
  names.sort();

  Ok(names)
}

/// The store root a child process works in; `None` in the test process itself.
pub fn child_root() -> Option<OsString> {
  std::env::var_os(CHILD)
}

/// In a child: says it is ready, then waits to be killed.
///
/// # Errors
///
/// The child's output cannot be written.
pub fn ready_then_wait() -> std::io::Result<()> {
  println!("{READY}");
  std::io::stdout().flush()?;
  std::thread::sleep(Duration::from_secs(120));

  Ok(())
}

/// Runs the test `test` of this binary again as a child working in the store at `root`; returns it, and whether it
/// said it was ready before its output ended.
///
/// # Errors
///
/// The child cannot be started.
pub fn spawn_child(test: &str, root: &Path) -> Result<(Child, bool), Box<dyn std::error::Error>> {
  let mut child = Command::new(std::env::current_exe()?)
    .args([test, "--exact", "--nocapture", "--test-threads=1"])
    .env(CHILD, root)
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .spawn()?;

  let stdout = child.stdout.take().ok_or("the child's output")?;
  let ready = BufReader::new(stdout)
    .lines()
    .map_while(Result::ok)
    .any(|line| line.contains(READY));

  Ok((child, ready))
}

/// An attempt in progress: its lock, where it joined, and its journal.
pub struct Attempting {
  /// The run's lock.
  pub live: Live,
  /// Where it joined.
  pub joined: Joined,
  /// Its journal.
  pub sink: EventSink,
}

/// Starts an attempt of `run`, keyed by [`EPOCH`], the way every start does ([`attempt::begin`]), reading the chain
/// from `store` and writing into `local`.
///
/// # Errors
///
/// The run is busy, and the errors of [`attempt::begin`].
pub fn start(store: &Store, local: &Store, run: &Key) -> Result<Attempting, Box<dyn std::error::Error>> {
  start_in(store, local, run, EPOCH)
}

/// [`start`], for a run keyed by `epoch`.
///
/// # Errors
///
/// As [`start`].
pub fn start_in(
  store: &Store,
  local: &Store,
  run: &Key,
  epoch: &str,
) -> Result<Attempting, Box<dyn std::error::Error>> {
  let Opened::Mine(live) = Live::open(store, run)? else {
    return Err("the run is busy".into());
  };

  let begun = attempt::begin(store, local, &live, epoch, |_| {
    testing::open_file(*run, env!("CARGO_CRATE_NAME"), "test:0", epoch)
  })?;

  Ok(Attempting {
    live,
    joined: begun.joined,
    sink: begun.sink,
  })
}

/// Writes one scalars line at `unit`; returns its `seq`.
///
/// # Errors
///
/// The journal's errors.
#[expect(
  clippy::cast_precision_loss,
  reason = "the units of a synthetic run are far below 2^52"
)]
pub fn work(attempt: &mut Attempting, unit: u64) -> Result<u64, RunsError> {
  let scalars = BTreeMap::from([(ScalarName::new("loss/total")?, 1.0 / (unit as f64 + 1.0))]);

  attempt.sink.emit(
    unit,
    Event::Scalars {
      epoch: None,
      v: scalars,
    },
  )
}

/// The `state` event of a full state at `unit`.
pub fn state_event(state: &Artifact, unit: u64) -> Event {
  Event::State {
    state: state.manifest.key,
    output: state.manifest.output,
    weights: state.manifest.output,
    unit,
    part: StatePart::Full,
    bytes: state.manifest.total_bytes(),
    wall_ms: 0,
    why: Why::Cadence,
  }
}

/// Publishes a full state at `unit` into `local`, writes its `state` line, and seals a segment after it
/// ([`attempt::seal`]).
///
/// # Errors
///
/// The errors of the writers and the pins.
pub fn seal(local: &Store, attempt: &mut Attempting, unit: u64) -> Result<Sealed, Box<dyn std::error::Error>> {
  let run = *attempt.live.run();
  let files = vec![("model.bpk".to_owned(), unit.to_le_bytes().to_vec())];
  let (state, _) = publish_state(
    local,
    &run,
    unit,
    &attempt.joined.attempt,
    StatePart::Full,
    EPOCH,
    files,
    &json!({ "unit": unit }),
  )?;

  attempt.sink.emit(unit, state_event(&state, unit))?;

  let seal = Seal {
    why: Why::Cadence,
    unit,
    state: Some(&state),
    best: None,
    keep: Keep::Best,
  };

  Ok(attempt::seal(
    local,
    &mut attempt.joined,
    &mut attempt.sink,
    EPOCH,
    &seal,
  )?)
}
