//! The programs, runs, hooks and readers every module of this binary shares.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use the_runs::RunReader;
use the_runs::artifacts::{STATE_KIND, StateParams, read_json};
use the_runs::event::{Event, Why};
use the_store::{Artifact, Blob, Cancel, Key, Manifest, Store};
use the_train::error::TrainError;
use the_train::lifecycle::{FinishedRun, Hook, Lifecycle, Outcome, Point, Program, RunIdentity, SelectionRule, Unit};
use the_train::recipe::{Exec, Keep};
use the_train::testing::{Bandit, Counter, EPOCH, identity};

/// What a test returns.
pub(crate) type Checked = Result<(), Box<dyn std::error::Error>>;

/// How often a state is published in these tests, when they sleep.
pub(crate) const CADENCE: Duration = Duration::from_millis(20);

// Few seals, since each one publishes and syncs files; enough that a stop after the third seal still comes before
// the last unit.
/// Units between two cadence states, when they do not.
pub(crate) const CADENCE_UNITS: u64 = 120;

/// A time cadence no test reaches.
pub(crate) const NEVER: Duration = Duration::from_secs(600);

/// Units every run of these tests plans.
pub(crate) const TOTAL: u64 = 600;

/// Units between two evaluations.
pub(crate) const EVERY: u64 = 25;

/// The seed of the bandit's arms and draws.
pub(crate) const SEED: u64 = 11;

/// Set in a child process: the store root it works in.
pub(crate) const CHILD: &str = "LIFECYCLE_TEST_CHILD";

/// Set in a child process: the program it runs.
pub(crate) const KIND: &str = "LIFECYCLE_TEST_KIND";

/// Set in a child process that exits at a point: `cadence` (between its second cadence state and its segment) or
/// `end` (between its end state and its segment).
pub(crate) const EXIT_AT: &str = "LIFECYCLE_TEST_EXIT";

/// What a child prints once its attempt has started.
pub(crate) const READY: &str = "CHILD-READY";

/// The status a child exits with at its point.
pub(crate) const EXITED: i32 = 3;

/// The two programs every test runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
  /// `Counter`, evaluating with a value that rises to the last unit.
  Counter,
  /// `Bandit`.
  Bandit,
}

/// Both programs.
pub(crate) const KINDS: [Kind; 2] = [Kind::Counter, Kind::Bandit];

impl Kind {
  /// The run's name.
  pub(crate) fn name(self) -> &'static str {
    match self {
      Kind::Counter => "counter",
      Kind::Bandit => "bandit",
    }
  }

  /// The program's unit.
  pub(crate) fn unit(self) -> Unit {
    match self {
      Kind::Counter => Unit::Update,
      Kind::Bandit => Unit::EnvStep,
    }
  }

  /// The program, sleeping `sleep` per unit; the sleep is not part of its state.
  pub(crate) fn program(self, sleep: Duration) -> Box<dyn Program> {
    match self {
      Kind::Counter => Box::new(Counter::new(TOTAL).sleeping(sleep).evaluating(EVERY, TOTAL)),
      Kind::Bandit => Box::new(Bandit::new(SEED, TOTAL, EVERY).sleeping(sleep)),
    }
  }

  /// The `model.bpk` and `optim.bpk` the program holds once it has done every unit in one go.
  pub(crate) fn expected(self) -> (Vec<u8>, Vec<u8>) {
    match self {
      Kind::Counter => (Counter::model_after(TOTAL), Counter::optim_after(TOTAL)),
      Kind::Bandit => {
        let bandit = Bandit::new(SEED, TOTAL, EVERY);

        (bandit.final_model(), bandit.final_optim())
      }
    }
  }

  /// The kind a child's environment names.
  pub(crate) fn from_env() -> Result<Self, Box<dyn std::error::Error>> {
    match std::env::var(KIND)?.as_str() {
      "counter" => Ok(Kind::Counter),
      "bandit" => Ok(Kind::Bandit),
      other => Err(format!("no program is called {other}").into()),
    }
  }
}

/// A fresh store in a temporary folder.
pub(crate) fn store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  Ok((root, store))
}

/// Exec settings that keep `keep`.
pub(crate) fn exec(keep: Keep) -> Exec {
  let mut exec = Exec::default();
  exec.checkpoint.keep = keep;

  exec
}

/// The identity of `kind`'s run in `store`.
pub(crate) fn run_of(store: &Store, kind: Kind, rule: SelectionRule) -> Result<RunIdentity, TrainError> {
  identity(store, kind.name(), kind.unit(), rule)
}

/// Runs `kind` in `store`, sleeping `sleep` per unit, with `hook` at every point. A run that sleeps publishes states
/// every [`CADENCE`]; one that does not, every [`CADENCE_UNITS`] units.
pub(crate) fn run(
  store: &Store,
  kind: Kind,
  exec: &Exec,
  cancel: &Cancel,
  sleep: Duration,
  hook: Option<Hook<'_>>,
) -> Result<Outcome, TrainError> {
  let identity = run_of(store, kind, SelectionRule::default())?;
  let mut life = Lifecycle::new(store, exec, cancel);

  life = if sleep.is_zero() {
    life.with_cadence(NEVER).with_unit_cadence(CADENCE_UNITS)
  } else {
    life.with_cadence(CADENCE)
  };

  if let Some(hook) = hook {
    life = life.with_hook(hook);
  }

  life.run(identity, |_| Ok(kind.program(sleep)))
}

/// The run's record, or an error naming the outcome.
pub(crate) fn finished(outcome: Outcome) -> Result<FinishedRun, Box<dyn std::error::Error>> {
  match outcome {
    Outcome::Finished(run) => Ok(run),
    other => Err(format!("the run did not finish: {other:?}").into()),
  }
}

/// The `last/model.bpk` and `last/optim.bpk` a record kept (with `keep = "last"` or `"all"`).
pub(crate) fn last(run: &FinishedRun) -> Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
  let artifact = run.artifact();

  Ok((
    std::fs::read(artifact.path("last/model.bpk")?)?,
    std::fs::read(artifact.path("last/optim.bpk")?)?,
  ))
}

/// The most units a line of `artifact`'s compressed events file `name` carries.
pub(crate) fn most_units(artifact: &Artifact, name: &str) -> Result<u64, Box<dyn std::error::Error>> {
  let mut most = 0;

  for row in BufReader::new(Blob::open(artifact.path(name)?)?).lines() {
    if let Some(line) = the_runs::event::Line::parse(&row?)? {
      most = most.max(line.u);
    }
  }

  Ok(most)
}

/// The units each attempt's `resume` line in `run`'s log says it does again, by attempt.
pub(crate) fn resumed(store: &Store, run: &Key) -> Result<BTreeMap<u32, u64>, Box<dyn std::error::Error>> {
  let reader = RunReader::open(store, run, EPOCH)?;

  Ok(
    reader
      .lines()
      .iter()
      .filter_map(|line| match line.line.event {
        Event::Resume {
          attempt, lost_units, ..
        } => Some((attempt, lost_units)),
        _ => None,
      })
      .collect(),
  )
}

/// A hook that fails the run at the `nth` cadence state, after it is published and before its segment.
pub(crate) fn fail_at_cadence(nth: usize) -> Hook<'static> {
  let mut seen = 0;

  Box::new(move |point| {
    if let Point::StatePublished { why: Why::Cadence, .. } = point {
      seen += 1;

      if seen == nth {
        return Err(TrainError::Runs(the_runs::RunsError::Io {
          path: "segment".into(),
          source: std::io::Error::from_raw_os_error(5),
        }));
      }
    }

    Ok(())
  })
}

/// The record's card.
pub(crate) fn record_card(run: &FinishedRun) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
  Ok(read_json(run.artifact(), "card.json")?)
}

/// A hook that sets `cancel` once segment `ordinal` is sealed: the next slice answers it as a stop.
pub(crate) fn stop_after(ordinal: u64, cancel: Cancel) -> Hook<'static> {
  Box::new(move |point| {
    if point == (Point::Sealed { ordinal }) {
      cancel.cancel();
    }

    Ok(())
  })
}

/// Every `train.state` manifest of `store`, with its parameters.
pub(crate) fn states(store: &Store) -> Result<Vec<(Manifest, StateParams)>, Box<dyn std::error::Error>> {
  let mut found = Vec::new();

  for manifest in store.list()? {
    if manifest.recipe.kind == STATE_KIND {
      let params: StateParams = serde_json::from_value(manifest.recipe.params.clone())?;
      found.push((manifest, params));
    }
  }

  Ok(found)
}

/// Whether the non-lost lines of `run`'s log have dense sequence numbers from 0.
pub(crate) fn dense(store: &Store, run: &Key) -> Result<bool, Box<dyn std::error::Error>> {
  let reader = RunReader::open(store, run, EPOCH)?;
  let seqs: Vec<u64> = reader
    .lines()
    .iter()
    .filter(|line| !line.lost)
    .map(|line| line.line.seq)
    .collect();

  Ok(seqs.iter().copied().eq(0..u64::try_from(seqs.len())?))
}

/// Runs a child of this test binary on `root`, running `kind`, exiting at `exit` when given.
pub(crate) fn child(test: &str, root: &Path, kind: Kind, exit: Option<&str>) -> std::io::Result<Child> {
  let mut command = Command::new(std::env::current_exe()?);
  command
    .args([test, "--exact", "--nocapture", "--test-threads=1"])
    .env(CHILD, root)
    .env(KIND, kind.name())
    .env("THE_NO_DOTENV", "1")
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

  if let Some(exit) = exit {
    command.env(EXIT_AT, exit);
  }

  command.spawn()
}

/// The child's side: runs its program on the store its environment names, printing [`READY`] once started, and
/// exits with [`EXITED`] at the point [`EXIT_AT`] names.
pub(crate) fn child_main(root: &Path) -> Checked {
  let kind = Kind::from_env()?;
  let exit = std::env::var(EXIT_AT).ok();
  let store = Store::open(root)?;
  let exec = exec(Keep::Last);
  let cancel = Cancel::new();
  let mut cadences = 0;

  let hook: Hook<'_> = Box::new(move |point| {
    match (point, exit.as_deref()) {
      (Point::Started, _) => {
        println!("{READY}");
      }
      (Point::StatePublished { why: Why::Cadence, .. }, Some("cadence")) => {
        cadences += 1;

        if cadences == 2 {
          std::process::exit(EXITED);
        }
      }
      (Point::StatePublished { why: Why::End, .. }, Some("end")) => std::process::exit(EXITED),
      _ => {}
    }

    Ok(())
  });

  // A child that exits at a point is driven by its hook: no sleep, a cadence in units. A child that is killed from
  // outside has only the seal it is asked for, and works slowly enough to be killed well before its last unit.
  let identity = run_of(&store, kind, SelectionRule::default())?;
  let life = Lifecycle::new(&store, &exec, &cancel)
    .with_cadence(NEVER)
    .with_hook(hook);
  let outcome = if std::env::var_os(EXIT_AT).is_some() {
    life
      .with_unit_cadence(CADENCE_UNITS)
      .run(identity, |_| Ok(kind.program(Duration::ZERO)))?
  } else {
    life.run(identity, |_| Ok(kind.program(Duration::from_millis(5))))?
  };

  println!("{outcome:?}");

  Ok(())
}

/// Waits for a child's [`READY`] line.
pub(crate) fn ready(child: &mut Child) -> Result<(), Box<dyn std::error::Error>> {
  let stdout = child.stdout.take().ok_or("the child's output")?;
  let mut lines = BufReader::new(stdout).lines();

  if lines.any(|line| line.is_ok_and(|line| line.contains(READY))) {
    // Keep reading in the background, so the child never blocks on a full pipe.
    std::thread::spawn(move || lines.for_each(drop));

    return Ok(());
  }

  Err("the child did not start".into())
}
