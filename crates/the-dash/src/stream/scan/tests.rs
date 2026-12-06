//! The incremental scan: one changed run is read again alone, something new reads the whole list, and after any
//! script of changes the scan equals a full listing.

use std::time::{Duration, Instant};

use the_runs::list::State;
use the_runs::testing::{self, Attempt, Ending, Synthetic};
use the_store::{Key, Store};

use super::{FULL_EVERY, Rescanned, Scanner};
use crate::stream::counts;

/// What every test returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

/// Runs of the scanned store.
const SCANNED_RUNS: u64 = 10;

/// Changes the equality script makes.
const CHANGES: usize = 30;

/// A run that ended as `ending`, told apart by `seed`.
fn spec(seed: u64, ending: Ending) -> Synthetic {
  Synthetic {
    seed,
    ending,
    ..Synthetic::default()
  }
}

/// Rewrites `run`'s heartbeat with the bytes it holds: a new file under the same name, as every heartbeat is.
fn rewrite_status(store: &Store, run: &Key) -> Checked {
  let path = the_runs::live::folder(store, run)?.join("status.json");
  let bytes = std::fs::read(&path)?;
  the_store::write_replacing(&path, &bytes, false)?;

  Ok(())
}

/// Points `run`'s `best` pin at what its first pin names: a pin moved, the summary the same.
fn move_pin(store: &Store, run: &Key) -> Checked {
  let id = the_runs::pins::id(run);
  let named = store
    .pins_with_prefix(&format!("run.{id}"))?
    .first()
    .map(|(_, key)| *key)
    .ok_or("the run has a pin")?;
  store.pin(&format!("run.{id}.best"), &named)?;

  Ok(())
}

/// The scan's summaries and a full listing, each as JSON.
fn both(
  scanner: &Scanner,
  store: &Store,
) -> Result<(serde_json::Value, serde_json::Value), Box<dyn std::error::Error>> {
  Ok((
    serde_json::to_value(scanner.summaries())?,
    serde_json::to_value(the_runs::list(store)?)?,
  ))
}

#[test]
fn one_changed_run_is_resummarised_alone() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut runs = Vec::new();

  for index in 0..SCANNED_RUNS {
    let ending = if index % 2 == 0 {
      Ending::Finished
    } else {
      Ending::Stopped
    };
    runs.push(testing::run(&store, &spec(1710 + index, ending))?);
  }

  let mut scanner = Scanner::new();
  let start = Instant::now();
  let at = |seconds: u64| start + Duration::from_secs(seconds);

  assert_eq!(
    scanner.next(&store, start)?,
    Rescanned {
      summarised: runs.len(),
      full: true
    },
    "the first scan reads the whole list"
  );
  assert_eq!(scanner.next(&store, at(1))?.summarised, 0, "nothing changed");

  rewrite_status(&store, &runs[1])?;
  assert_eq!(
    scanner.next(&store, at(2))?,
    Rescanned {
      summarised: 1,
      full: false
    },
    "a heartbeat written again"
  );

  move_pin(&store, &runs[0])?;
  assert_eq!(
    scanner.next(&store, at(3))?,
    Rescanned {
      summarised: 1,
      full: false
    },
    "a pin moved"
  );

  let just_before = (start + FULL_EVERY)
    .checked_sub(Duration::from_millis(1))
    .ok_or("a clock past its start")?;
  let before = scanner.next(&store, just_before)?;
  assert!(!before.full, "just before the full listing is due");

  assert_eq!(
    scanner.next(&store, start + FULL_EVERY)?,
    Rescanned {
      summarised: runs.len(),
      full: true
    },
    "a full listing every {FULL_EVERY:?}"
  );

  let (incremental, listed) = both(&scanner, &store)?;
  assert_eq!(incremental, listed);

  println!(
    "the scans of {SCANNED_RUNS} runs read {:?} run summaries",
    counts::rows_of(store.root())
  );

  Ok(())
}

#[test]
fn a_new_run_or_a_new_plan_forces_a_full_listing() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  testing::run(&store, &spec(1740, Ending::Stopped))?;

  let mut scanner = Scanner::new();
  let start = Instant::now();
  scanner.next(&store, start)?;

  // A run known by its pins alone: its id is new.
  testing::run(&store, &spec(1741, Ending::Finished))?;
  assert!(scanner.next(&store, start)?.full, "a new run id");
  assert!(!scanner.next(&store, start)?.full, "then nothing new");

  // A run with a live folder.
  testing::run(&store, &spec(1742, Ending::Failed))?;
  assert!(scanner.next(&store, start)?.full, "a new live folder");

  testing::plan(&store, &[spec(1743, Ending::Pending)])?;
  assert!(scanner.next(&store, start)?.full, "a new plan");
  assert!(!scanner.next(&store, start)?.full, "then nothing new");

  let (incremental, listed) = both(&scanner, &store)?;
  assert_eq!(incremental, listed);

  Ok(())
}

#[test]
fn a_removed_live_folder_resummarises_that_run_only() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let runs = (0..3)
    .map(|index| testing::run(&store, &spec(1750 + index, Ending::Stopped)))
    .collect::<Result<Vec<_>, _>>()?;

  let mut scanner = Scanner::new();
  let start = Instant::now();
  scanner.next(&store, start)?;

  std::fs::remove_dir_all(the_runs::live::folder(&store, &runs[1])?)?;

  assert_eq!(
    scanner.next(&store, start)?,
    Rescanned {
      summarised: 1,
      full: false
    }
  );

  let (incremental, listed) = both(&scanner, &store)?;
  assert_eq!(incremental, listed, "the run reads as a listing reads it");

  Ok(())
}

/// The live attempts of the equality script, by name.
#[derive(Default)]
struct Live {
  /// Each attempt, with the spec it runs.
  attempts: Vec<(Synthetic, Attempt)>,
}

impl Live {
  /// Starts a new attempt of `spec`.
  fn start(&mut self, store: &Store, spec: Synthetic) -> Checked {
    let attempt = Attempt::start(store, &spec)?;
    self.attempts.push((spec, attempt));

    Ok(())
  }

  /// The attempt of seed `seed`.
  fn of(&mut self, seed: u64) -> Result<&mut Attempt, Box<dyn std::error::Error>> {
    self
      .attempts
      .iter_mut()
      .find(|(spec, _)| spec.seed == seed)
      .map(|(_, attempt)| attempt)
      .ok_or_else(|| format!("no attempt of seed {seed}").into())
  }

  /// Takes the attempt of seed `seed` out.
  fn take(&mut self, seed: u64) -> Result<Attempt, Box<dyn std::error::Error>> {
    let at = self
      .attempts
      .iter()
      .position(|(spec, _)| spec.seed == seed)
      .ok_or_else(|| format!("no attempt of seed {seed}"))?;

    Ok(self.attempts.remove(at).1)
  }

  /// Writes a heartbeat of the attempt of seed `seed` in `state`.
  fn beat(&mut self, seed: u64, state: State) -> Checked {
    // A heartbeat names its time in milliseconds: one apart, so each says something new.
    std::thread::sleep(Duration::from_millis(2));
    let attempt = self.of(seed)?;
    attempt.live().write_status(&attempt.status(state))?;

    Ok(())
  }

  /// Stops the attempt of seed `seed` as a trainer stops: a heartbeat that says so, then the lock let go.
  fn stop(&mut self, seed: u64) -> Checked {
    self.beat(seed, State::Stopped)?;
    drop(self.take(seed)?);

    Ok(())
  }
}

#[test]
fn the_incremental_scan_equals_a_full_listing() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut live = Live::default();
  let mut scanner = Scanner::new();

  // A clock that never moves: only what changed makes a scan read, never the timer.
  let start = Instant::now();
  let mut changes = 0;
  let mut fulls = 0;
  let mut check = |scanner: &mut Scanner, what: &str| -> Checked {
    let rescanned = scanner.next(&store, start)?;
    let (incremental, listed) = both(scanner, &store)?;

    assert_eq!(incremental, listed, "after change {changes}: {what}");
    changes += 1;
    fulls += usize::from(rescanned.full);

    Ok(())
  };

  check(&mut scanner, "nothing yet")?;

  let stopped = testing::run(&store, &spec(1760, Ending::Stopped))?;
  check(&mut scanner, "a stopped run")?;

  live.start(&store, spec(1761, Ending::Finished))?;
  check(&mut scanner, "start")?;
  live.of(1761)?.work(3)?;
  check(&mut scanner, "lines")?;
  live.beat(1761, State::Running)?;
  check(&mut scanner, "heartbeat")?;
  live.of(1761)?.seal(the_runs::event::Why::Cadence)?;
  check(&mut scanner, "seal")?;
  live.beat(1761, State::Running)?;
  check(&mut scanner, "heartbeat after the seal")?;

  live.start(&store, spec(1762, Ending::Finished))?;
  check(&mut scanner, "a second start")?;
  live.beat(1762, State::Paused)?;
  check(&mut scanner, "paused")?;
  live.stop(1761)?;
  check(&mut scanner, "stop")?;
  live.beat(1762, State::Running)?;
  check(&mut scanner, "running again")?;

  testing::plan(&store, &[spec(1763, Ending::Pending)])?;
  check(&mut scanner, "new plan")?;

  live.take(1762)?.finish()?;
  check(&mut scanner, "finish with a record")?;

  std::fs::remove_dir_all(the_runs::live::folder(&store, &stopped)?)?;
  check(&mut scanner, "removed folder")?;

  live.start(&store, spec(1764, Ending::Finished))?;
  check(&mut scanner, "a third start")?;
  live.of(1764)?.seal(the_runs::event::Why::Cadence)?;
  check(&mut scanner, "its seal")?;
  live.beat(1764, State::Running)?;
  check(&mut scanner, "its heartbeat")?;

  let finished = testing::run(&store, &spec(1765, Ending::Finished))?;
  check(&mut scanner, "a finished run")?;
  move_pin(&store, &finished)?;
  check(&mut scanner, "a pin moved")?;

  live.stop(1764)?;
  check(&mut scanner, "a second stop")?;
  std::fs::remove_dir_all(the_runs::live::folder(
    &store,
    &testing::key(&spec(1764, Ending::Finished))?,
  )?)?;
  check(&mut scanner, "its folder removed")?;

  testing::plan(&store, &[spec(1766, Ending::Pending), spec(1767, Ending::Pending)])?;
  check(&mut scanner, "a second plan")?;

  live.start(&store, spec(1768, Ending::Finished))?;
  check(&mut scanner, "a fourth start")?;
  live.beat(1768, State::Running)?;
  check(&mut scanner, "its heartbeat")?;
  live.beat(1768, State::Paused)?;
  check(&mut scanner, "paused")?;
  live.beat(1768, State::Running)?;
  check(&mut scanner, "running")?;
  live.of(1768)?.work(2)?;
  live.of(1768)?.seal(the_runs::event::Why::Cadence)?;
  check(&mut scanner, "lines and a seal")?;
  live.take(1768)?.finish()?;
  check(&mut scanner, "finished")?;

  let failed = testing::run(&store, &spec(1769, Ending::Failed))?;
  check(&mut scanner, "a failed run")?;
  rewrite_status(&store, &failed)?;
  check(&mut scanner, "its heartbeat written again")?;

  assert_eq!(changes, CHANGES, "the script's changes");
  assert!(
    fulls < CHANGES,
    "not every scan read the whole list: {fulls} of {CHANGES}"
  );

  Ok(())
}
