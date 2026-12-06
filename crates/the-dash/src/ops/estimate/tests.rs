//! Tests of the training estimate: what it reads, what it skips, and what it says with nothing to read.

use the_runs::list::RunSummary;
use the_runs::live::State;
use the_store::Key;

use super::{Asked, duration, estimate};

/// A run of `berger/arm/zuco1` held out on `held` with `seed`, in `state` on `device`, that trained `seconds`.
fn run(arm: &str, held: &str, seed: u64, state: State, device: &str, seconds: u64) -> RunSummary {
  let mut bytes = [0; 32];
  bytes[..8].copy_from_slice(&seed.to_le_bytes());
  bytes[8..8 + held.len().min(24)].copy_from_slice(&held.as_bytes()[..held.len().min(24)]);

  let mut summary = RunSummary::bare(Key::from_bytes(bytes), state);
  summary.experiment = "berger".to_owned();
  summary.arm = arm.to_owned();
  summary.dataset = "zuco1".to_owned();
  summary.held_out = held.to_owned();
  summary.seed = seed;
  summary.device = device.to_owned();
  summary.started_unix_ms = 1_000_000;
  summary.updated_unix_ms = 1_000_000 + seconds * 1000;
  summary.total = Some(1960);

  summary
}

/// One berger run of `arm` on each `(held, seed)`, on `device`, `workers` at once.
fn asked(arm: &str, runs: &[(&str, u64)], device: Option<&str>, workers: usize) -> Asked {
  Asked {
    experiment: "berger".to_owned(),
    dataset: "zuco1".to_owned(),
    runs: runs
      .iter()
      .map(|&(held, seed)| (arm.to_owned(), held.to_owned(), seed))
      .collect(),
    device: device.map(str::to_owned),
    workers,
  }
}

/// A run is reckoned from the finished runs like it on its own device, by their median.
#[test]
fn a_run_is_reckoned_from_the_finished_runs_like_it_on_its_device() {
  let runs = [
    run("base", "ZAB", 42, State::Finished, "metal:0", 1173),
    run("base", "ZAB", 43, State::Finished, "metal:0", 1251),
    run("base", "ZDM", 42, State::Finished, "flex:0", 9000),
  ];

  let estimate = estimate(&asked("base", &[("ZPH", 42)], Some("metal:0"), 1), &runs);

  assert_eq!(
    estimate.seconds,
    Some(1212.0),
    "the median of the two metal runs, not the CPU one"
  );
  assert_eq!(estimate.range, Some([1173.0, 1251.0]));
  assert!(estimate.basis.contains("2 finished runs"), "{}", estimate.basis);
}

/// A matrix skips the runs the store holds finished and spreads the rest over its workers.
#[test]
fn a_matrix_skips_finished_runs_and_spreads_the_rest_over_its_workers() {
  let runs = [
    run("base", "ZAB", 42, State::Finished, "metal:0", 1200),
    run("base", "ZPH", 42, State::Failed, "metal:0", 1),
  ];

  let estimate = estimate(&asked("base", &[("ZAB", 42), ("ZPH", 42), ("ZDM", 42)], None, 2), &runs);

  assert_eq!((estimate.pending, estimate.done, estimate.workers), (2, 1, 2));
  assert_eq!(estimate.seconds, Some(1200.0), "two runs of 1200 s on two workers");
}

/// With no run finished, a live one's rate over a run's planned updates gives a first reading.
#[test]
fn a_live_run_gives_its_rate_when_none_has_finished() {
  let mut live = run("base", "ZAB", 42, State::Running, "metal:0", 60);
  live.rate = Some(2.0);
  live.done = 120;

  let estimate = estimate(&asked("base", &[("ZPH", 42)], Some("metal:0"), 1), &[live]);

  assert_eq!(estimate.seconds, Some(980.0), "1960 updates at 2 a second");
  assert!(estimate.basis.contains("first reading"), "{}", estimate.basis);
}

/// With nothing like it in the store, the estimate gives no number and says why.
#[test]
fn with_nothing_to_read_it_says_so_and_gives_no_number() {
  let runs = [
    run("fixed", "ZAB", 42, State::Finished, "metal:0", 1200),
    run("base", "ZAB", 42, State::Failed, "metal:0", 1),
  ];

  let estimate = estimate(&asked("base", &[("ZPH", 42)], Some("metal:0"), 1), &runs);

  assert_eq!(estimate.seconds, None);
  assert!(estimate.basis.starts_with("No berger/base run"), "{}", estimate.basis);
}

/// A job whose every run is finished already trains nothing.
#[test]
fn every_run_finished_trains_nothing() {
  let runs = [run("base", "ZAB", 42, State::Finished, "metal:0", 1200)];

  let estimate = estimate(&asked("base", &[("ZAB", 42)], Some("metal:0"), 1), &runs);

  assert_eq!((estimate.seconds, estimate.pending, estimate.done), (Some(0.0), 0, 1));
}

/// A duration reads in seconds, minutes or hours and minutes.
#[test]
fn a_duration_reads_in_seconds_minutes_or_hours() {
  assert_eq!(duration(45.2), "45 s");
  assert_eq!(duration(1212.0), "20 min");
  assert_eq!(duration(3.0 * 3600.0 + 300.0), "3 h 05 min");
}
