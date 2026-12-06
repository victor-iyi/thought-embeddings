//! A follower sees every line once, in `seq` order, and says how many reads it made.

use std::time::Duration;

use the_store::{Cancel, Store};

use super::{Following, RunFollower};
use crate::reader::RunReader;
use crate::testing::{Attempt, EPOCH, Synthetic};

/// The lines the writer adds while the follower reads.
const FOLLOW_LINES: u64 = 10_000;

/// How long the writer waits between two lines.
const FOLLOW_PACE: Duration = Duration::from_micros(100);

/// How long one wait of the follower may last: far beyond the run's length, so each wait returns on news.
const FOLLOW_LIMIT: Duration = Duration::from_secs(10);

#[test]
fn a_follower_of_a_10k_line_run_sees_each_line_once_and_counts_its_reads() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 4_000,
      ..Synthetic::default()
    },
  )?;
  let run = attempt.run();
  let mut follower = RunFollower::open(&store, &run)?;

  let writer = std::thread::spawn(move || -> Result<(), String> {
    for _ in 0..FOLLOW_LINES {
      attempt.work(1).map_err(|error| error.to_string())?;
      std::thread::sleep(FOLLOW_PACE);
    }

    attempt.finish().map(drop).map_err(|error| error.to_string())
  });

  let cancel = Cancel::new();
  let mut seen = Vec::new();

  loop {
    let news = follower.wait(FOLLOW_LIMIT, &cancel)?;
    seen.extend(news.lines.iter().map(|read| (read.line.seq, read.attempt)));

    if matches!(news.following, Following::Ended(_)) {
      break;
    }
  }

  writer.join().map_err(|_| "the writer thread panicked")??;

  let whole: Vec<(u64, u32)> = RunReader::open(&store, &run, EPOCH)?
    .lines()
    .iter()
    .map(|read| (read.line.seq, read.attempt))
    .collect();

  println!(
    "journey/follow-10k: {} reads for {FOLLOW_LINES} lines written",
    follower.reads()
  );

  assert!(seen.windows(2).all(|pair| pair[0].0 <= pair[1].0), "in `seq` order");
  assert_eq!(seen, whole, "every line once, as the finished run reads");
  assert!(seen.len() as u64 >= FOLLOW_LINES);

  Ok(())
}

/// A tick no test waits out: only a wake ends these waits early.
const RAISED_TICK: Duration = Duration::from_secs(60);

/// What a wait that wakes must come back within.
const SOON: Duration = Duration::from_secs(2);

/// A live run, its store's folder, and a follower that has read every line it holds so far.
fn followed(seed: u64) -> Result<(tempfile::TempDir, Attempt, RunFollower), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let attempt = Attempt::start(
    &store,
    &Synthetic {
      seed,
      ..Synthetic::default()
    },
  )?;
  let mut follower = RunFollower::open(&store, &attempt.run())?.with_tick(RAISED_TICK);

  assert!(!follower.poll()?.lines.is_empty(), "the lines the run holds come first");

  Ok((root, attempt, follower))
}

#[test]
fn a_local_follower_wakes_on_a_written_line_before_its_tick() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, mut attempt, mut follower) = followed(4_010)?;

  let writer = std::thread::spawn(move || -> Result<Attempt, String> {
    std::thread::sleep(Duration::from_millis(100));
    attempt.work(1).map_err(|error| error.to_string())?;

    Ok(attempt)
  });

  let started = std::time::Instant::now();
  let news = follower.wait(FOLLOW_LIMIT, &Cancel::new())?;
  let waited = started.elapsed();

  let _attempt = writer.join().map_err(|_| "the writer thread panicked")??;

  assert_eq!(news.lines.len(), 1, "the written line");
  assert!(waited < SOON, "woken by the write, not the tick: {waited:?}");

  Ok(())
}

#[test]
fn a_cancel_wakes_a_waiting_follower_at_once() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, _attempt, mut follower) = followed(4_011)?;
  let cancel = Cancel::new();

  let canceller = std::thread::spawn({
    let cancel = cancel.clone();

    move || {
      std::thread::sleep(Duration::from_millis(50));
      cancel.cancel();
    }
  });

  let started = std::time::Instant::now();
  let news = follower.wait(FOLLOW_LIMIT, &cancel)?;
  let waited = started.elapsed();

  canceller.join().map_err(|_| "the canceller thread panicked")?;

  assert!(news.lines.is_empty());
  assert_eq!(news.following, Following::Live);
  assert!(waited < SOON, "the cancel ended the wait: {waited:?}");

  Ok(())
}

#[cfg(debug_assertions)]
#[test]
fn a_follower_wait_on_a_runtime_worker_is_refused_in_debug() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, _attempt, mut follower) = followed(4_012)?;

  let worker = std::thread::spawn(move || {
    the_store::io::mark_runtime_thread();

    follower.wait(Duration::ZERO, &Cancel::new()).map(drop)
  });

  assert!(
    worker.join().is_err(),
    "a blocking wait on a runtime thread panics in debug builds"
  );

  Ok(())
}
