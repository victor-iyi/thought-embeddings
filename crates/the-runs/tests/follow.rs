//! A refresh reads only what is new and then holds what a fresh reading holds, across a seal and a finish; a follower
//! sees every line of a run another thread writes once, in `seq` order, and ends with it; a cancel ends a wait; a
//! follower that waits for a taker opens a run once it has a log, and reads on into the next attempt of a run that
//! ended, each line once.

mod common;

use std::time::{Duration, Instant};

use the_runs::event::Why;
use the_runs::list::State;
use the_runs::probe::SystemSample;
use the_runs::reader::{Following, RunFollower, Source};
use the_runs::testing::{Attempt, Synthetic};
use the_runs::{RunReader, RunsError};
use the_store::{Cancel, Key, Store};

use common::{Checked, EPOCH, run_key, seal, start, work};

/// One line as a reading gives it: `seq`, attempt, lost, where it was read, and its bytes.
type Read = (u64, u32, bool, Source, Vec<u8>);

/// Every line and every sample time a reader holds, and how many samples came from the live folder.
fn held(reader: &RunReader) -> Result<(Vec<Read>, Vec<f64>, usize), RunsError> {
  let lines = reader
    .lines()
    .iter()
    .map(|read| Ok((read.line.seq, read.attempt, read.lost, read.source, read.line.encode()?)))
    .collect::<Result<_, RunsError>>()?;
  let samples = reader.system().iter().map(|sample| sample.t).collect();

  Ok((lines, samples, reader.live_samples()))
}

/// A system sample at `t`.
fn sample(t: f64) -> SystemSample {
  SystemSample {
    t,
    cpu: Some(0.5),
    ram: None,
    pressure: None,
    dev: Vec::new(),
    feed: None,
  }
}

#[test]
fn a_refresh_across_a_seal_reads_only_what_is_new_and_holds_what_a_fresh_reading_holds() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 950,
      ..Synthetic::default()
    },
  )?;
  let run = attempt.run().to_hex();

  attempt.sample(&sample(0.0))?;
  attempt.work(2)?;

  let mut reader = the_runs::open(&store, &run)?;
  let before = reader.lines().len();

  // Lines the reader read from the live folder, and lines it never saw there, go into one segment.
  attempt.work(3)?;
  attempt.sample(&sample(1.0))?;
  attempt.seal(Why::Cadence)?;
  attempt.work(2)?;
  attempt.sample(&sample(2.0))?;

  let refreshed = reader.refresh(&store)?;
  let fresh = the_runs::open(&store, &run)?;

  assert!(!refreshed.reread, "the same attempt only appended");
  assert_eq!(held(&reader)?, held(&fresh)?, "what a fresh reading holds");
  assert_eq!(
    refreshed.added.len(),
    fresh.lines().len() - before,
    "the lines added are the new ones"
  );
  assert!(
    refreshed
      .added
      .windows(2)
      .all(|pair| pair[0].line.seq <= pair[1].line.seq),
    "in `seq` order"
  );
  assert!(reader.refresh(&store)?.added.is_empty(), "nothing new, nothing added");

  // A finish publishes the record: the run is read again whole, and still reads as a fresh reading does.
  let key = attempt.finish()?;
  let finished = reader.refresh(&store)?;

  assert!(finished.reread);
  assert_eq!(reader.record(), Some(&key));
  assert_eq!(held(&reader)?, held(&the_runs::open(&store, &run)?)?);
  Ok(())
}

#[test]
fn a_follower_sees_every_line_once_in_seq_order_across_seals_and_ends_with_the_run() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("followed")?;
  let mut attempt = start(&store, &store, &run)?;
  work(&mut attempt, 0)?;
  attempt.sink.flush()?;

  let mut follower = RunFollower::open(&store, &run)?;

  let writer = std::thread::spawn({
    let store = store.clone();

    move || -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
      for unit in 1..=60 {
        work(&mut attempt, unit).map_err(|error| error.to_string())?;

        if unit % 15 == 0 {
          seal(&store, &mut attempt, unit).map_err(|error| error.to_string())?;
        }

        attempt.sink.flush().map_err(|error| error.to_string())?;
        std::thread::sleep(Duration::from_millis(5));
      }

      attempt.sink.close().map_err(|error| error.to_string())?;
      drop(attempt.live);

      Ok(())
    }
  });

  let cancel = Cancel::new();
  let started = Instant::now();
  let mut seen = Vec::new();
  let mut ended = None;

  while ended.is_none() && started.elapsed() < Duration::from_secs(60) {
    let batch = follower.wait(Duration::from_secs(5), &cancel)?;
    seen.extend(batch.lines.iter().map(|read| read.line.seq));

    if let Following::Ended(state) = batch.following {
      ended = Some(state);
    }
  }

  writer
    .join()
    .map_err(|_| "the writer panicked")?
    .map_err(|error| error.to_string())?;

  let fresh = RunReader::open(&store, &run, EPOCH)?;
  let every: Vec<u64> = fresh.lines().iter().map(|read| read.line.seq).collect();

  assert_eq!(ended, Some(State::Stale), "it ends when no trainer holds the run");
  assert_eq!(seen, every, "every line once, in `seq` order");
  assert_eq!(
    follower.poll()?.following,
    Following::Ended(State::Stale),
    "and stays ended"
  );
  Ok(())
}

#[test]
fn a_follower_of_a_run_that_finishes_ends_finished_with_every_line_once() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 951,
      ..Synthetic::default()
    },
  )?;
  let run: Key = attempt.run();

  let mut follower = RunFollower::open(&store, &run)?;
  let first = follower.poll()?;
  assert_eq!(first.following, Following::Live);

  attempt.work(3)?;
  attempt.seal(Why::Cadence)?;
  attempt.work(2)?;
  attempt.finish()?;

  let last = follower.wait(Duration::from_secs(5), &Cancel::new())?;
  assert_eq!(last.following, Following::Ended(State::Finished));

  let mut seen: Vec<(u64, u32)> = first
    .lines
    .iter()
    .chain(&last.lines)
    .map(|read| (read.line.seq, read.attempt))
    .collect();
  let mut every: Vec<(u64, u32)> = the_runs::open(&store, &run.to_hex())?
    .lines()
    .iter()
    .map(|read| (read.line.seq, read.attempt))
    .collect();
  seen.sort_unstable();
  every.sort_unstable();

  assert_eq!(seen, every, "every line of the finished run, once");
  Ok(())
}

#[test]
fn a_cancel_ends_a_wait_on_a_live_run_that_writes_nothing() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("quiet")?;
  let attempt = start(&store, &store, &run)?;
  attempt.sink.flush()?;

  let mut follower = RunFollower::open(&store, &run)?;
  assert!(!follower.poll()?.lines.is_empty(), "the `open` line comes first");

  let cancel = Cancel::new();
  let started = Instant::now();

  let batch = std::thread::scope(|scope| {
    scope.spawn(|| {
      std::thread::sleep(Duration::from_millis(100));
      cancel.cancel();
    });

    follower.wait(Duration::from_secs(60), &cancel)
  })?;

  assert!(batch.lines.is_empty());
  assert_eq!(batch.following, Following::Live);
  assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());

  drop(attempt);
  Ok(())
}

#[test]
fn a_follower_waiting_for_a_taker_opens_a_run_once_it_has_a_log_and_refuses_without_one() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("awaited")?;
  let cancel = Cancel::new();

  assert!(
    RunFollower::open_taken(&store, &run, &cancel, || false).is_err(),
    "no log and no taker: the open's own refusal"
  );

  let (opened, attempt) = std::thread::scope(|scope| {
    let starter = scope.spawn(|| -> Result<_, String> {
      std::thread::sleep(Duration::from_millis(100));
      let attempt = start(&store, &store, &run).map_err(|error| error.to_string())?;
      attempt.sink.flush().map_err(|error| error.to_string())?;

      Ok(attempt)
    });

    let opened = RunFollower::open_taken(&store, &run, &cancel, || true);

    (opened, starter.join())
  });

  let attempt = attempt.map_err(|_| "the starter panicked")??;

  assert!(opened?.is_some(), "opened once the taker wrote its log");

  drop(attempt);
  Ok(())
}

#[test]
fn a_follower_waiting_for_a_taker_reads_on_into_the_next_attempt_each_line_once() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("taken")?;

  // The first attempt ends before the follower opens: the run reads as ended.
  let mut first = start(&store, &store, &run)?;
  work(&mut first, 0)?;
  work(&mut first, 1)?;
  seal(&store, &mut first, 1)?;
  first.sink.close()?;
  drop(first.live);

  let cancel = Cancel::new();
  let mut follower = RunFollower::open_taken(&store, &run, &cancel, || true)?.ok_or("cancelled")?;

  let writer = std::thread::spawn({
    let store = store.clone();

    move || -> Result<(), String> {
      std::thread::sleep(Duration::from_millis(600));
      let mut attempt = start(&store, &store, &run).map_err(|error| error.to_string())?;

      for unit in 2..=20 {
        work(&mut attempt, unit).map_err(|error| error.to_string())?;
        attempt.sink.flush().map_err(|error| error.to_string())?;
        std::thread::sleep(Duration::from_millis(5));
      }

      attempt.sink.close().map_err(|error| error.to_string())?;
      drop(attempt.live);

      Ok(())
    }
  });

  let started = Instant::now();
  let mut seen = Vec::new();
  let mut ended = None;

  while ended.is_none() && started.elapsed() < Duration::from_secs(60) {
    let batch = follower.wait_taken(Duration::from_secs(5), &cancel, || !writer.is_finished())?;
    seen.extend(batch.lines.iter().map(|read| (read.line.seq, read.attempt)));

    if let Following::Ended(state) = batch.following {
      ended = Some(state);
    }
  }

  writer.join().map_err(|_| "the writer panicked")??;

  let every: Vec<(u64, u32)> = RunReader::open(&store, &run, EPOCH)?
    .lines()
    .iter()
    .map(|read| (read.line.seq, read.attempt))
    .collect();
  let attempts: std::collections::BTreeSet<u32> = every.iter().map(|(_, attempt)| *attempt).collect();
  seen.sort_unstable();
  let mut sorted = every.clone();
  sorted.sort_unstable();

  assert_eq!(
    ended,
    Some(State::Stale),
    "it ends once no taker is left and no trainer holds the run"
  );
  assert!(attempts.len() >= 2, "both attempts wrote: {attempts:?}");
  assert_eq!(seen, sorted, "every line of both attempts, once");
  Ok(())
}
