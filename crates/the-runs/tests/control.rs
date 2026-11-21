//! A request is acknowledged, a second process cannot open a live run, and the states of a live folder are told
//! apart.

mod common;

use std::path::Path;
use std::time::Duration;

use the_runs::RunsError;
use the_runs::control::{self, Control, Request};
use the_runs::live::{self, Live, Opened, State};
use the_store::{Cancel, Key, Store};

use common::{Checked, child_root, ready_then_wait, run_key, spawn_child, status};

/// Takes the run's lock, or fails.
fn mine(store: &Store, run: &Key) -> Result<Live, Box<dyn std::error::Error>> {
  match Live::open(store, run)? {
    Opened::Mine(live) => Ok(live),
    Opened::Busy(holder) => Err(format!("busy: {holder:?}").into()),
  }
}

#[test]
fn a_request_is_acknowledged() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("ack")?;
  let live = mine(&store, &run)?;
  live.write_status(&status(State::Running, 0, 0))?;

  // The trainer: polls between slices, parks on a pause, and answers each request in its status.
  let trainer = std::thread::spawn(move || -> Result<Vec<Request>, RunsError> {
    let mut control = Control::new(&live, Cancel::new())?;
    let mut seen = Vec::new();

    while seen.len() < 2 {
      let Some(request) = control.poll() else {
        std::thread::sleep(Duration::from_millis(5));
        continue;
      };

      seen.push(request);

      if request == Request::Pause {
        live.write_status(&status(State::Paused, 0, control.seen()))?;
        let next = control.park();
        seen.push(next);
        live.write_status(&status(State::Running, 0, control.seen()))?;
      }
    }

    Ok(seen)
  });

  let paused = control::request(&store, &run, Request::Pause, Duration::from_secs(20))?;
  let resumed = control::request(&store, &run, Request::Resume, Duration::from_secs(20))?;

  assert_eq!((paused.id, paused.state), (1, State::Paused));
  assert_eq!((resumed.id, resumed.state), (2, State::Running));
  assert_eq!(
    trainer.join().map_err(|_| "the trainer panicked")??,
    [Request::Pause, Request::Resume]
  );
  Ok(())
}

#[test]
fn a_set_cancel_is_a_stop_and_a_run_no_one_holds_takes_no_request() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("cancel")?;

  let live = mine(&store, &run)?;
  let cancel = Cancel::new();
  let mut control = Control::new(&live, cancel.clone())?;

  assert_eq!(control.poll(), None);
  cancel.cancel();
  assert_eq!(control.poll(), Some(Request::Stop));

  drop(live);
  let answer = control::request(&store, &run, Request::Stop, Duration::from_millis(50));
  assert!(matches!(answer, Err(RunsError::NotLive { .. })), "{answer:?}");
  Ok(())
}

#[test]
fn states_are_told_apart() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("states")?;
  let state = |store: &Store| live::observe(store, &run).map(|seen| seen.map(|seen| (seen.live, seen.state)));

  assert_eq!(state(&store)?, None, "no live folder");

  let held = mine(&store, &run)?;
  assert_eq!(state(&store)?, Some((true, State::Preparing)), "held, no status yet");

  for written in [State::Running, State::Paused] {
    held.write_status(&status(written, 0, 0))?;
    assert_eq!(state(&store)?, Some((true, written)), "live: the status says");
  }

  drop(held);
  assert_eq!(
    state(&store)?,
    Some((false, State::Stale)),
    "free while running: it crashed"
  );

  for (written, seen) in [
    (State::Stopped, State::Stopped),
    (State::Finished, State::Finished),
    (State::Failed, State::Failed),
  ] {
    mine(&store, &run)?.write_status(&status(written, 0, 0))?;
    assert_eq!(state(&store)?, Some((false, seen)), "free after {written:?}");
  }
  Ok(())
}

#[test]
fn a_second_process_cannot_open_a_live_run() -> Checked {
  let run = run_key("busy")?;

  if let Some(root) = child_root() {
    let store = Store::open(Path::new(&root))?;
    let _live = mine(&store, &run)?;
    ready_then_wait()?;

    return Ok(());
  }

  let root = tempfile::tempdir()?;
  let (mut child, ready) = spawn_child("a_second_process_cannot_open_a_live_run", root.path())?;

  let store = Store::open(root.path())?;
  let answer = Live::open(&store, &run)?;

  child.kill()?;
  child.wait()?;

  assert!(ready, "the child took the lock");
  match answer {
    Opened::Busy(holder) => assert_eq!(holder.pid, Some(child.id())),
    Opened::Mine(_) => return Err("a second process opened a live run".into()),
  }

  assert!(
    matches!(Live::open(&store, &run)?, Opened::Mine(_)),
    "free once the holder is gone"
  );
  Ok(())
}

#[test]
fn two_clients_at_once_are_each_answered_for_the_request_they_sent() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("two clients")?;
  let live = mine(&store, &run)?;
  live.write_status(&status(State::Running, 0, 0))?;

  // Made before any client writes: a request already in the file counts as answered, so a trainer that started late
  // would never answer it.
  let mut control = Control::new(&live, Cancel::new())?;

  // A slow trainer: it looks at the request file only every 200 ms and answers each request it reads.
  let trainer = std::thread::spawn(move || -> Result<Vec<Request>, RunsError> {
    let mut seen = Vec::new();
    let started = std::time::Instant::now();

    while seen.len() < 2 && started.elapsed() < Duration::from_secs(10) {
      std::thread::sleep(Duration::from_millis(200));

      if let Some(request) = control.poll() {
        seen.push(request);
        live.write_status(&status(State::Running, 0, control.seen()))?;
      }
    }

    Ok(seen)
  });

  let (seal, pause) = std::thread::scope(|scope| {
    let seal = scope.spawn(|| control::request(&store, &run, Request::Seal, Duration::from_secs(20)));
    let pause = scope.spawn(|| control::request(&store, &run, Request::Pause, Duration::from_secs(20)));

    (seal.join(), pause.join())
  });
  let seal = seal.map_err(|_| "a client panicked")??;
  let pause = pause.map_err(|_| "a client panicked")??;

  let mut seen = trainer.join().map_err(|_| "the trainer panicked")??;
  seen.sort_by_key(|request| format!("{request:?}"));

  assert_ne!(seal.id, pause.id, "two requests, two ids");
  assert_eq!(seen, [Request::Pause, Request::Seal], "the trainer read both");
  Ok(())
}

#[test]
fn a_start_waiting_on_a_lock_whose_folder_is_removed_holds_the_lock_its_folder_names() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("removed")?;

  // The waiting start must be in its retries when the folder goes; a round where it gave up first proves nothing.
  for _ in 0..5 {
    let held = mine(&store, &run)?;

    let waited = std::thread::scope(|scope| {
      let waiter = scope.spawn(|| Live::open(&store, &run));
      std::thread::sleep(Duration::from_millis(15));
      let removed = held.remove();

      (removed, waiter.join())
    });
    waited.0?;
    let opened = waited.1.map_err(|_| "the waiting start panicked")??;

    let Opened::Mine(live) = opened else { continue };

    assert!(
      live.dir().join("lock").exists(),
      "the lock it holds is the one its folder names"
    );
    assert!(
      matches!(Live::open(&store, &run)?, Opened::Busy(_)),
      "no other start can take it"
    );
    return Ok(());
  }

  Err("the waiting start never got the lock".into())
}
