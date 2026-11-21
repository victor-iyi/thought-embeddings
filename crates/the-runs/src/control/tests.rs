//! A parked trainer and a waiting sender wake at once on a cancel, a request or an answer from this process, and a
//! held send keeps every other client out until it is dropped.

use std::time::{Duration, Instant};

use the_store::{Cancel, Store};

use super::{CONTROL, Control, Request, Sent, request, send_held, send_paced};
use crate::error::RunsError;
use crate::event::Origin;
use crate::live::{self, State};
use crate::testing::{Attempt, Synthetic};

/// A re-read period no test waits out: only a wake ends these waits early.
const RAISED_PAUSE: Duration = Duration::from_secs(60);

/// How long a sender may wait for its answer.
const WAIT: Duration = Duration::from_secs(10);

/// What a wait that wakes must come back within.
const SOON: Duration = Duration::from_secs(2);

/// A live run and its store's folder.
fn live_run(seed: u64) -> Result<(tempfile::TempDir, Store, Attempt), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let attempt = Attempt::start(
    &store,
    &Synthetic {
      seed,
      ..Synthetic::default()
    },
  )?;
  attempt.live().write_status(&attempt.status(State::Paused))?;

  Ok((root, store, attempt))
}

#[test]
fn a_parked_trainer_stops_at_once_on_cancel() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, _store, attempt) = live_run(4_600)?;
  let cancel = Cancel::new();
  let mut control = Control::paced(attempt.live(), cancel.clone(), RAISED_PAUSE)?;

  let parked = std::thread::spawn(move || {
    let started = Instant::now();

    (control.park(), started.elapsed())
  });

  std::thread::sleep(Duration::from_millis(50));
  cancel.cancel();

  let (answer, waited) = parked.join().map_err(|_| "the parked thread panicked")?;

  assert_eq!(answer, Request::Stop);
  assert!(waited < SOON, "the cancel ended the park: {waited:?}");

  Ok(())
}

#[test]
fn an_in_process_request_wakes_a_parked_trainer() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, store, attempt) = live_run(4_601)?;
  let mut control = Control::paced(attempt.live(), Cancel::new(), RAISED_PAUSE)?;
  let run = attempt.run();

  let parked = std::thread::spawn(move || {
    let started = Instant::now();

    (control.park(), started.elapsed())
  });

  std::thread::sleep(Duration::from_millis(50));

  // No answer comes: the request is written, and the status read once.
  let sent = request(&store, &run, Request::Resume, Duration::ZERO);
  assert!(matches!(sent, Err(RunsError::NotAcknowledged { .. })), "{sent:?}");

  let (answer, waited) = parked.join().map_err(|_| "the parked thread panicked")?;

  assert_eq!(answer, Request::Resume);
  assert!(waited < SOON, "the request ended the park: {waited:?}");

  Ok(())
}

#[test]
fn an_in_process_ack_wakes_the_sender() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, store, attempt) = live_run(4_602)?;
  let run = attempt.run();
  let cancel = Cancel::new();
  let mut control = Control::paced(attempt.live(), cancel.clone(), RAISED_PAUSE)?;

  // The trainer: answers the first request it reads through `Live::write_status`.
  let trainer = std::thread::spawn(move || -> Result<(), String> {
    let started = Instant::now();

    while started.elapsed() < WAIT && !cancel.is_cancelled() {
      if control.poll().is_some() {
        let mut status = attempt.status(State::Paused);
        status.control_ack = control.seen();

        return attempt.live().write_status(&status).map_err(|error| error.to_string());
      }

      std::thread::sleep(Duration::from_millis(5));
    }

    Err("no request came".to_owned())
  });

  let started = Instant::now();
  let answered = send_paced(&store, &run, Request::Seal, Origin::Cli, WAIT, RAISED_PAUSE);
  let waited = started.elapsed();

  trainer.join().map_err(|_| "the trainer thread panicked")??;

  assert!(answered.is_ok(), "{answered:?}");
  assert!(waited < SOON, "the answer ended the wait: {waited:?}");

  Ok(())
}

#[test]
fn a_held_send_keeps_every_other_client_out_until_it_is_dropped() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, store, attempt) = live_run(4_603)?;
  let run = attempt.run();
  let file = attempt.live().dir().join(CONTROL);

  let held = send_held(&store, &run, Request::Pause, Origin::Dashboard)?;
  let id = held.id();

  // No turn is free: neither form sends anything, and each says so with id 0.
  let refused = send_held(&store, &run, Request::Stop, Origin::Cli);
  assert!(
    matches!(refused, Err(RunsError::NotAcknowledged { id: 0, .. })),
    "{refused:?}"
  );

  let refused = request(&store, &run, Request::Stop, Duration::from_millis(60));
  assert!(
    matches!(refused, Err(RunsError::NotAcknowledged { id: 0, .. })),
    "{refused:?}"
  );

  // A client that waits for its turn writes nothing while the turn is held.
  let waiting = {
    let store = store.clone();

    std::thread::spawn(move || request(&store, &run, Request::Stop, WAIT))
  };
  std::thread::sleep(Duration::from_millis(150));

  let on_file = live::read_json::<Sent>(&file)?.ok_or("no request file")?;
  assert_eq!(
    (on_file.id, on_file.request),
    (id, Request::Pause),
    "the held request is still the newest"
  );

  drop(held);

  // The trainer: answers the request the freed turn lets through.
  let started = Instant::now();
  let let_through = loop {
    if let Some(sent) = live::read_json::<Sent>(&file)?
      && sent.id > id
    {
      let mut status = attempt.status(State::Paused);
      status.control_ack = sent.id;
      attempt.live().write_status(&status)?;

      break sent;
    }

    if started.elapsed() >= WAIT {
      return Err("the waiting client never sent its request".into());
    }

    std::thread::sleep(Duration::from_millis(5));
  };

  let answered = waiting.join().map_err(|_| "the waiting client panicked")??;

  assert_eq!(let_through.request, Request::Stop);
  assert_eq!(answered.id, id + 1, "the next id, written once the turn was free");

  Ok(())
}
