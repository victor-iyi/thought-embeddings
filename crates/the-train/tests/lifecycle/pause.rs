//! Pause seals and parks and resume continues with dense sequence numbers; a stop publishes and leaves; an interrupt while the program is built keeps nothing.

use std::time::{Duration, Instant};

use the_runs::RunReader;
use the_runs::control::{self, Request};
use the_runs::event::{Event, Origin, Why};
use the_runs::live::{self, State};
use the_runs::probe::Fixed;
use the_runs::segment::chain::{self, Sides};
use the_store::Cancel;
use the_train::error::TrainError;
use the_train::lifecycle::{Lifecycle, Outcome, SelectionRule};
use the_train::recipe::Keep;
use the_train::testing::EPOCH;

use super::support::{
  CADENCE_UNITS, Checked, KINDS, NEVER, TOTAL, dense, exec, finished, last, record_card, run, run_of, states,
  stop_after, store,
};

#[test]
fn pause_at_an_arbitrary_unit_seals_and_parks_and_resume_continues_with_dense_seq() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    let trainer = {
      let store = store.clone();

      std::thread::spawn(move || -> Result<Outcome, TrainError> {
        let (exec, cancel) = (exec(Keep::Last), Cancel::new());
        let identity = run_of(&store, kind, SelectionRule::default())?;

        // No cadence state: the pause is the first state.
        Lifecycle::new(&store, &exec, &cancel)
          .with_cadence(Duration::from_secs(600))
          .with_probe(Box::new(Fixed::default()))
          .run(identity, |_| Ok(kind.program(Duration::from_millis(2))))
      })
    };

    let dir = live::folder(&store, &key)?;
    let started = Instant::now();

    while live::read_status(&dir).ok().flatten().is_none() {
      assert!(
        started.elapsed() < Duration::from_secs(30),
        "the trainer writes a heartbeat"
      );
      std::thread::sleep(Duration::from_millis(10));
    }

    std::thread::sleep(Duration::from_millis(100));

    let paused = control::send(&store, &key, Request::Pause, Origin::Cli, Duration::from_secs(10))?;
    assert_eq!(paused.state, State::Paused, "{kind:?}: a pause is answered once parked");

    let chain = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let head = chain.head().and_then(|link| link.segment.clone()).ok_or("a segment")?;
    assert_eq!(head.why, Why::Pause, "{kind:?}: the pause sealed a segment");
    assert!(head.state.is_some(), "{kind:?}: after a state");

    let before = live::read_status(&dir)?.ok_or("a status")?.units;
    std::thread::sleep(Duration::from_millis(200));
    let after = live::read_status(&dir)?.ok_or("a status")?;
    assert_eq!(
      (after.units, after.state),
      (before, State::Paused),
      "{kind:?}: parked, nothing moves"
    );

    let resumed = control::send(&store, &key, Request::Resume, Origin::Cli, Duration::from_secs(10))?;
    assert_eq!(resumed.state, State::Running);

    let run = finished(trainer.join().map_err(|_| "the trainer panicked")??)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
    assert!(dense(&store, &key)?, "{kind:?}: sequence numbers are dense");
    assert_eq!(record_card(&run)?["pauses"], 1);
    assert!(
      !RunReader::open(&store, &key, EPOCH)?.system().is_empty(),
      "{kind:?}: the probe's samples reach the system stream"
    );
  }

  Ok(())
}

#[test]
fn stop_publishes_and_leaves_and_the_same_call_ends_with_the_same_final_integer() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let cancel = Cancel::new();

    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::ZERO,
      Some(stop_after(1, cancel.clone())),
    )?;
    let Outcome::Stopped { unit, from, kept } = stopped else {
      return Err(format!("{kind:?}: not stopped: {stopped:?}").into());
    };
    assert_eq!(from, Origin::Signal, "a set cancel is a stop from a signal");
    assert!(kept, "{kind:?}: a stop after an update keeps a state");
    assert!(unit < TOTAL);

    let key = run_of(&store, kind, SelectionRule::default())?.key();
    assert_eq!(
      live::observe(&store, &key)?.map(|seen| seen.state),
      Some(State::Stopped)
    );

    let head = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let head = head.head().and_then(|link| link.segment.clone()).ok_or("a segment")?;
    assert_eq!(
      (head.why, head.state.map(|state| state.unit)),
      (Why::Stop, Some(unit)),
      "{kind:?}"
    );

    let run = finished(self::run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
    assert_eq!(card["lost_units"], 0, "{kind:?}: a stop loses nothing");
    assert_eq!(card["lineage"]["attempts"].as_array().map(Vec::len), Some(2));
    assert!(
      dense(&store, &key)?,
      "{kind:?}: sequence numbers are dense across attempts"
    );
    assert!(
      live::observe(&store, &key)?.is_none(),
      "{kind:?}: a finished run leaves no live folder"
    );
  }

  Ok(())
}

#[test]
fn an_interrupt_while_the_program_is_built_is_a_stop_that_keeps_nothing_and_writes_no_failure() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let cancel = Cancel::new();
    let identity = run_of(&store, kind, SelectionRule::default())?;
    let key = identity.key();

    // The interrupt lands while the attempt builds its program, which gives up as a cancelled preparation does.
    let stopped = Lifecycle::new(&store, &exec, &cancel)
      .with_cadence(NEVER)
      .with_unit_cadence(CADENCE_UNITS)
      .run(identity, |_| {
        cancel.cancel();

        Err(TrainError::Cancelled)
      })?;

    let Outcome::Stopped { unit, from, kept } = stopped else {
      return Err(format!("{kind:?}: not stopped: {stopped:?}").into());
    };
    assert_eq!(
      (unit, from, kept),
      (0, Origin::Signal, false),
      "{kind:?}: a stop from the signal, at no unit, that says it kept nothing"
    );
    assert_eq!(
      live::observe(&store, &key)?.map(|seen| seen.state),
      Some(State::Stopped),
      "{kind:?}: the heartbeat says stopped, not failed"
    );
    assert!(
      chain::read(&store, &key, EPOCH, Sides::Local)?.head().is_none(),
      "{kind:?}: nothing was sealed"
    );
    assert!(states(&store)?.is_empty(), "{kind:?}: no state was kept");

    let reader = RunReader::open(&store, &key, EPOCH)?;
    let events: Vec<&Event> = reader.lines().iter().map(|line| &line.line.event).collect();

    assert!(
      !events.iter().any(|event| matches!(event, Event::End { .. })),
      "{kind:?}: no `end` line, so no failure: {events:?}"
    );
    assert!(
      events.iter().any(|event| matches!(
        event,
        Event::Control {
          request: Request::Stop,
          from: Origin::Signal,
          state: State::Stopped
        }
      )),
      "{kind:?}: the stop is answered: {events:?}"
    );
    assert!(
      events
        .iter()
        .any(|event| matches!(event, Event::Note { text } if text.contains("nothing new was kept"))),
      "{kind:?}: the log says nothing was trained: {events:?}"
    );

    // The same command started again simply trains the run, to the result of one never interrupted.
    let run = finished(self::run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
    assert_eq!(record_card(&run)?["lost_units"], 0, "{kind:?}: nothing was lost");
    assert!(
      dense(&store, &key)?,
      "{kind:?}: sequence numbers are dense across attempts"
    );
  }

  Ok(())
}
