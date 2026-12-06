//! Pause, park, resume, stop and seal lose nothing, and a kill loses at most the stretch since the last state; a kill
//! between a state and its segment resumes to the same final integer and never ends superseded; `the runs rm` and the
//! same call again finish a run, also when its first segments are gone; a best rides with the next state, weights
//! only; the states of an attempt stay under their bound; pins move; a finished run is a hit. Every test runs with
//! both `Counter` and `Bandit`, two programs that use no tensor. Tests driven by hooks run with no sleep and a cadence
//! in units; only the tests that catch a run from outside (pause, kill, busy) or bound its states in time sleep.

#![expect(
  clippy::result_large_err,
  reason = "a program's build closure returns the crate's `TrainError`, as `Lifecycle::run` takes it"
)]

mod pause;
mod record;
mod repair;
mod selection;
mod states;
mod support;
mod text;

use std::path::Path;
use std::time::{Duration, Instant};

use the_runs::RunReader;
use the_runs::control::{self, Request};
use the_runs::event::{Event, Origin};
use the_runs::live::State;
use the_runs::reader::Source;
use the_runs::segment::chain::{self, Sides};
use the_store::Cancel;
use the_train::lifecycle::{Outcome, SelectionRule};
use the_train::recipe::Keep;
use the_train::testing::EPOCH;

use support::{
  CHILD, Checked, EXITED, KINDS, child, child_main, exec, finished, last, most_units, ready, record_card, run, run_of,
  store,
};

#[test]
fn a_kill_loses_at_most_the_stretch_since_the_last_state_and_a_live_run_is_busy() -> Checked {
  if let Some(root) = std::env::var_os(CHILD) {
    return child_main(Path::new(&root));
  }

  for kind in KINDS {
    let (root, store) = store()?;
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    let mut trainer = child(
      "a_kill_loses_at_most_the_stretch_since_the_last_state_and_a_live_run_is_busy",
      root.path(),
      kind,
      None,
    )?;
    ready(&mut trainer)?;

    let busy = run(&store, kind, &exec(Keep::Last), &Cancel::new(), Duration::ZERO, None)?;
    let Outcome::Busy(holder) = busy else {
      return Err(format!("{kind:?}: not busy: {busy:?}").into());
    };
    assert_eq!(holder.pid, Some(trainer.id()), "{kind:?}: the holder is the child");

    // One sealed state, then work past it in the journal on disk, then a kill.
    let sealed = control::send(&store, &key, Request::Seal, Origin::Cli, Duration::from_secs(10))?;
    assert_eq!(sealed.state, State::Running);

    let head = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let head_unit = head
      .head()
      .and_then(|link| link.state())
      .map(|state| state.unit)
      .ok_or("a state")?;
    let waiting = Instant::now();

    while !RunReader::open(&store, &key, EPOCH)?
      .lines()
      .iter()
      .any(|line| line.source == Source::Journal && line.line.u > head_unit)
    {
      assert!(
        waiting.elapsed() < Duration::from_secs(30),
        "{kind:?}: the child works past its state"
      );
      std::thread::sleep(Duration::from_millis(10));
    }

    trainer.kill()?;
    trainer.wait()?;

    let run = finished(self::run(
      &store,
      kind,
      &exec(Keep::Last),
      &Cancel::new(),
      Duration::ZERO,
      None,
    )?)?;
    let card = record_card(&run)?;
    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");

    let chain = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let tail = chain
      .links
      .iter()
      .find(|link| link.segment.as_ref().is_some_and(|segment| segment.lost == [1]))
      .ok_or("a segment keeps the lost tail")?;
    let kept = store.get(&tail.key)?.ok_or("the segment keeping the tail")?;
    let tail_unit = most_units(&kept, "lost/attempt-1.jsonl.zst")?;

    let lost = card["lost_units"].as_u64().ok_or("lost units")?;
    assert!(tail_unit > head_unit, "{kind:?}: the tail holds work past the state");
    assert_eq!(
      lost,
      tail_unit - head_unit,
      "{kind:?}: exactly the work since the state is lost"
    );
  }

  Ok(())
}

#[test]
fn a_kill_between_a_state_and_its_segment_resumes_to_the_same_final_integer() -> Checked {
  if let Some(root) = std::env::var_os(CHILD) {
    return child_main(Path::new(&root));
  }

  for (kind, at) in KINDS.into_iter().flat_map(|kind| [(kind, "cadence"), (kind, "end")]) {
    let (root, store) = store()?;

    let mut trainer = child(
      "a_kill_between_a_state_and_its_segment_resumes_to_the_same_final_integer",
      root.path(),
      kind,
      Some(at),
    )?;
    let status = trainer.wait()?;
    assert_eq!(
      status.code(),
      Some(EXITED),
      "{kind:?}: the child exits at its point ({at})"
    );

    let outcome = run(&store, kind, &exec(Keep::Last), &Cancel::new(), Duration::ZERO, None)?;
    let run = finished(outcome)?;
    assert_eq!(
      last(&run)?,
      kind.expected(),
      "{kind:?}: the same final model after a kill at {at}"
    );

    let reader = RunReader::open(&store, &run.key(), EPOCH)?;
    let resumed = reader
      .lines()
      .iter()
      .any(|line| matches!(line.line.event, Event::Resume { .. }));
    assert!(
      resumed,
      "{kind:?}: a second attempt joined the chain after a kill at {at}"
    );
  }

  Ok(())
}
