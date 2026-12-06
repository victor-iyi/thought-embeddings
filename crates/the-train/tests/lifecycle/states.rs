//! A finished run is a hit, pins move with each seal, a best rides with the next state, and the states of an attempt stay under their bound.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use the_runs::AttemptId;
use the_runs::artifacts::StateParams;
use the_runs::live::{self, State};
use the_runs::pins::{self, Pin};
use the_runs::segment::chain::{self, Sides};
use the_store::{Cancel, Key, Manifest};
use the_train::error::TrainError;
use the_train::lifecycle::{Hook, Outcome, Point, SelectionRule, StatePart};
use the_train::recipe::Keep;
use the_train::testing::EPOCH;

use super::support::{CADENCE, Checked, KINDS, Kind, exec, finished, run, run_of, states, stop_after, store};

#[test]
fn a_finished_run_is_a_hit_with_no_work() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Best);

    let first = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let keys = store.keys()?;

    let again = run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?;
    let Outcome::Hit(found) = again else {
      return Err(format!("{kind:?}: not a hit: {again:?}").into());
    };

    assert_eq!(found.artifact().manifest.output, first.artifact().manifest.output);
    assert_eq!(store.keys()?, keys, "{kind:?}: nothing was published");
    assert!(
      live::observe(&store, &first.key())?.is_none(),
      "{kind:?}: no live folder"
    );

    let listed = the_runs::list(&store)?;
    assert_eq!(
      (listed.len(), listed[0].state),
      (1, State::Finished),
      "{kind:?}: listed as finished"
    );
    assert!(
      listed[0].selection.is_some(),
      "{kind:?}: with the selected evaluation's whole metric"
    );
  }

  Ok(())
}

#[test]
fn pins_move_with_each_seal_and_keep_best_leaves_only_the_record_and_the_bill() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let key = run_of(&store, kind, SelectionRule::default())?.key();
    let seen = Arc::new(Mutex::new(Vec::new()));

    let hook: Hook<'static> = {
      let (store, seen) = (store.clone(), Arc::clone(&seen));

      Box::new(move |point| {
        if let Point::Sealed { ordinal } = point {
          let chain = chain::read(&store, &key, EPOCH, Sides::Local).map_err(TrainError::from)?;
          let head = chain.head().cloned();
          let pinned = |pin: Pin| store.pinned(&pin.name(&key)).ok().flatten();

          let state = head.as_ref().and_then(|link| link.state()).map(|state| state.key);
          let best = chain
            .links
            .iter()
            .rev()
            .find_map(|link| link.best().map(|best| best.key));

          if let Ok(mut seen) = seen.lock() {
            seen.push((
              ordinal,
              pinned(Pin::Head) == head.map(|link| link.key),
              pinned(Pin::Last) == state,
              pinned(Pin::Best) == best,
              pinned(Pin::Inputs).is_some(),
            ));
          }
        }

        Ok(())
      })
    };

    let run = finished(run(
      &store,
      kind,
      &exec(Keep::Best),
      &Cancel::new(),
      Duration::ZERO,
      Some(hook),
    )?)?;

    let seen = seen.lock().map_err(|_| "the hook's record")?.clone();
    assert!(seen.len() >= 2, "{kind:?}: several segments: {seen:?}");

    for (ordinal, head, last, best, inputs) in seen {
      assert!(
        head && last && best && inputs,
        "{kind:?}: at segment {ordinal} the pins name the chain"
      );
    }

    let names: BTreeSet<String> = pins::of_run(&store, &run.key())?
      .into_iter()
      .map(|(name, _)| name)
      .collect();
    let wanted = BTreeSet::from([Pin::Record.name(&key), Pin::Inputs.name(&key)]);
    assert_eq!(names, wanted, "{kind:?}: the record and the bill, nothing else");
  }

  Ok(())
}

#[test]
fn a_best_rides_with_the_next_state_weights_only_and_states_stay_under_the_bound() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Best);
    let cancel = Cancel::new();
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    let started = Instant::now();
    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::from_millis(1),
      Some(stop_after(4, cancel.clone())),
    )?;
    let elapsed = started.elapsed();
    assert!(matches!(stopped, Outcome::Stopped { .. }), "{kind:?}: {stopped:?}");

    rode(&chain::read(&store, &key, EPOCH, Sides::Local)?, kind);

    let first = states(&store)?;

    for (manifest, params) in &first {
      let names: Vec<&str> = manifest.files.iter().map(|file| file.path.as_str()).collect();
      assert_eq!(
        names.contains(&"optim.bpk"),
        params.part == StatePart::Full,
        "{kind:?}: a weights state holds no optimiser"
      );
    }

    // One attempt: at most ceil(seconds / cadence) + requests + 1 states of each part; the stop is the one request.
    let bound = usize::try_from(elapsed.as_nanos().div_ceil(CADENCE.as_nanos()))? + 1 + 1;
    let count =
      |states: &[(Manifest, StateParams)], part: StatePart| states.iter().filter(|s| s.1.part == part).count();
    assert!(
      count(&first, StatePart::Full) <= bound,
      "{kind:?}: full states under {bound}"
    );
    assert!(
      count(&first, StatePart::Weights) <= bound,
      "{kind:?}: weights states under {bound}"
    );

    let run = finished(self::run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let after = states(&store)?;

    // The counter's value rises at every evaluation, so it makes a best between almost every two states; a bandit's
    // settles after a few evaluations, and one may land on a state. Checked on the chain the second attempt extends:
    // it states by units, so a slow machine cannot make every unit a state, as the first attempt's clock cadence can.
    let ridden = rode(&chain::read(&store, &key, EPOCH, Sides::Local)?, kind);

    if kind == Kind::Counter {
      assert!(
        ridden > 0,
        "{kind:?}: a best made between two states rode with the next one"
      );
    }

    let earlier: BTreeSet<Key> = first.iter().map(|(manifest, _)| manifest.key).collect();
    let attempts: BTreeSet<AttemptId> = first.iter().map(|(_, params)| params.attempt).collect();
    let added: Vec<_> = after
      .iter()
      .filter(|(manifest, _)| !earlier.contains(&manifest.key))
      .collect();

    assert_eq!(attempts.len(), 1, "{kind:?}: the first attempt's states are its own");
    assert!(!added.is_empty(), "{kind:?}: the second attempt adds states");
    assert!(
      added.iter().all(|(_, params)| !attempts.contains(&params.attempt)),
      "{kind:?}: and reuses none of the first's"
    );
    assert_eq!(
      after.len() - added.len(),
      first.len(),
      "{kind:?}: the first attempt's states are all still there"
    );
    assert_eq!(run.key(), key);
  }

  Ok(())
}

/// Checks that every best in `chain` rides, weights only, with a full state of the same or a later unit, and counts
/// the ones made before their state's unit.
fn rode(chain: &chain::Chain, kind: Kind) -> usize {
  let mut count = 0;

  for link in &chain.links {
    if let (Some(best), Some(state)) = (link.best(), link.state()) {
      assert_eq!((best.part, state.part), (StatePart::Weights, StatePart::Full));
      assert!(
        best.unit <= state.unit,
        "{kind:?}: a best holds an earlier unit than the state it rides with"
      );
      count += usize::from(best.unit < state.unit);
    }
  }

  count
}
