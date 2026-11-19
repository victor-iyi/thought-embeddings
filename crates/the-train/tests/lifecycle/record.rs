//! The record counts the units every attempt did again, and a later attempt on an empty chain writes its resume line.

use std::time::Duration;

use the_runs::RunReader;
use the_runs::event::Event;
use the_runs::segment::chain::{self, Sides};
use the_store::{Cancel, Store};
use the_train::lifecycle::{Outcome, SelectionRule};
use the_train::recipe::Keep;
use the_train::testing::EPOCH;

use super::support::{
  Checked, KINDS, exec, fail_at_cadence, finished, last, record_card, resumed, run, run_of, stop_after, store,
};

#[test]
fn the_record_counts_the_units_every_attempt_did_again_over_three_attempts() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    // Attempt 1 seals one segment, then fails after its second cadence state: that work is lost.
    let failed = run(
      &store,
      kind,
      &exec,
      &Cancel::new(),
      Duration::ZERO,
      Some(fail_at_cadence(2)),
    );
    assert!(failed.is_err(), "{kind:?}: the first attempt fails");

    // Attempt 2 restores the first segment's state, seals one segment and stops.
    let head = chain::read(&store, &key, EPOCH, Sides::Local)?
      .head()
      .map(|link| link.ordinal)
      .ok_or("a head")?;
    let cancel = Cancel::new();
    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::ZERO,
      Some(stop_after(head + 1, cancel.clone())),
    )?;
    assert!(matches!(stopped, Outcome::Stopped { .. }), "{kind:?}: {stopped:?}");

    // Attempt 3 finishes.
    let run = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;
    let resumed = resumed(&store, &key)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final state");
    assert_eq!(
      resumed.keys().copied().collect::<Vec<_>>(),
      [2, 3],
      "{kind:?}: two attempts resumed"
    );
    assert!(resumed[&2] > 0, "{kind:?}: the failure lost work");
    assert_eq!(
      card["lost_units"].as_u64(),
      Some(resumed.values().sum()),
      "{kind:?}: the record's count is the sum of what each attempt said it did again"
    );
  }

  Ok(())
}

#[test]
fn a_later_attempt_on_an_empty_chain_writes_its_resume_line() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    // The first attempt fails at its first cadence state, before any segment.
    let failed = run(
      &store,
      kind,
      &exec,
      &Cancel::new(),
      Duration::ZERO,
      Some(fail_at_cadence(1)),
    );
    assert!(failed.is_err(), "{kind:?}: the first attempt fails");
    assert!(
      chain::read(&store, &key, EPOCH, Sides::Local)?.links.is_empty(),
      "{kind:?}: the chain is empty"
    );

    let run = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;
    let resumed = resumed(&store, &key)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final state");
    assert!(
      resumed.get(&2).is_some_and(|&lost| lost > 0),
      "{kind:?}: the second attempt's resume line counts the lost work: {resumed:?}"
    );
    assert_eq!(card["lost_units"].as_u64(), resumed.get(&2).copied());
    assert!(
      RunReader::open(&store, &key, EPOCH)?
        .lines()
        .iter()
        .any(|line| !line.lost && matches!(&line.line.event, Event::Open(open) if open.attempt == 2)),
      "{kind:?}: the record's log still names the run's recipe"
    );
  }

  Ok(())
}

#[test]
fn the_record_counts_an_attempt_that_sealed_nothing_from_the_tail_the_finishing_attempt_keeps() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    // Attempt 1 seals one segment and fails; attempt 2 fails before its first segment, so only its journal tail holds
    // its `resume` line, and the finishing attempt's first segment keeps that tail.
    for nth in [2, 1] {
      let failed = run(
        &store,
        kind,
        &exec,
        &Cancel::new(),
        Duration::ZERO,
        Some(fail_at_cadence(nth)),
      );
      assert!(failed.is_err(), "{kind:?}: the attempt fails");
    }

    // Read from the live folder before the tail is sealed away.
    let before = resumed(&store, &key)?;
    let second = |store: &Store| -> Result<Vec<_>, Box<dyn std::error::Error>> {
      let mut lines = Vec::new();

      for line in RunReader::open(store, &key, EPOCH)?.lines() {
        if line.attempt == 2 {
          lines.push((line.line.seq, line.lost, line.line.encode()?));
        }
      }

      Ok(lines)
    };
    let second_before = second(&store)?;

    let run = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;
    let after = resumed(&store, &key)?;
    let links = chain::read(&store, &key, EPOCH, Sides::Local)?.links;
    let sealers: Vec<u32> = links
      .iter()
      .filter_map(|link| link.attempt().map(|attempt| attempt.number))
      .collect();
    let kept = links.iter().any(|link| {
      link
        .segment
        .as_ref()
        .is_some_and(|file| file.attempt.number == 3 && file.lost.contains(&2))
    });

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final state");
    assert!(!sealers.contains(&2), "{kind:?}: attempt 2 sealed nothing: {sealers:?}");
    assert!(kept, "{kind:?}: a segment of attempt 3 keeps attempt 2's tail");
    assert!(before.get(&2).is_some_and(|&lost| lost > 0), "{kind:?}: {before:?}");
    assert_eq!(
      card["lost_units"].as_u64(),
      Some(before[&2] + after[&3]),
      "{kind:?}: the record counts attempt 2's resume line from the kept tail: {before:?} {after:?}"
    );

    // The finished run's history still holds attempt 2's lines, its `resume` line included, now marked lost: the same
    // lines the live reader showed, and the units their `resume` lines count are the card's.
    let second_after = second(&store)?;
    let unmarked = |lines: &[(u64, bool, Vec<u8>)]| -> Vec<(u64, Vec<u8>)> {
      lines.iter().map(|(seq, _, bytes)| (*seq, bytes.clone())).collect()
    };

    assert!(
      !second_after.is_empty(),
      "{kind:?}: attempt 2's lines are read after the finish"
    );
    assert!(second_after.iter().all(|line| line.1), "{kind:?}: every one is lost");
    assert_eq!(
      unmarked(&second_after),
      unmarked(&second_before),
      "{kind:?}: the lines the live reader showed"
    );
    assert_eq!(
      after.get(&2),
      before.get(&2),
      "{kind:?}: attempt 2's `resume` line is read after the finish"
    );
    assert_eq!(
      card["lost_units"].as_u64(),
      Some(after.values().sum()),
      "{kind:?}: the card counts the units of the `resume` lines the history holds: {after:?}"
    );
  }

  Ok(())
}
