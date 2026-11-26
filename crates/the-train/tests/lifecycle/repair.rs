//! `the runs rm`, a collection, a missing state and another store's segment: the same call finds the chain again and finishes.

use std::time::Duration;

use the_runs::pins::{self, Pin};
use the_runs::segment::chain::{self, Sides};
use the_runs::upload::Lost;
use the_store::{Cancel, DirTier, GcOptions, Store};
use the_train::lifecycle::{Hook, Lifecycle, Outcome, Point, SelectionRule, Supersession};
use the_train::recipe::Keep;
use the_train::testing::EPOCH;

use super::support::{
  CADENCE, Checked, KINDS, dense, exec, finished, last, record_card, run, run_of, stop_after, store,
};

#[test]
fn rm_on_a_stopped_run_and_the_same_call_find_the_chain_by_its_keys_and_finish() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let cancel = Cancel::new();
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::ZERO,
      Some(stop_after(1, cancel.clone())),
    )?;
    assert!(matches!(stopped, Outcome::Stopped { .. }), "{kind:?}: {stopped:?}");

    let forgot = pins::forget(&store, &key)?;
    assert!(forgot.live && !forgot.pins.is_empty());
    assert_eq!(pins::of_run(&store, &key)?, [], "{kind:?}: no pin is left");

    let run = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
    assert_eq!(
      card["lost_units"], 0,
      "{kind:?}: the stopped work was found, not done again"
    );
    assert!(
      card["lineage"]["attempts"][1]["restored"].is_object(),
      "{kind:?}: it restored the stop state"
    );
  }

  Ok(())
}

#[test]
fn rm_after_a_collection_that_spared_later_segments_starts_over_and_sets_them_aside() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let cancel = Cancel::new();
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    // Segments 0 to 2 on the cadence, then the stop's: four.
    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::ZERO,
      Some(stop_after(2, cancel.clone())),
    )?;
    assert!(matches!(stopped, Outcome::Stopped { .. }), "{kind:?}: {stopped:?}");

    let old = chain::read(&store, &key, EPOCH, Sides::Local)?;
    assert_eq!(old.links.len(), 4, "{kind:?}: four segments");

    pins::forget(&store, &key)?;

    for link in &old.links[..2] {
      assert!(
        store.set_aside(&link.key, &link.output)?,
        "{kind:?}: segment {} set aside",
        link.ordinal
      );
    }

    let outcome = run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?;
    let run = finished(outcome)?;
    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");

    let new = chain::read(&store, &key, EPOCH, Sides::Local)?;
    assert!(
      new.links.len() >= 4,
      "{kind:?}: the new attempt reached the old ordinals"
    );
    assert!(new.forks.is_empty(), "{kind:?}: no fork");

    for (old, new) in old.links.iter().zip(&new.links) {
      assert_eq!(old.key, new.key, "{kind:?}: the same key at ordinal {}", old.ordinal);
      assert_ne!(
        old.output, new.output,
        "{kind:?}: written again at ordinal {}",
        old.ordinal
      );
    }

    assert!(dense(&store, &key)?, "{kind:?}: sequence numbers are dense");
  }

  Ok(())
}

#[test]
fn a_state_missing_for_the_head_restores_the_segment_before_and_counts_the_stepped_over_units() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::All);
    let cancel = Cancel::new();
    let key = run_of(&store, kind, SelectionRule::default())?.key();

    let stopped = run(
      &store,
      kind,
      &exec,
      &cancel,
      Duration::ZERO,
      Some(stop_after(1, cancel.clone())),
    )?;
    assert!(matches!(stopped, Outcome::Stopped { .. }), "{kind:?}: {stopped:?}");

    let chain = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let head = chain
      .head()
      .and_then(|link| link.state().copied())
      .ok_or("a head state")?;
    let before = chain.links[chain.links.len() - 2]
      .state()
      .copied()
      .ok_or("a state before")?;

    // What a collection does to a state no pin holds.
    store.unpin(&Pin::Last.name(&key))?;
    store.unpin(&Pin::State(head.unit).name(&key))?;
    store.gc(GcOptions {
      apply: true,
      min_age: Duration::ZERO,
      ..GcOptions::default()
    })?;
    assert!(!store.contains(&head.key), "{kind:?}: the head's state is gone");

    let run = finished(run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?)?;
    let card = record_card(&run)?;
    let restored = &card["lineage"]["attempts"][1]["restored"];

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
    assert_eq!(
      restored["unit"], before.unit,
      "{kind:?}: the segment before was restored"
    );
    let links = u64::try_from(chain.links.len())?;
    assert_eq!(restored["ordinal"], links - 2);
    assert!(
      card["lost_units"].as_u64() >= Some(head.unit - before.unit),
      "{kind:?}: the stepped-over units count as lost"
    );
    assert!(head.unit > before.unit);

    let segments = card["lineage"]["segments"].as_array().ok_or("segments")?;
    let first_new = segments
      .iter()
      .find(|segment| segment["attempt"] == 2)
      .ok_or("a new segment")?;
    assert_eq!(first_new["ordinal"], links, "{kind:?}: it seals after the head");
  }

  Ok(())
}

#[test]
fn a_segment_another_store_pushed_first_supersedes_and_the_same_store_then_finishes() -> Checked {
  for kind in KINDS {
    let drive = tempfile::tempdir()?;
    let (mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let store = Store::open(mine.path())?.with_remote(DirTier::open(drive.path())?);
    let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
    let exec = exec(Keep::Last);

    // While this store holds its first state, the other runs the same run until one seal and pushes it.
    let mut raced = false;
    let race: Hook<'_> = Box::new(|point| {
      if !raced && matches!(point, Point::StatePublished { .. }) {
        raced = true;

        let stopping = Cancel::new();
        stopping.cancel();

        let theirs = run_of(&other, kind, SelectionRule::default())?;
        let outcome = Lifecycle::new(&other, &exec, &stopping)
          .with_remote(&other, "other")
          .with_cadence(CADENCE)
          .run(theirs, |_| Ok(kind.program(Duration::ZERO)))?;
        assert!(
          matches!(outcome, Outcome::Stopped { .. }),
          "the other stops after one seal: {outcome:?}"
        );
      }

      Ok(())
    });

    let cancel = Cancel::new();
    let lost = Lifecycle::new(&store, &exec, &cancel)
      .with_remote(&store, "mine")
      .with_cadence(CADENCE)
      .with_hook(race)
      .run(run_of(&store, kind, SelectionRule::default())?, |_| {
        Ok(kind.program(Duration::from_millis(1)))
      })?;

    let Outcome::Superseded(Supersession::Uploaded(superseded)) = lost else {
      return Err(format!("{kind:?}: not superseded by the upload: {lost:?}").into());
    };
    assert_eq!(superseded.lost, Lost::Segment);

    let outcome = Lifecycle::new(&store, &exec, &cancel)
      .with_remote(&store, "mine")
      .with_cadence(CADENCE)
      .run(run_of(&store, kind, SelectionRule::default())?, |_| {
        Ok(kind.program(Duration::ZERO))
      })?;
    let run = finished(outcome)?;

    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");

    let card = record_card(&run)?;
    let key = run.key();
    let theirs = chain::read(&other, &key, EPOCH, Sides::Local)?;
    let their_head = theirs.head().ok_or("the other's head")?;
    let their_first = theirs.links[0].segment.as_ref().ok_or("the other's first segment")?;
    let segments = card["lineage"]["segments"].as_array().ok_or("segments")?;

    assert_eq!(
      (&segments[0]["segment"], &segments[0]["output"]),
      (
        &serde_json::to_value(theirs.links[0].key)?,
        &serde_json::to_value(theirs.links[0].output)?
      ),
      "{kind:?}: the other's segment heads the chain"
    );
    assert_eq!(
      card["lineage"]["attempts"][0]["id"],
      their_first.attempt.id.to_string(),
      "{kind:?}: written by the other's attempt"
    );
    assert!(
      card["lineage"]["attempts"][1]["restored"].is_object(),
      "{kind:?}: its stop state was restored"
    );

    let mine = chain::read(&store, &key, EPOCH, Sides::Local)?;
    let local = store
      .without_tier()
      .manifest(&theirs.links[0].key)?
      .ok_or("a local copy")?;
    assert!(mine.losers.is_empty(), "{kind:?}: no losing copy is left in place");
    assert_eq!(
      local.output, theirs.links[0].output,
      "{kind:?}: this store's losing copy was set aside for the tier's"
    );

    let number = &card["attempt"]["number"];
    let first_new = segments
      .iter()
      .find(|segment| &segment["attempt"] == number)
      .ok_or("a segment of the finishing attempt")?;
    assert_eq!(
      first_new["ordinal"],
      their_head.ordinal + 1,
      "{kind:?}: this store's new segments follow the other's head"
    );
  }

  Ok(())
}
