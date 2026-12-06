//! The chain: walked by key with no pin and no claim, joined after its head, the tier winning over a local copy that
//! lost, forks reported, leftovers set aside at publish, and what a publish answers.

mod common;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use the_runs::artifacts::{StatePart, publish_segment, publish_state, segment_recipe, state_recipe};
use the_runs::event::{Event, Why};
use the_runs::live::{Live, Opened};
use the_runs::segment::chain::{self, Held, Sides};
use the_runs::{RunReader, RunsError};
use the_store::{Artifact, DirTier, Key, Manifest, Outcome, Store, StoreError, Tier};

use common::{Attempting, Checked, EPOCH, quarantine, run_key, start, tiered};

/// Writes a scalars line and a note naming the attempt at `unit`.
fn work(attempt: &mut Attempting, unit: u64) -> Result<(), RunsError> {
  common::work(attempt, unit)?;
  attempt.sink.emit(
    unit,
    Event::Note {
      text: attempt.joined.attempt.id.to_string(),
    },
  )?;

  Ok(())
}

/// Works to `unit`, publishes a full state there and seals a segment after it ([`common::seal`]), through the store
/// with no tier.
fn seal(store: &Store, attempt: &mut Attempting, unit: u64) -> Result<(Artifact, Outcome), Box<dyn std::error::Error>> {
  work(attempt, unit)?;
  let sealed = common::seal(&store.without_tier(), attempt, unit)?;

  Ok((sealed.segment, sealed.outcome))
}

/// Seals `count` segments of `run` in `store` in one attempt, then lets the attempt go.
fn sealed(store: &Store, run: &Key, count: u64) -> Result<Vec<Artifact>, Box<dyn std::error::Error>> {
  let mut attempt = start(store, &store.without_tier(), run)?;
  let mut segments = Vec::new();

  for index in 0..count {
    segments.push(seal(store, &mut attempt, 10 * (index + 1))?.0);
  }

  attempt.sink.close()?;

  Ok(segments)
}

/// A tier that counts every call.
struct Counting {
  /// The tier it wraps.
  inner: DirTier,
  /// Calls so far.
  calls: Arc<AtomicUsize>,
}

impl Tier for Counting {
  fn describe(&self) -> String {
    self.inner.describe()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.calls.fetch_add(1, Ordering::Relaxed);
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.calls.fetch_add(1, Ordering::Relaxed);
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.calls.fetch_add(1, Ordering::Relaxed);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.calls.fetch_add(1, Ordering::Relaxed);
    self.inner.publish(manifest, dir)
  }
}

#[test]
fn the_walk_finds_the_head_with_no_pin_and_no_claim() -> Checked {
  let (drive, mine, fresh) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let store = tiered(mine.path(), drive.path())?;
  let run = run_key("walk")?;

  let segments = sealed(&store, &run, 3)?;
  for segment in &segments[..2] {
    store.push_one(&segment.manifest.key)?;
  }

  // The seals moved the run's pins: the walk is made with none.
  for (name, _) in store.pins()? {
    store.unpin(&name)?;
  }

  let local = chain::read(&store, &run, EPOCH, Sides::Local)?;
  let both = chain::read(&store, &run, EPOCH, Sides::LocalAndTier)?;
  let other = chain::read(&tiered(fresh.path(), drive.path())?, &run, EPOCH, Sides::LocalAndTier)?;

  assert!(
    store.pins()?.is_empty() && DirTier::open(drive.path())?.claims()?.is_empty(),
    "no pin, no claim"
  );
  assert_eq!(
    local.head().map(|head| (head.ordinal, head.key)),
    Some((2, segments[2].manifest.key)),
    "local only"
  );
  assert_eq!(
    both.links.iter().map(|link| link.held).collect::<Vec<_>>(),
    [Held::Both, Held::Both, Held::Local],
    "some links on each side"
  );
  assert_eq!(both.unpushed, [segments[2].manifest.key]);
  assert_eq!(
    other.links.iter().map(|link| link.held).collect::<Vec<_>>(),
    [Held::Tier, Held::Tier],
    "tier only"
  );
  assert_eq!(other.head().map(|head| head.output), Some(segments[1].manifest.output));
  Ok(())
}

#[test]
fn two_attempts_after_one_segment_compute_one_segment_key_and_two_state_keys() -> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (one, two) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("collide")?;

  let head = sealed(&one, &run, 1)?.remove(0);
  one.push_one(&head.manifest.key)?;

  let mut here = start(&one, &one.without_tier(), &run)?;
  let mut there = start(&two, &two.without_tier(), &run)?;
  let (ours, _) = seal(&one, &mut here, 20)?;
  let (theirs, _) = seal(&two, &mut there, 20)?;

  let state = |attempt: &Attempting| state_recipe(&run, 20, attempt.joined.attempt.id, StatePart::Full, EPOCH);

  assert_eq!(ours.manifest.key, theirs.manifest.key, "one key for the next segment");
  assert_eq!(
    ours.manifest.key,
    segment_recipe(&run, 1, Some(head.manifest.key), EPOCH)?.key()
  );
  assert_ne!(
    ours.manifest.output, theirs.manifest.output,
    "whatever their events hold"
  );
  assert_ne!(state(&here)?.key(), state(&there)?.key(), "never one state key");
  Ok(())
}

#[test]
fn an_attempt_that_restored_nothing_seals_after_the_head() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("nothing")?;

  sealed(&store, &run, 3)?;

  // The states never reached this machine: the segments name them, nothing holds them.
  for link in chain::read(&store, &run, EPOCH, Sides::Local)?.links {
    let state = link.state().ok_or("a state")?;
    store.set_aside(&state.key, &state.output)?;
  }

  let mut attempt = start(&store, &store.without_tier(), &run)?;
  assert_eq!(attempt.joined.attempt.restored, None);
  assert_eq!(
    attempt.joined.lost_units, 30,
    "the head's last unit, restored from the beginning"
  );

  let (segment, outcome) = seal(&store, &mut attempt, 5)?;
  attempt.sink.close()?;

  let chain = chain::read(&store, &run, EPOCH, Sides::Local)?;
  let head = chain.head().ok_or("a head")?;
  assert_eq!(
    (head.ordinal, outcome, head.key),
    (3, Outcome::Created, segment.manifest.key)
  );
  assert_eq!(head.attempt().map(|attempt| attempt.restored), Some(None));

  let reader = RunReader::open(&store, &run, EPOCH)?;
  assert!(reader.lines().iter().any(|line| line.attempt == 1) && reader.lines().iter().any(|line| line.attempt == 2));
  for line in reader.lines() {
    assert_eq!(
      line.lost,
      line.attempt == 1,
      "the lines of 0..2 are lost, the new attempt's are not: {line:?}"
    );
  }
  Ok(())
}

#[test]
fn a_state_orphaned_by_a_crash_never_meets_the_next_attempt() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("orphan")?;
  let files = || vec![("model.bpk".to_owned(), b"weights".to_vec())];

  let first = start(&store, &store.without_tier(), &run)?;
  let (orphan, _) = publish_state(
    &store,
    &run,
    7,
    &first.joined.attempt,
    StatePart::Full,
    EPOCH,
    files(),
    &json!({}),
  )?;
  drop(first);

  let second = start(&store, &store.without_tier(), &run)?;
  let (state, outcome) = publish_state(
    &store,
    &run,
    7,
    &second.joined.attempt,
    StatePart::Full,
    EPOCH,
    files(),
    &json!({}),
  )?;

  assert_eq!(outcome, Outcome::Created);
  assert_ne!(state.manifest.key, orphan.manifest.key);
  Ok(())
}

#[test]
fn reading_a_chain_with_a_losing_local_segment_names_it_and_moves_nothing() -> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (loser, winner) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("loser")?;

  let mine = sealed(&loser.without_tier(), &run, 1)?.remove(0);
  let theirs = sealed(&winner, &run, 1)?.remove(0);
  winner.push_one(&theirs.manifest.key)?;

  let before = quarantine(&loser)?;
  let chain = chain::read(&loser, &run, EPOCH, Sides::LocalAndTier)?;
  let reader = RunReader::open(&loser, &run, EPOCH)?;

  assert_eq!(
    chain
      .losers
      .iter()
      .map(|loser| (loser.ordinal, loser.output))
      .collect::<Vec<_>>(),
    [(0, mine.manifest.output)]
  );
  assert_eq!(chain.links[0].held, Held::TierShadowed);
  assert_eq!(quarantine(&loser)?, before, "nothing moved");
  assert_eq!(loser.status()?.set_aside, 0);
  assert!(loser.contains(&mine.manifest.key));

  // The losing attempt's `sealed` line stays in its live journal and reads lost, as every line of the copy it names.
  let (journal, copy): (Vec<_>, Vec<_>) = reader
    .lines()
    .iter()
    .partition(|line| line.source == the_runs::reader::Source::Journal);
  assert!(
    !copy.is_empty() && copy.iter().all(|line| line.lost),
    "that copy's lines are lost"
  );
  assert!(
    journal.len() == 1
      && matches!(journal[0].line.event, Event::Sealed { ordinal: 0, output, .. } if output == mine.manifest.output),
    "{journal:?}"
  );
  assert!(journal[0].lost, "the `sealed` line of a copy that lost is lost");
  Ok(())
}

#[test]
fn reading_local_only_asks_the_tier_for_nothing() -> Checked {
  let (drive, root) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let run = run_key("quiet")?;
  sealed(&Store::open(root.path())?, &run, 2)?;

  let calls = Arc::new(AtomicUsize::new(0));
  let counting = Counting {
    inner: DirTier::open(drive.path())?,
    calls: Arc::clone(&calls),
  };
  let store = Store::open(root.path())?.with_remote(counting);

  let chain = chain::read(&store, &run, EPOCH, Sides::Local)?;

  assert_eq!(chain.links.len(), 2);
  assert_eq!(calls.load(Ordering::Relaxed), 0);
  Ok(())
}

#[test]
fn a_local_segment_that_lost_to_the_tier_is_set_aside_by_reconcile_and_the_tiers_is_read() -> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (loser, winner) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("reconcile")?;

  let mine = sealed(&loser.without_tier(), &run, 1)?.remove(0);
  let theirs = sealed(&winner, &run, 1)?.remove(0);
  winner.push_one(&theirs.manifest.key)?;

  let Opened::Mine(live) = Live::open(&loser, &run)? else {
    return Err("busy".into());
  };
  let chain = chain::reconcile(&loser, &live, EPOCH)?;

  assert_eq!(
    chain.losers.iter().map(|loser| loser.output).collect::<Vec<_>>(),
    [mine.manifest.output]
  );
  assert_eq!(
    chain
      .links
      .iter()
      .map(|link| (link.held, link.output))
      .collect::<Vec<_>>(),
    [(Held::Tier, theirs.manifest.output)]
  );
  assert!(chain.links[0].segment.is_some(), "the tier's copy is read");
  assert_eq!(loser.status()?.set_aside, 1);
  Ok(())
}

#[test]
fn reconcile_leaves_a_key_alone_when_it_no_longer_holds_the_losers_output() -> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (loser, winner) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("moved-on")?;

  sealed(&loser.without_tier(), &run, 1)?;
  let theirs = sealed(&winner, &run, 1)?.remove(0);
  winner.push_one(&theirs.manifest.key)?;

  let found = chain::read(&loser, &run, EPOCH, Sides::LocalAndTier)?;

  // Between the read and the move, the key came to hold another local copy.
  let stale = found.losers[0];
  loser.set_aside(&stale.key, &stale.output)?;
  let now = sealed(&loser.without_tier(), &run, 1)?.remove(0);
  assert_eq!(now.manifest.key, stale.key);

  let Opened::Mine(live) = Live::open(&loser, &run)? else {
    return Err("busy".into());
  };
  let moved = chain::set_aside_losers(&loser, &live, &found.losers)?;

  assert_eq!(moved, []);
  assert_eq!(
    loser
      .without_tier()
      .manifest(&stale.key)?
      .map(|manifest| manifest.output),
    Some(now.manifest.output)
  );
  Ok(())
}

#[test]
fn a_leftover_segment_past_a_hole_is_set_aside_at_publish_and_written_again() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("leftover")?;

  let old = sealed(&store, &run, 4)?;

  // What a collection after `the runs rm` leaves when it spared the younger segments.
  for segment in &old[..2] {
    store.set_aside(&segment.manifest.key, &segment.manifest.output)?;
  }
  std::fs::remove_dir_all(the_runs::live::folder(&store, &run)?)?;

  let mut attempt = start(&store, &store.without_tier(), &run)?;
  assert_eq!(attempt.joined.ordinal, 0, "the walk stops at the hole");

  let mut outcomes = Vec::new();
  for unit in [1, 2, 3, 4] {
    outcomes.push(seal(&store, &mut attempt, unit)?.1);
  }

  assert_eq!(outcomes, [Outcome::Created; 4], "never superseded");
  assert_eq!(store.status()?.set_aside, 4, "two by hand, two at publish");

  let chain = chain::read(&store, &run, EPOCH, Sides::Local)?;
  assert_eq!(chain.links.len(), 4);
  assert!(
    chain
      .links
      .iter()
      .all(|link| link.attempt().map(|seen| &seen.id) == Some(&attempt.joined.attempt.id))
  );
  Ok(())
}

#[test]
fn a_local_segment_whose_predecessor_was_replaced_is_set_aside_with_every_segment_after_it_and_none_is_unpushed()
-> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (loser, winner) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("descend")?;

  let mine = sealed(&loser.without_tier(), &run, 3)?;
  let theirs = sealed(&winner, &run, 1)?.remove(0);
  winner.push_one(&theirs.manifest.key)?;

  let found = chain::read(&loser, &run, EPOCH, Sides::LocalAndTier)?;
  let keys = |segments: &[Artifact]| segments.iter().map(|segment| segment.manifest.key).collect::<Vec<_>>();
  assert_eq!(
    found.losers.iter().map(|loser| loser.key).collect::<Vec<_>>(),
    keys(&mine)
  );
  assert_eq!(found.unpushed, []);

  let mut attempt = start(&loser, &loser.without_tier(), &run)?;
  assert_eq!(loser.status()?.set_aside, 3);
  assert_eq!(attempt.joined.ordinal, 1);

  let outcomes = [seal(&loser, &mut attempt, 40)?.1, seal(&loser, &mut attempt, 50)?.1];
  assert_eq!(outcomes, [Outcome::Created, Outcome::Created]);
  Ok(())
}

#[test]
fn a_broken_link_on_the_tier_is_a_fork_and_the_walk_goes_past_it() -> Checked {
  let (drive, first, second, fresh) = (
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
  );
  let run = run_key("fork")?;

  // One machine's segments 1 and 2 reach the tier after another machine's segment 0.
  let other = sealed(&Store::open(first.path())?, &run, 3)?;
  let theirs = sealed(&tiered(second.path(), drive.path())?, &run, 1)?.remove(0);
  tiered(second.path(), drive.path())?.push_one(&theirs.manifest.key)?;

  let late = tiered(first.path(), drive.path())?;
  for segment in &other[1..] {
    late.push_one(&segment.manifest.key)?;
  }

  let reading = tiered(fresh.path(), drive.path())?;
  let chain = chain::read(&reading, &run, EPOCH, Sides::LocalAndTier)?;
  let reader = RunReader::open(&reading, &run, EPOCH)?;

  assert_eq!(chain.links.len(), 3, "the walk goes past the fork");
  assert!(
    reader
      .lines()
      .iter()
      .all(|line| line.source == the_runs::reader::Source::Artifact(theirs.manifest.key)),
    "the reader never merges across the fork"
  );
  assert_eq!(
    chain
      .forks
      .iter()
      .map(|fork| (fork.ordinal, fork.named))
      .collect::<Vec<_>>(),
    [(1, Some(other[0].manifest.output))]
  );
  assert_eq!(chain.forks[0].held, Some(theirs.manifest.output));
  Ok(())
}

#[test]
fn a_state_hit_in_one_attempt_is_reused() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("state-hit")?;
  let attempt = start(&store, &store.without_tier(), &run)?;
  let state = |bytes: &[u8]| {
    let files = vec![("model.bpk".to_owned(), bytes.to_vec())];
    publish_state(
      &store,
      &run,
      3,
      &attempt.joined.attempt,
      StatePart::Full,
      EPOCH,
      files,
      &json!({}),
    )
  };

  let (first, _) = state(b"parked")?;
  let (again, outcome) = state(b"written again")?;

  assert_eq!(outcome, Outcome::Hit);
  assert_eq!(
    again.manifest.output, first.manifest.output,
    "returned as it is, nothing written"
  );
  Ok(())
}

#[test]
fn a_segment_hit_with_our_output_is_adopted() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("adopt")?;
  let mut attempt = start(&store, &store.without_tier(), &run)?;

  // The publish step by hand, twice over one stretch.
  work(&mut attempt, 1)?;
  let stretch = attempt.sink.seal(Why::Cadence)?;
  let (first, created) = publish_segment(&store, &run, &attempt.joined, EPOCH, &stretch, None, None)?;
  let (again, outcome) = publish_segment(&store, &run, &attempt.joined, EPOCH, &stretch, None, None)?;

  assert_eq!((created, outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(again.manifest.output, first.manifest.output);
  Ok(())
}

#[test]
fn a_segment_hit_with_another_output_is_superseded() -> Checked {
  let (drive, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (here, there) = (
    tiered(first.path(), drive.path())?,
    tiered(second.path(), drive.path())?,
  );
  let run = run_key("superseded")?;

  let head = sealed(&here, &run, 1)?.remove(0);
  here.push_one(&head.manifest.key)?;

  // The publish step by hand: a second writer seals between our walk and our publish.
  let mut ours = start(&here, &here.without_tier(), &run)?;
  work(&mut ours, 20)?;

  // After our walk, a second writer seals after the same segment into this store's root, as a root shared by
  // machines whose locks do not see each other would let it.
  let mut other = start(&there, &there.without_tier(), &run)?;
  work(&mut other, 20)?;
  let their_stretch = other.sink.seal(Why::Cadence)?;
  publish_segment(
    &here.without_tier(),
    &run,
    &other.joined,
    EPOCH,
    &their_stretch,
    None,
    None,
  )?;

  let stretch = ours.sink.seal(Why::Cadence)?;
  let answer = publish_segment(&here.without_tier(), &run, &ours.joined, EPOCH, &stretch, None, None);

  assert!(
    matches!(answer, Err(RunsError::Superseded { ordinal: 1, .. })),
    "{answer:?}"
  );
  Ok(())
}
