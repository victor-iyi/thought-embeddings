//! The uploader: a segment before the state it names and a best before the state that names it, once; only pause,
//! stop and end states by default and every N-th cadence state with `tier_every`; a failed push retried first, so
//! segments reach the tier in order; `Differs` on a segment or the record raises `Superseded`, and a lost record is
//! set aside so the store reads the tier's; an upload failure fails no run.

mod common;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

use serde_json::json;
use the_runs::artifacts::{StatePart, publish_state};
use the_runs::segment::chain::{self, Sides};
use the_runs::testing::{self, Ending, Synthetic, Watched};
use the_runs::upload::{Lost, StateKind, Uploader};
use the_store::{DirTier, Key, Store, Tier};

use common::Checked;

/// How long a test waits for the uploader to settle.
const SETTLE: Duration = Duration::from_secs(30);

/// A stopped synthetic run of `segments` segments, told apart by `seed`.
fn stopped(segments: u64, seed: u64) -> Synthetic {
  Synthetic {
    ending: Ending::Stopped,
    segments,
    seed,
    ..Synthetic::default()
  }
}

/// The segments of `run` in `store`, each with the state it names, in chain order.
fn links(store: &Store, run: &Key) -> Result<Vec<(Key, Key)>, Box<dyn std::error::Error>> {
  let found = chain::read(store, run, testing::EPOCH, Sides::Local)?;

  found
    .links
    .iter()
    .map(|link| {
      Ok((
        link.key,
        link.state().ok_or("every synthetic segment names a state")?.key,
      ))
    })
    .collect()
}

/// A store at `root` whose tier is the watched folder `drive`.
fn watched(root: &Path, drive: &Path) -> Result<(Store, std::sync::Arc<testing::Seen>), the_store::StoreError> {
  let (tier, seen) = Watched::open(drive)?;

  Ok((Store::open(root)?.with_remote(tier), seen))
}

#[test]
fn a_segment_goes_before_the_state_it_names_and_a_best_before_the_state_that_names_it_once() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, seen) = watched(root.path(), drive.path())?;
  let run = testing::run(&store, &stopped(2, 1))?;
  let links = links(&store, &run)?;

  let attempt = chain::read(&store, &run, testing::EPOCH, Sides::Local)?.links[0]
    .attempt()
    .cloned()
    .ok_or("an attempt")?;
  let weights = vec![("model.bpk".to_owned(), vec![7_u8; 8])];
  let (best, _) = publish_state(
    &store.without_tier(),
    &run,
    5,
    &attempt,
    StatePart::Weights,
    testing::EPOCH,
    weights,
    &json!({}),
  )?;
  let best = best.manifest.key;

  let uploader = Uploader::start(&store, 0);
  uploader.segment(links[0].0, Some((links[0].1, StateKind::Pause)), Some(best));
  uploader.segment(links[1].0, Some((links[1].1, StateKind::Stop)), Some(best));
  assert!(uploader.settle(SETTLE));

  let order = seen.uploaded();
  let at = |key: Key| order.iter().position(|pushed| *pushed == key).ok_or("pushed");

  assert_eq!(order.len(), 5, "two segments, two states, the best once: {order:?}");
  assert!(at(links[0].0)? < at(links[1].0)?, "segments in chain order");

  for (segment, state) in &links {
    assert!(at(*segment)? < at(*state)?, "a segment before the state it names");
    assert!(at(best)? < at(*state)?, "the best before a state that names it");
  }

  assert!(uploader.superseded().is_none());
  assert_eq!(uploader.close().uploaded, 5);

  Ok(())
}

#[test]
fn only_pause_stop_and_end_states_are_pushed_unless_tier_every_adds_every_nth_cadence_state() -> Checked {
  let root = tempfile::tempdir()?;
  let run = testing::run(&Store::open(root.path())?, &stopped(4, 2))?;

  for (every, states) in [(0, vec![3]), (2, vec![1, 3]), (1, vec![0, 1, 2, 3])] {
    let drive = tempfile::tempdir()?;
    let (store, seen) = watched(root.path(), drive.path())?;
    let links = links(&store, &run)?;

    let uploader = Uploader::start(&store, every);

    for (index, (segment, state)) in links.iter().enumerate() {
      let kind = if index + 1 == links.len() {
        StateKind::Stop
      } else {
        StateKind::Cadence
      };

      uploader.segment(*segment, Some((*state, kind)), None);
      assert!(uploader.settle(SETTLE));
    }

    let tier = DirTier::open(drive.path())?;
    let pushed: Vec<usize> = (0..links.len())
      .filter(|at| tier.has(&links[*at].1).unwrap_or(false))
      .collect();

    assert_eq!(pushed, states, "tier_every = {every}");
    assert!(
      links.iter().all(|(segment, _)| tier.has(segment).unwrap_or(false)),
      "every segment"
    );
    assert_eq!(seen.uploaded().len(), links.len() + states.len());
    drop(uploader);
  }

  Ok(())
}

#[test]
fn a_failed_push_is_tried_again_first_so_segments_reach_the_tier_in_order() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, seen) = watched(root.path(), drive.path())?;
  let run = testing::run(&store, &stopped(2, 3))?;
  let links = links(&store, &run)?;

  seen.failing.store(1, Ordering::Relaxed);

  let uploader = Uploader::start(&store, 0);
  uploader.segment(links[0].0, None, None);
  assert!(uploader.settle(SETTLE));

  assert_eq!(seen.uploads(), [(links[0].0, false)], "the one push failed");
  assert_eq!(uploader.counts().failed, 1);
  assert!(
    uploader.warnings().iter().any(|event| matches!(
      event,
      the_runs::event::Event::Warn { code, .. } if code == "upload_failed"
    )),
    "a warning for the journal"
  );

  uploader.segment(links[1].0, None, None);
  assert!(uploader.settle(SETTLE));

  assert_eq!(
    seen.uploads()[1..],
    [(links[0].0, true), (links[1].0, true)],
    "the failed segment first, then the next"
  );

  Ok(())
}

#[test]
fn an_upload_failure_fails_no_run() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, seen) = watched(root.path(), drive.path())?;
  let run = testing::run(&store, &stopped(3, 4))?;
  let links = links(&store, &run)?;

  seen.failing.store(usize::MAX, Ordering::Relaxed);

  let uploader = Uploader::start(&store, 0);

  for (segment, state) in &links {
    uploader.segment(*segment, Some((*state, StateKind::Pause)), None);
  }

  uploader.finish(run, None);
  assert!(uploader.settle(SETTLE));
  assert!(uploader.superseded().is_none(), "a failure is not a loss");

  let counts = uploader.close();
  assert!(counts.failed >= 1, "{counts:?}");
  assert_eq!(counts.uploaded, 0);
  assert_eq!(seen.uploaded(), [], "nothing reached the tier");
  assert!(
    links
      .iter()
      .all(|(segment, state)| store.contains(segment) && store.contains(state)),
    "all kept locally"
  );

  Ok(())
}

#[test]
fn a_segment_another_worker_published_first_raises_superseded_and_no_state_follows() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let spec = stopped(1, 5);

  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&other, &spec)?;
  let (segment, _) = links(&other, &run)?[0];
  other.push_one(&segment)?;
  let theirs_output = other.manifest(&segment)?.ok_or("theirs")?.output;

  let (store, seen) = watched(mine.path(), drive.path())?;
  testing::run(&store, &spec)?;
  let (_, state) = links(&store, &run)?[0];

  let uploader = Uploader::start(&store, 0);
  uploader.segment(segment, Some((state, StateKind::Stop)), None);
  assert!(uploader.settle(SETTLE));

  let superseded = uploader.superseded().ok_or("superseded")?;
  assert_eq!(
    (superseded.lost, superseded.key, superseded.theirs),
    (Lost::Segment, segment, theirs_output)
  );
  assert_eq!(seen.uploaded(), [], "the loser pushes no state");

  Ok(())
}

#[test]
fn a_backlog_goes_up_in_order_and_stops_at_the_first_differs() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);

  // The other worker sealed the same run and pushed only its ordinal 1.
  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&other, &stopped(3, 6))?;
  let (one, _) = links(&other, &run)?[1];
  other.push_one(&one)?;

  let (store, seen) = watched(mine.path(), drive.path())?;
  testing::run(&store, &stopped(3, 6))?;
  let segments: Vec<Key> = links(&store, &run)?.into_iter().map(|(segment, _)| segment).collect();
  assert_eq!(segments[1], one, "ordinal 1 has one key on both machines");

  let uploader = Uploader::start(&store, 0);
  uploader.backlog(&segments);
  assert!(uploader.settle(SETTLE));

  assert_eq!(
    seen.uploaded(),
    [segments[0]],
    "ordinal 0 went up, ordinal 1 answered Differs, 2 was not tried"
  );
  assert_eq!(uploader.superseded().map(|lost| lost.key), Some(one));

  Ok(())
}

#[test]
fn a_record_another_worker_published_first_is_set_aside_and_the_store_reads_the_tiers() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let spec = Synthetic {
    seed: 7,
    report: false,
    ..Synthetic::default()
  };

  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&other, &spec)?;
  other.push_one(&run)?;
  let theirs_output = other.manifest(&run)?.ok_or("theirs")?.output;

  let store = Store::open(mine.path())?.with_remote(DirTier::open(drive.path())?);
  testing::run(&store, &spec)?;
  let ours = store.without_tier().manifest(&run)?.ok_or("ours")?.output;
  assert_ne!(ours, theirs_output, "two finishes, two records");

  let uploader = Uploader::start(&store, 0);
  uploader.finish(run, None);
  assert!(uploader.settle(SETTLE));

  let superseded = uploader.superseded().ok_or("superseded")?;
  assert_eq!((superseded.lost, superseded.theirs), (Lost::Record, theirs_output));
  assert_eq!(
    store.get(&run)?.map(|record| record.manifest.output),
    Some(theirs_output),
    "the store now reads the tier's record"
  );
  assert_eq!(store.status()?.set_aside, 1);

  Ok(())
}

#[test]
fn a_state_that_answers_differs_is_counted_as_corruption_and_supersedes_nothing() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, _seen) = watched(mine.path(), drive.path())?;
  let run = testing::run(&store, &stopped(1, 8))?;
  let (segment, state) = links(&store, &run)?[0];

  // Another copy under the state's key, which only a broken store or tier can hold.
  let walked = chain::read(&store, &run, testing::EPOCH, Sides::Local)?;
  let link = walked.head().ok_or("a head")?;
  let stated = link.state().ok_or("a state")?;
  let attempt = link.attempt().ok_or("an attempt")?;
  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let files = vec![("model.bpk".to_owned(), b"another copy".to_vec())];
  let (copy, _) = publish_state(
    &other.without_tier(),
    &run,
    stated.unit,
    attempt,
    StatePart::Full,
    testing::EPOCH,
    files,
    &json!({}),
  )?;
  assert_eq!(copy.manifest.key, state);
  other.push_one(&state)?;

  let uploader = Uploader::start(&store, 0);
  uploader.segment(segment, Some((state, StateKind::Stop)), None);
  assert!(uploader.settle(SETTLE));

  assert!(uploader.superseded().is_none(), "a state cannot supersede a run");
  assert_eq!(uploader.counts().corrupt, 1);
  assert!(
    uploader.warnings().iter().any(|event| matches!(
      event,
      the_runs::event::Event::Warn { code, .. } if code == "upload_state_differs"
    )),
    "counted in a warning"
  );

  Ok(())
}
