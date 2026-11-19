//! A feed reads an arena handed in only when it is its source's, and a worker's pool of arenas builds one per fold once, shares it, stays under its bound and lets an arena go once nothing holds it.

use std::sync::{Arc, Barrier};
use std::time::Duration;

use the_store::Cancel;
use the_train::error::TrainError;
use the_train::feed::{Arena, Feed, FeedError, FeedMode, FeedSource, MaskSource};
use the_train::matrix::{ArenaTally, Arenas};
use the_train::testing::flex_compute;
use the_view::Fit;

use super::support::{Fixture, Result, bands, bits, epoch, flags, folded, folded_in, options, readers_source};

#[test]
fn a_feed_reads_an_arena_handed_in_only_when_it_is_its_sources() -> Result<()> {
  let readers = folded(Fixture::Readers, Some(Fit::zscore()))?;
  let other_fold = folded_in(Fixture::Readers, None, 1)?;
  let trials = folded(Fixture::Trials, None)?;
  let sampler = bands(&readers.train)?;
  let resident = options(FeedMode::Resident, MaskSource::Host);

  // Its own arena, built elsewhere: read as is, and the batches are those of an arena the feed builds itself.
  let own = Arc::new(Arena::build(&readers.train, flex_compute()?, &Cancel::new())?);
  let source = || FeedSource::new(Arc::clone(&readers.train), readers.fitted.as_ref());
  let mut given = Feed::start_with(
    source()?,
    Arc::clone(&sampler),
    (0, 0),
    &resident,
    flex_compute()?,
    Some(Arc::clone(&own)),
  )?;
  let mut built = Feed::start(source()?, Arc::clone(&sampler), (0, 0), &resident, flex_compute()?)?;

  assert!(
    given
      .arena()
      .is_some_and(|arena| std::ptr::eq(arena, Arc::as_ptr(&own))),
    "the arena handed in is read"
  );

  for ((a, _), (b, _)) in epoch(&mut given)?.into_iter().zip(epoch(&mut built)?) {
    for (x, y) in a.tiles.into_iter().zip(b.tiles) {
      assert_eq!(bits(x.samples)?, bits(y.samples)?, "samples, bit for bit");
      assert_eq!(flags(x.valid)?, flags(y.valid)?);
    }
  }

  // Another fold's arena and another dataset's: refused before anything is read.
  for (name, wrong) in [("another fold", &other_fold), ("another dataset", &trials)] {
    let arena = Arc::new(Arena::build(&wrong.train, flex_compute()?, &Cancel::new())?);
    let refused = Feed::start_with(
      source()?,
      Arc::clone(&sampler),
      (0, 0),
      &resident,
      flex_compute()?,
      Some(arena),
    );

    assert!(
      matches!(refused, Err(TrainError::Feed(FeedError::OtherArena(_)))),
      "{name}: {refused:?}"
    );
  }

  // A stream feed reads no arena, so one handed in is left alone.
  let arena = Arc::new(Arena::build(&trials.train, flex_compute()?, &Cancel::new())?);
  let stream = Feed::start_with(
    source()?,
    sampler,
    (0, 0),
    &options(FeedMode::Stream, MaskSource::Host),
    flex_compute()?,
    Some(arena),
  )?;

  assert!(stream.arena().is_none());

  Ok(())
}

#[test]
fn two_runs_asking_for_one_arena_at_once_get_one_build() -> Result<()> {
  let (_folded, source) = readers_source(0)?;
  // Each build first waits a while, so the second run surely asks while the first builds.
  let arenas = Arenas::new(2).pausing(Duration::from_millis(300));
  let barrier = Barrier::new(2);

  let leased = std::thread::scope(|scope| {
    let ask = || {
      barrier.wait();
      arenas.lease(&source, flex_compute()?, &Cancel::new())
    };
    let (first, second) = (scope.spawn(ask), scope.spawn(ask));

    (first.join(), second.join())
  });
  let (Ok(first), Ok(second)) = leased else {
    return Err("a run panicked".into());
  };
  let (first, second) = (first?, second?);

  assert!(Arc::ptr_eq(&first, &second), "one arena for both");
  assert_eq!(
    arenas.tally(),
    ArenaTally {
      built: 1,
      shared: 1,
      unshared: 0,
      most_held: 1
    }
  );
  assert_eq!((arenas.held(), arenas.in_use()), (1, 1));

  Ok(())
}

#[test]
fn a_failed_build_is_every_waiting_runs_error_and_leaves_nothing_pooled() -> Result<()> {
  let (_folded, source) = readers_source(0)?;
  let arenas = Arenas::new(2).pausing(Duration::from_millis(400));
  let stopped = Cancel::new();
  stopped.cancel();

  // The first run builds with a stopped token, so its build fails; the second asks during that build, with a token
  // that never fires, and takes the first run's error.
  let (first, second) = std::thread::scope(|scope| {
    let first = scope.spawn(|| arenas.lease(&source, flex_compute()?, &stopped));
    std::thread::sleep(Duration::from_millis(100));
    let second = scope.spawn(|| arenas.lease(&source, flex_compute()?, &Cancel::new()));

    (first.join(), second.join())
  });
  let (Ok(first), Ok(second)) = (first, second) else {
    return Err("a run panicked".into());
  };

  assert!(
    first.is_err_and(|error| error.is_cancelled()),
    "the builder's own error"
  );
  assert!(
    second.is_err_and(|error| error.is_cancelled()),
    "the waiting run takes the builder's error"
  );
  assert_eq!(arenas.held(), 0, "nothing is pooled for the fold");
  assert_eq!(arenas.tally().built, 0);

  // Asked again, the fold's arena is built.
  let arena = arenas.lease(&source, flex_compute()?, &Cancel::new())?;

  assert!(arena.rows() > 0);
  assert_eq!((arenas.tally().built, arenas.held()), (1, 1));

  Ok(())
}

#[test]
fn two_folds_never_share_and_the_pool_never_holds_more_than_its_bound() -> Result<()> {
  let folds = (0..3).map(readers_source).collect::<Result<Vec<_>>>()?;
  let arenas = Arenas::new(2);
  let lease = |fold: usize| arenas.lease(&folds[fold].1, flex_compute()?, &Cancel::new());

  let zero = lease(0)?;
  let one = lease(1)?;

  assert!(!Arc::ptr_eq(&zero, &one), "two folds, two arenas");

  // Full, and both arenas held: the third fold's run builds its own, unshared, and the pool stays at its bound.
  let alone = lease(2)?;

  assert_eq!(arenas.held(), 2);
  assert_eq!((arenas.tally().built, arenas.tally().unshared), (3, 1));
  drop(alone);

  // Fold 0's run ends: its arena is the one dropped for fold 2's.
  let weak = Arc::downgrade(&zero);
  drop(zero);
  let two = lease(2)?;

  assert!(weak.upgrade().is_none(), "fold 0's arena is freed");
  assert!(Arc::ptr_eq(&lease(1)?, &one), "fold 1's is still shared");
  assert!(Arc::ptr_eq(&lease(2)?, &two));
  assert_eq!(
    arenas.tally(),
    ArenaTally {
      built: 4,
      shared: 2,
      unshared: 1,
      most_held: 2
    }
  );

  Ok(())
}

#[test]
fn an_arena_is_given_back_when_its_run_ends_and_freed_when_the_pool_lets_it_go() -> Result<()> {
  let (_folded, source) = readers_source(0)?;
  let arenas = Arenas::new(1);
  let arena = arenas.lease(&source, flex_compute()?, &Cancel::new())?;
  let weak = Arc::downgrade(&arena);

  assert_eq!(arenas.in_use(), 1);

  drop(arena);

  assert_eq!(
    (arenas.held(), arenas.in_use()),
    (1, 0),
    "kept for the next run, used by none"
  );
  assert!(weak.upgrade().is_some());

  // A run still holding an arena keeps it alive past the pool's end; the arena goes with the run.
  let held = arenas.lease(&source, flex_compute()?, &Cancel::new())?;

  assert_eq!(arenas.clear(), 1);
  assert!(weak.upgrade().is_some(), "the run still holds it");

  drop(held);

  assert!(weak.upgrade().is_none(), "freed once nothing holds it");

  arenas.lease(&source, flex_compute()?, &Cancel::new())?;

  assert_eq!(arenas.tally().built, 2, "a cleared pool builds again");

  Ok(())
}
