//! Every device upload of a feed runs on a step thread, a shared arena is read on another thread as on its own, and
//! debug builds catch an upload made elsewhere.
//!
//! # Examples
//!
//! ```text
//! cargo test -p the-train --lib feed::tests::thread
//! ```

use std::sync::Arc;

use burn::tensor::TensorData;
use the_store::Cancel;

use super::support::{Fixture, Folded, Result, folded, options};
use crate::feed::{Arena, Feed, FeedMode, MaskSource};
use crate::matrix::{ArenaTally, Arenas};
use crate::testing::test_compute;

// The feed's other tests run every mode's steps, chunks and one-off batches under the step thread's debug assertion;
// this is the one path none of them runs on a resident feed.
#[test]
fn a_resident_batch_packed_ahead_is_uploaded_on_the_step_thread() -> Result<()> {
  let Folded { source, sampler, .. } = folded(Fixture::Readers)?;
  let compute = test_compute()?;
  let mut feed = Feed::start(
    source,
    sampler.clone(),
    (0, 0),
    &options(FeedMode::Resident, MaskSource::Host),
    &compute,
  )?;
  let plan = sampler.plan(0);
  let units = plan.batch(0);

  feed.pack_ahead(units)?;
  let (batch, _) = feed.take_ahead()?;

  assert!(feed.arena().is_some(), "the feed is resident");
  assert!(!batch.tiles.is_empty(), "the batch packed ahead has tiles");

  Ok(())
}

/// The arena one thread leased, and the samples and validity of the first step a feed on it read there.
///
/// # Examples
///
/// Each slot of `a_shared_arena_is_read_on_another_thread_as_on_its_own` returns one.
type Read = (Arc<Arena>, Vec<TensorData>);

#[test]
fn a_shared_arena_is_read_on_another_thread_as_on_its_own() -> Result<()> {
  let Folded { source, sampler, .. } = folded(Fixture::Readers)?;
  let compute = test_compute()?;
  let arenas = Arenas::new(1);
  let resident = options(FeedMode::Resident, MaskSource::Host);

  // A slot: it leases the arena (the first builds and uploads it on its own thread), starts a feed on it, and reads
  // its first step there.
  let read = || -> std::result::Result<Read, String> {
    let run = || -> Result<Read> {
      let arena = arenas.lease(&source, &compute, &Cancel::new())?;
      let given = Some(Arc::clone(&arena));
      let mut feed = Feed::start_with(source.clone(), sampler.clone(), (0, 0), &resident, &compute, given)?;
      let (batch, _) = feed.next()?.ok_or("the epoch has a step")?;
      let data = batch
        .tiles
        .into_iter()
        .flat_map(|tile| [tile.samples.into_data(), tile.valid.into_data()])
        .collect();

      Ok((arena, data))
    };

    run().map_err(|error| error.to_string())
  };

  // One after the other, so the first surely builds and the second surely shares.
  let (first, second) = std::thread::scope(|scope| {
    let first = scope.spawn(read).join();
    let second = scope.spawn(read).join();

    (first, second)
  });
  let (Ok(first), Ok(second)) = (first, second) else {
    return Err("a slot panicked".into());
  };
  let ((built, on_its_own), (shared, on_another)) = (first?, second?);

  assert!(
    Arc::ptr_eq(&built, &shared),
    "the second slot reads the first one's arena"
  );
  assert_eq!(
    arenas.tally(),
    ArenaTally {
      built: 1,
      shared: 1,
      unshared: 0,
      most_held: 1
    }
  );
  assert!(!on_its_own.is_empty(), "the step has tiles");
  assert_eq!(
    on_its_own, on_another,
    "the same samples and validity, read on either thread"
  );

  Ok(())
}

#[cfg(debug_assertions)]
mod caught {
  //! Each breach of the rule, caught by its debug assertion: a step uploaded on another thread, an arena uploaded in
  //! a job of the pool that packed it, an arena leased on the feed's side.
  //!
  //! # Examples
  //!
  //! ```text
  //! cargo test -p the-train --lib feed::tests::thread::caught
  //! ```

  use std::any::Any;
  use std::panic::{AssertUnwindSafe, catch_unwind};

  use super::*;
  use crate::feed::device::PackedArena;
  use crate::feed::thread::{StepThread, feed_side};

  /// A panic's message, or an empty one for a payload that is not text.
  ///
  /// # Examples
  ///
  /// Each test below reads the panic it caught through it, as `a_step_uploaded_off_the_step_thread_is_caught` does.
  fn message(payload: &(dyn Any + Send)) -> String {
    payload
      .downcast_ref::<String>()
      .cloned()
      .or_else(|| payload.downcast_ref::<&str>().map(|&text| text.to_owned()))
      .unwrap_or_default()
  }

  #[test]
  fn a_step_uploaded_off_the_step_thread_is_caught() -> Result<()> {
    let Folded { source, sampler, .. } = folded(Fixture::Readers)?;
    let compute = test_compute()?;
    let mut feed = Feed::start(
      source,
      sampler,
      (0, 0),
      &options(FeedMode::Stream, MaskSource::Host),
      &compute,
    )?;

    let caught = std::thread::spawn(move || {
      catch_unwind(AssertUnwindSafe(|| feed.next_fed().map(|_| ()))).map_err(|payload| message(&*payload))
    })
    .join()
    .map_err(|_| "the other thread panicked outside the catch")?;

    match caught {
      Ok(_) => panic!("a step was uploaded off its step thread without a panic"),
      Err(text) => assert!(text.contains("step thread"), "the panic names the rule: {text}"),
    }

    Ok(())
  }

  #[test]
  fn an_arena_uploaded_on_a_pool_job_is_caught() -> Result<()> {
    let Folded { source, .. } = folded(Fixture::Readers)?;
    let compute = test_compute()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let owner = StepThread::current();
    let pack = || PackedArena::pack(source.frame(), source.arena_id(&compute), &Cancel::new());

    // Packed and uploaded inside the pool's job, as a resident feed once built its arena.
    let caught = pool.install(|| {
      catch_unwind(AssertUnwindSafe(|| {
        pack().map(|packed| drop(packed.upload(&compute, owner)))
      }))
      .map_err(|payload| message(&*payload))
    });

    match caught {
      Ok(_) => panic!("an arena was uploaded on a pool's job without a panic"),
      Err(text) => assert!(text.contains("step thread"), "the panic names the rule: {text}"),
    }

    // Packed on the pool, uploaded on the owner: what a resident feed does now.
    let packed = pool.install(pack)?;
    let arena = packed.upload(&compute, owner);

    assert_eq!(
      *arena.identity(),
      source.arena_id(&compute),
      "the arena is the source's"
    );

    Ok(())
  }

  #[test]
  fn an_arena_leased_on_the_feeds_side_is_caught() -> Result<()> {
    let Folded { source, .. } = folded(Fixture::Readers)?;
    let compute = test_compute()?;
    let arenas = Arenas::new(1);
    let lease = || arenas.lease(&source, &compute, &Cancel::new());

    // Leased inside a feed's job, the arena would be built and uploaded there.
    let caught =
      catch_unwind(AssertUnwindSafe(|| feed_side(|| lease().map(drop)))).map_err(|payload| message(&*payload));

    match caught {
      Ok(_) => panic!("an arena was leased on a feed's side without a panic"),
      Err(text) => assert!(text.contains("feed's worker"), "the panic names the rule: {text}"),
    }

    // Leased on a step thread, the same arena is built and pooled.
    let arena = lease()?;

    assert!(arena.rows() > 0);
    assert_eq!((arenas.tally().built, arenas.held()), (1, 1));

    Ok(())
  }
}
