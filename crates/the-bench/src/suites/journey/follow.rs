//! `journey/follow-10k`: a follower reading a run while a writer adds lines at a fixed pace.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use the::runs::RunFollower;
use the::runs::reader::Following;
use the::runs::testing::{Attempt, Synthetic};
use the::store::Cancel;

use super::{FOLLOW_LINES, FOLLOW_PACE, QUICK_FOLLOW_LINES};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// How long the follower waits for news before it asks again.
const WAIT: Duration = Duration::from_millis(50);

/// The benchmark `journey/follow-10k`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the run cannot be written or followed, or the follower misses lines.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let lines = suite.sized(FOLLOW_LINES, QUICK_FOLLOW_LINES);
  let reads = Rc::new(Cell::new(0_u64));

  suite.bench("journey/follow-10k", |b| {
    let outer = b.scratch_dir()?;
    let mut turn = 0;

    // The lines the follower returned: exact, whatever the timing. Its reads depend on how the writer's batches fall
    // against the follower's waits, so they go in a note; the store's read events are not counted either, since the
    // writer's final publication hashes files on other threads and the number that lands inside the routine varies.
    let seen_all = Rc::new(Cell::new(0_u64));
    let counted = Rc::clone(&seen_all);

    b.samples(3);
    b.throughput_items(lines);
    b.ops("lines seen", move || counted.get());

    b.try_iter_with_setup(
      || {
        turn += 1;

        let store = the::store::Store::open(outer.path().join(format!("store-{turn}")))?;
        let spec = Synthetic {
          seed: 700 + turn,
          ..Synthetic::default()
        };

        let attempt = Attempt::start(&store, &spec).map_err(BenchError::other)?;
        let follower = RunFollower::open(&store, &attempt.run()).map_err(BenchError::other)?;

        Ok((store, attempt, follower))
      },
      |(store, mut attempt, mut follower)| {
        // The writer adds a line, waits, adds the next; it ends the run when it has written them all.
        let writer = std::thread::spawn(move || -> Result<(), the::runs::RunsError> {
          for _ in 0..lines {
            attempt.work(1)?;
            std::thread::sleep(FOLLOW_PACE);
          }

          attempt.finish().map(drop)
        });

        let cancel = Cancel::new();
        let mut seen = 0_u64;

        loop {
          let followed = follower.wait(WAIT, &cancel).map_err(BenchError::other)?;

          seen += followed.lines.iter().filter(|line| !line.lost).count() as u64;

          if matches!(followed.following, Following::Ended(_)) {
            break;
          }
        }

        writer
          .join()
          .map_err(|_| BenchError::Check("the writer thread finished".to_owned()))?
          .map_err(BenchError::other)?;

        check(seen >= lines, "the follower sees every line the writer wrote")?;
        seen_all.set(seen_all.get() + seen);
        reads.set(follower.reads());

        Ok((store, follower))
      },
    )
  })?;

  suite.note(format!(
    "journey/follow-10k: the follower read the run {} times in its last run (timing-dependent)",
    reads.get()
  ));

  Ok(())
}
