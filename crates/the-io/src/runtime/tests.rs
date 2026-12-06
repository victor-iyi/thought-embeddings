//! The runtime: one per process, its threads marked, a new one in a forked child, and work it spawns awaited from
//! a caller's own runtimes.

use the_store::Cancel;
use the_store::io::Lane;

use super::*;
use crate::testing::on_user_runtime;
use crate::{block_on, blocking, compute};

#[test]
fn the_runtime_is_built_once_and_its_threads_are_marked() -> Result<(), IoError> {
  let first = try_runtime()?;
  let again = runtime();

  assert!(std::ptr::eq(first, again));
  assert_eq!(runtimes_built(), 1);

  let cancel = Cancel::new();
  let seen = block_on(
    async {
      (
        the_store::io::on_runtime(),
        std::thread::current().name().map(str::to_owned),
      )
    },
    &cancel,
  )?;

  assert_eq!(seen, (true, Some("the-io".to_owned())));
  assert_eq!(first.metrics().num_workers(), workers());
  assert_eq!(workers_from(None), 2);
  assert_eq!(workers_from(Some("0".into())), 1);
  assert_eq!(workers_from(Some("9".into())), 8);

  Ok(())
}

#[test]
#[expect(
  clippy::disallowed_methods,
  reason = "runs work on the child's runtime directly, from a plain thread"
)]
fn a_forked_child_gets_a_new_runtime() -> Result<(), IoError> {
  /// A runtime of its own, so the process's runtime is left alone.
  static CELL: PerProcess<Runtime> = PerProcess::new();

  let parent = std::process::id();
  let child = parent.wrapping_add(1);
  let builds = AtomicUsize::new(0);
  let count = || {
    builds.fetch_add(1, Ordering::SeqCst);
  };

  let first = runtime_in(&CELL, parent, count)?;
  let again = runtime_in(&CELL, parent, count)?;
  let forked = runtime_in(&CELL, child, count)?;

  assert!(std::ptr::eq(first, again), "one runtime per process");
  assert!(!std::ptr::eq(first, forked), "the child builds its own");
  assert_eq!(builds.load(Ordering::SeqCst), 2);
  assert_eq!(forked.block_on(async { 6 * 7 }), 42, "and it runs work");

  Ok(())
}

#[test]
fn two_sequential_user_runtimes_await_work_spawned_on_the_io() {
  for round in 0..2 {
    let (computed, blocked) = on_user_runtime(async {
      let cancel = Cancel::new();
      let computed = compute(None, &cancel, move |_| round * 10).await;
      let blocked = blocking(Lane::Leaf, &cancel, move |_| round + 1).await;

      (computed.ok(), blocked.ok())
    });

    assert_eq!(
      (computed, blocked),
      (Some(round * 10), Some(round + 1)),
      "round {round}"
    );
  }
}
