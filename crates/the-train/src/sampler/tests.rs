//! The memo builds each epoch's plan once for every caller that asks for it at the same time, holds no lock while it
//! builds, and gives the plan a fresh build gives.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Barrier};

use super::{EpochPlan, Memo};

/// Callers that ask for one epoch at once.
const CALLERS: usize = 8;

/// A plan of epoch `epoch`: two batches whose units name the epoch.
fn plan(epoch: u64) -> EpochPlan {
  let unit = u32::try_from(epoch).unwrap_or(u32::MAX);

  EpochPlan::new(epoch, &[vec![unit, unit + 1], vec![unit + 2]])
}

#[test]
fn concurrent_callers_of_one_epoch_share_one_build() {
  let memo = Memo::default();
  let builds = AtomicUsize::new(0);
  let barrier = Barrier::new(CALLERS);

  let plans: Vec<Arc<EpochPlan>> = std::thread::scope(|scope| {
    let callers: Vec<_> = (0..CALLERS)
      .map(|_| {
        scope.spawn(|| {
          barrier.wait();

          memo.get(3, || {
            builds.fetch_add(1, Ordering::SeqCst);
            // Long enough that every caller arrives while the build runs.
            std::thread::sleep(std::time::Duration::from_millis(50));

            plan(3)
          })
        })
      })
      .collect();

    callers.into_iter().filter_map(|caller| caller.join().ok()).collect()
  });

  assert_eq!(plans.len(), CALLERS, "every caller got a plan");
  assert_eq!(builds.load(Ordering::SeqCst), 1, "one build for every caller");
  assert!(
    plans.iter().all(|found| Arc::ptr_eq(found, &plans[0])),
    "one shared plan"
  );
  assert_eq!(*plans[0], plan(3), "the plan a fresh build gives");
  assert!(
    Arc::ptr_eq(&memo.get(3, || plan(99)), &plans[0]),
    "kept for the next caller"
  );
}

#[test]
fn a_caller_of_another_epoch_is_not_held_behind_a_build() {
  let memo = Memo::default();
  let (started, wait_started) = channel();
  let (release, wait_release) = channel::<()>();

  std::thread::scope(|scope| {
    let memo = &memo;
    let slow = scope.spawn(move || {
      memo.get(0, || {
        let _ = started.send(());
        let _ = wait_release.recv();

        plan(0)
      })
    });

    // Epoch 0 is building and waits; epoch 1 is served meanwhile, so no lock is held across the build.
    let _ = wait_started.recv();
    let other = memo.get(1, || plan(1));

    assert_eq!(*other, plan(1));

    let _ = release.send(());
    let slow = slow.join().ok();

    assert_eq!(slow.as_deref(), Some(&plan(0)), "the slow build finished");
  });

  // Epoch 1 was asked for last; a finished plan of epoch 0 is dropped once another epoch is asked for.
  assert_eq!(*memo.get(1, || plan(99)), plan(1), "the last epoch asked for is kept");
}
