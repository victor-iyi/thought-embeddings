//! `ordered`: values by index, the bound on futures in flight, start order, the lowest failure, and a cancel.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
use crate::testing::{DropFlag, SHORT, on_user_runtime};

/// The indices most tests run.
const COUNT: usize = 100;

/// The futures in flight at once in the bound test.
const LIMIT: usize = 7;

/// How often each future yields in the bound test, so futures overlap.
const YIELDS: usize = 3;

/// Why a test future failed.
#[derive(Debug)]
enum Failed {
  /// The runner's own error.
  Io(IoError),
  /// The future at this index failed.
  At(usize),
}

impl From<IoError> for Failed {
  fn from(error: IoError) -> Self {
    Self::Io(error)
  }
}

/// `count` as a limit.
fn limit(count: usize) -> NonZeroUsize {
  NonZeroUsize::new(count).expect("a limit above zero")
}

#[test]
fn ordered_collects_by_index() {
  let values = on_user_runtime(ordered(COUNT, limit(LIMIT), Cancel::new(), |i, _| async move {
    // Later indices finish first.
    for _ in 0..(COUNT - i) % 5 {
      tokio::task::yield_now().await;
    }

    Ok::<_, Failed>(i * 2)
  }));

  assert_eq!(values.ok(), Some((0..COUNT).map(|i| i * 2).collect()));
}

#[test]
fn ordered_never_has_more_than_limit_in_flight() {
  let inside = AtomicUsize::new(0);
  let peak = AtomicUsize::new(0);

  let values = on_user_runtime(ordered(COUNT, limit(LIMIT), Cancel::new(), |i, _| {
    let (inside, peak) = (&inside, &peak);

    async move {
      let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
      peak.fetch_max(now, Ordering::SeqCst);

      for _ in 0..YIELDS {
        tokio::task::yield_now().await;
      }

      inside.fetch_sub(1, Ordering::SeqCst);

      Ok::<_, Failed>(i)
    }
  }));

  assert_eq!(values.map(|values| values.len()).ok(), Some(COUNT));
  assert_eq!(peak.load(Ordering::SeqCst), LIMIT);
}

#[test]
fn ordered_starts_indices_in_order() {
  let started = Mutex::new(Vec::new());

  let values = on_user_runtime(ordered(COUNT, limit(LIMIT), Cancel::new(), |i, _| {
    started.lock().expect("no test future panicked").push(i);

    async move {
      tokio::task::yield_now().await;

      Ok::<_, Failed>(i)
    }
  }));

  assert!(values.is_ok());
  assert_eq!(
    started.into_inner().expect("no test future panicked"),
    (0..COUNT).collect::<Vec<_>>()
  );
}

#[test]
fn ordered_returns_the_lowest_failing_index_whatever_finishes_first() {
  let result = on_user_runtime(ordered(10, limit(10), Cancel::new(), |i, _| async move {
    match i {
      7 => Err(Failed::At(7)),
      3 => {
        tokio::time::sleep(SHORT).await;

        Err(Failed::At(3))
      }
      _ => Ok(i),
    }
  }));

  assert!(matches!(result, Err(Failed::At(3))), "{result:?}");
}

#[test]
fn ordered_stops_indices_above_a_failure_and_finishes_those_below() {
  let finished: Vec<_> = (0..8).map(|_| Arc::new(AtomicBool::new(false))).collect();
  let dropped: Vec<_> = (0..8).map(|_| Arc::new(AtomicBool::new(false))).collect();
  let started = AtomicUsize::new(0);

  let result = on_user_runtime(ordered(8, limit(8), Cancel::new(), |i, _| {
    started.fetch_add(1, Ordering::SeqCst);

    let finished = Arc::clone(&finished[i]);
    let flag = DropFlag(Arc::clone(&dropped[i]));

    async move {
      let _flag = flag;

      match i {
        4 => return Err(Failed::At(4)),
        0..4 => tokio::time::sleep(SHORT).await,
        _ => std::future::pending::<()>().await,
      }

      finished.store(true, Ordering::SeqCst);

      Ok(i)
    }
  }));

  let seen = |flags: &[Arc<AtomicBool>]| flags.iter().map(|flag| flag.load(Ordering::SeqCst)).collect::<Vec<_>>();

  assert!(matches!(result, Err(Failed::At(4))), "{result:?}");
  assert_eq!(
    seen(&finished),
    [true, true, true, true, false, false, false, false],
    "those below finished"
  );
  assert_eq!(
    seen(&dropped),
    [true; 8],
    "every future is gone, those above unfinished"
  );

  // With a limit, a failure starts nothing more.
  let later = AtomicUsize::new(0);
  let result = on_user_runtime(ordered(COUNT, limit(2), Cancel::new(), |i, _| {
    later.fetch_add(1, Ordering::SeqCst);

    async move {
      if i == 0 {
        return Err(Failed::At(0));
      }

      std::future::pending::<()>().await;

      Ok(i)
    }
  }));

  assert!(matches!(result, Err(Failed::At(0))), "{result:?}");
  assert_eq!(later.load(Ordering::SeqCst), 2, "only the first two started");
  assert_eq!(started.load(Ordering::SeqCst), 8);
}

#[test]
fn ordered_on_cancel_returns_cancelled() {
  let cancel = Cancel::new();
  let children = Mutex::new(Vec::new());
  let dropped: Vec<_> = (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();

  let result = on_user_runtime(async {
    let firing = cancel.clone();
    let fire = tokio::spawn(async move {
      tokio::time::sleep(SHORT).await;
      firing.cancel();
    });

    let result = ordered(4, limit(4), cancel.clone(), |i, child| {
      children.lock().expect("no test future panicked").push(child);

      let flag = DropFlag(Arc::clone(&dropped[i]));

      async move {
        let _flag = flag;
        std::future::pending::<()>().await;

        Ok::<usize, Failed>(i)
      }
    })
    .await;

    drop(fire.await);

    result
  });

  assert!(matches!(result, Err(Failed::Io(IoError::Cancelled))), "{result:?}");

  let children = children.into_inner().expect("no test future panicked");

  assert_eq!(children.len(), 4);
  assert!(children.iter().all(Cancel::is_cancelled), "every child fired");
  assert!(
    dropped.iter().all(|flag| flag.load(Ordering::SeqCst)),
    "every future dropped"
  );
}

#[test]
fn ordered_of_nothing_is_empty() {
  let cancelled = Cancel::new();
  cancelled.cancel();

  let values = on_user_runtime(ordered(
    0,
    limit(1),
    cancelled,
    |i, _| async move { Ok::<_, Failed>(i) },
  ));

  assert!(values.is_ok_and(|values| values.is_empty()));
}
