//! The uploader's thread: waits for work, pushes one artifact at a time without holding the queue, reads each
//! answer as the uploader's rules say, and tries a failed push again on a timer that backs off.

use std::time::{Duration, Instant};

use the_store::{Key, Pushed, Store, StoreError};

use super::queue::Item;
use super::{Lost, RETRY_MAX, Shared, Superseded};

/// What one drain ended with.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Drained {
  /// A push went through.
  pub(super) pushed: bool,
  /// The last push failed and waits to be tried again.
  pub(super) failed: bool,
}

/// The thread's loop: push what can be pushed, then wait for something new, or for the time to try a failed push
/// again; leave after one last try once closing.
pub(super) fn run(shared: &Shared, store: &Store, retry_first: Duration) {
  // Failed tries in a row: the wait before the next one doubles with each.
  let mut failures = 0_u32;

  loop {
    let due = (failures > 0).then(|| Instant::now() + backoff(retry_first, failures));

    let closing = {
      let mut queue = shared.lock();

      while !queue.closing && (!queue.fresh || queue.next().is_none()) {
        // A retry is first in `next`, so trying it on the timer keeps the chain's order on the tier.
        let retry = queue.retry.is_some() && queue.next().is_some();

        if let Some(due) = due.filter(|_| retry)
          && Instant::now() >= due
        {
          break;
        }

        queue.fresh = false;
        queue.idle = true;
        shared.wake.notify_all();

        queue = match due.filter(|_| retry) {
          Some(due) => {
            shared
              .wake
              .wait_timeout(queue, due.saturating_duration_since(Instant::now()))
              .unwrap_or_else(std::sync::PoisonError::into_inner)
              .0
          }
          None => shared
            .wake
            .wait(queue)
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        };
      }

      queue.idle = false;
      queue.fresh = false;
      queue.closing
    };

    failures = failed_in_row(failures, drain(shared, store));

    if closing {
      let mut queue = shared.lock();
      queue.idle = true;
      shared.wake.notify_all();

      return;
    }
  }
}

/// The wait before the next try after `failures` failed ones in a row: `first`, doubled after each failure after the
/// first, never above [`RETRY_MAX`].
pub(super) fn backoff(first: Duration, failures: u32) -> Duration {
  let doublings = failures.saturating_sub(1).min(31);

  first.saturating_mul(1 << doublings).min(RETRY_MAX.max(first))
}

/// The failed tries in a row after a drain that ended `drained`, `failures` before it: a push that went through resets
/// the count, so a failure after it is the first again.
pub(super) fn failed_in_row(failures: u32, drained: Drained) -> u32 {
  match (drained.failed, drained.pushed) {
    (false, _) => 0,
    (true, true) => 1,
    (true, false) => failures.saturating_add(1),
  }
}

/// Pushes until nothing is left, a push fails, or the run is superseded.
fn drain(shared: &Shared, store: &Store) -> Drained {
  let mut drained = Drained::default();

  // One push at a time, in queue order: the order is the point (a segment before the ones after it, before the
  // state it names).
  loop {
    let Some(item) = take(shared) else { return drained };
    let key = item.key();
    let answer = store.push_one(&key);

    let mut queue = shared.lock();
    queue.in_flight = None;

    match answer {
      Ok(Pushed::Uploaded) => {
        drained.pushed = true;
        queue.counts.uploaded += 1;
        queue.done(item);
      }
      Ok(Pushed::Same) => {
        drained.pushed = true;
        queue.counts.same += 1;
        queue.done(item);
      }
      // A store with no tier: nothing to push, nothing to count.
      Ok(Pushed::NoTier) => queue.done(item),
      Ok(Pushed::Differs { theirs }) => match item {
        Item::Segment(_) | Item::Record(_) => {
          let lost = if matches!(item, Item::Segment(_)) {
            Lost::Segment
          } else {
            Lost::Record
          };

          queue.superseded = Some(Superseded { lost, key, theirs });
          queue.warn(
            "superseded",
            format!("the tier holds {key} with output {theirs}: another worker published it first"),
          );
          drop(queue);

          if lost == Lost::Record {
            set_aside(shared, store, &key);
          }

          return drained;
        }
        Item::Best(_) | Item::State(_) => {
          queue.counts.corrupt += 1;
          queue.warn(
            "state_differs",
            format!("the tier holds state {key} with output {theirs}, which no other attempt can write"),
          );
          queue.done(item);
        }
        Item::Report(_) => {
          queue.warn(
            "report_differs",
            format!("the tier holds report {key} with output {theirs}"),
          );
          queue.done(item);
        }
      },
      Err(StoreError::NothingToPush { .. }) => {
        // Trying again changes nothing. A segment that cannot go up leaves a gap, so none after it is pushed.
        if let Item::Segment(_) = item {
          let behind = queue.segments.len() as u64;

          queue.deferring = true;
          queue.counts.deferred += behind;
          queue.segments.clear();
          queue.states.clear();
        }

        queue.warn(
          "missing",
          format!("{key} has no verified local copy to push; left for the next attempt"),
        );
        queue.done(item);
      }
      Err(error) => {
        queue.counts.failed += 1;
        queue.retry = Some(item);
        queue.warn(
          "failed",
          format!("pushing {key} failed, tried again shortly, before anything after it: {error}"),
        );
        drained.failed = true;

        return drained;
      }
    }
  }
}

/// The next push, marked as in flight.
fn take(shared: &Shared) -> Option<Item> {
  let mut queue = shared.lock();
  let item = queue.next()?;
  queue.in_flight = Some(item);

  Some(item)
}

/// Sets the local record aside, by key and its local output, so this store reads the tier's from now on.
fn set_aside(shared: &Shared, store: &Store, record: &Key) {
  let local = store.without_tier();

  let moved = local.manifest(record).and_then(|manifest| match manifest {
    Some(manifest) => store.set_aside(record, &manifest.output),
    None => Ok(false),
  });

  match moved {
    Ok(true) => tracing::info!(%record, "set the local record aside: the tier's is the run's"),
    Ok(false) => {}
    Err(error) => shared.lock().warn(
      "set_aside",
      format!("the lost record {record} could not be set aside: {error}"),
    ),
  }
}

impl Item {
  /// The key the item pushes.
  fn key(self) -> Key {
    match self {
      Item::Segment(key) | Item::Best(key) | Item::State(key) | Item::Record(key) | Item::Report(key) => key,
    }
  }
}
