//! The uploader's thread: waits for work, pushes one artifact at a time without holding the queue, and reads each
//! answer as the uploader's rules say.

use the_store::{Key, Pushed, Store, StoreError};

use super::queue::Item;
use super::{Lost, Shared, Superseded};

/// The thread's loop: push what can be pushed, then wait for something new; leave after one last try once closing.
pub(super) fn run(shared: &Shared, store: &Store) {
  loop {
    let closing = {
      let mut queue = shared.lock();

      while !queue.closing && (!queue.fresh || queue.next().is_none()) {
        queue.fresh = false;
        queue.idle = true;
        shared.wake.notify_all();

        queue = shared
          .wake
          .wait(queue)
          .unwrap_or_else(std::sync::PoisonError::into_inner);
      }

      queue.idle = false;
      queue.fresh = false;
      queue.closing
    };

    drain(shared, store);

    if closing {
      let mut queue = shared.lock();
      queue.idle = true;
      shared.wake.notify_all();

      return;
    }
  }
}

/// Pushes until nothing is left, a push fails, or the run is superseded.
fn drain(shared: &Shared, store: &Store) {
  // One push at a time, in queue order: the order is the point (a segment before the ones after it, before the
  // state it names).
  loop {
    let Some(item) = take(shared) else { return };
    let key = item.key();
    let answer = store.push_one(&key);

    let mut queue = shared.lock();
    queue.in_flight = None;

    match answer {
      Ok(Pushed::Uploaded) => {
        queue.counts.uploaded += 1;
        queue.done(item);
      }
      Ok(Pushed::Same) => {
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

          return;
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
          format!("pushing {key} failed, tried again with the next segment: {error}"),
        );

        return;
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
