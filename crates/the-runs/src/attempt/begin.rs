//! The start of an attempt: reconcile, restore, join, follow the pins, `open.json`, the journal and its first lines.

use the_store::Store;

use crate::error::RunsError;
use crate::event::{Event, Open, Same};
use crate::journal::EventSink;
use crate::live::{Live, read_open};
use crate::pins;
use crate::segment::chain::{self, Chain, Joined, Restore};

/// An attempt that has begun: what its caller goes on with.
#[derive(Debug)]
pub struct Begun {
  /// The chain as the start found it, after reconciling (a trainer hands `unpushed` to its uploader).
  pub chain: Chain,
  /// The state restored, if any.
  pub restore: Option<Restore>,
  /// Where the attempt joined, and the next ordinal.
  pub joined: Joined,
  /// The attempt's journal, its first lines written.
  pub sink: EventSink,
  /// The unit the restored state holds; 0 without one.
  pub unit: u64,
}

/// Begins an attempt of the run `live` holds the lock of.
///
/// The chain is reconciled and the newest state that verifies is found through `reading` (which may carry a tier);
/// the attempt joins after the head, and the pins of `local` follow the chain. `open` makes the attempt's open file
/// once the join is known; its run, attempt number and id are set to the join's. It replaces the folder's
/// `open.json` (the one before is read first), the journal starts (a tail past the head is kept as lost work), and
/// the first lines are written: `open` on an empty chain, and `resume` on a joined chain or on any attempt after the
/// first, so both on a later attempt that finds an empty chain. The `resume` line's `same` compares the open file
/// before with the new one.
///
/// # Errors
///
/// The errors of the chain, the pins, the live folder and the journal.
pub fn begin(
  reading: &Store,
  local: &Store,
  live: &Live,
  epoch: &str,
  open: impl FnOnce(&Joined) -> Open,
) -> Result<Begun, RunsError> {
  let run = *live.run();

  let chain = chain::reconcile(reading, live, epoch)?;
  let restore = chain::restorable(reading, &chain)?;
  let joined = chain::join(&chain, restore.as_ref(), live)?;
  pins::follow(local, &run, &chain)?;

  // The attempt before wrote the folder's `open.json`: what stayed the same is read from it before it is replaced.
  let before = read_open(live.dir())?;
  let open = Open {
    run,
    attempt: joined.attempt.number,
    id: joined.attempt.id.clone(),
    ..open(&joined)
  };
  live.write_open(&open)?;

  let mut sink = EventSink::start(live, &joined)?;
  let unit = restore.as_ref().map_or(0, |restore| restore.unit);
  let same = same(before.as_ref(), &open);

  // An empty chain holds no `open` line, so a later attempt writes one too: the stream must name its recipe. Every
  // attempt after the first writes its `resume` line, with what it does again and what stayed the same.
  if joined.after.is_none() {
    sink.emit(0, Event::Open(Box::new(open)))?;
  }

  if joined.after.is_some() || joined.attempt.number > 1 {
    sink.emit(unit, joined.resume(same))?;
  }

  Ok(Begun {
    chain,
    restore,
    joined,
    sink,
    unit,
  })
}

/// What stayed the same since the attempt that wrote `before`; nothing is known to be the same without it.
fn same(before: Option<&Open>, now: &Open) -> Same {
  let Some(before) = before else {
    return Same::default();
  };

  Same {
    machine: before.host.name == now.host.name,
    build: before.build == now.build,
    device: before.device.get("id") == now.device.get("id"),
    tuning: before.device.get("tuning") == now.device.get("tuning"),
  }
}
