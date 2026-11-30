//! The scan thread: one plain thread that, four times a second, polls a follower of each journal some stream carries
//! or whose run, still without a record, has its columns kept (side by side on the store's call lane, each line encoded
//! and rendered once); once a second while a stream is open, and at once when a request asks for it, it scans the run
//! list, re-summarising only what changed, and sends what changed as `runs` and `now` messages; and it starts the
//! tier's claims listing as a job of its own, so a slow mount never holds up a line.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::value::RawValue;
use the_runs::list::RunSummary;
use the_runs::reader::{Following, ReadLine, RunFollower};
use the_runs::{ReadOptions, reader};
use the_store::io::Lane;
use the_store::{Cancel, Key, Store};

use super::hub::Hub;
use super::listing::{Listing, scan_and_send};
use super::{Message, StreamError};
use crate::api::Columns;
use crate::error::DashError;
use crate::http::Shared;

/// How often the open journals are polled.
const TICK: Duration = Duration::from_millis(250);

/// How many ticks between two scans of the run list: once a second.
const SCAN_EVERY: u64 = 4;

/// The run list as [`the_runs::list()`] reads it: pins, live folders and one small JSON per run; it walks no chain,
/// reads no tier manifest and lists no claim. The scan's full listing.
///
/// # Errors
///
/// The errors of [`the_runs::list()`].
pub(super) fn scan(store: &Store) -> Result<Vec<RunSummary>, DashError> {
  Ok(the_runs::list(store)?)
}

/// One tailed run: its follower once opened, and the insert of the run's kept columns it caught up with.
#[derive(Debug, Default)]
struct Tail {
  /// The follower, opened once; `None` before it opens, after it failed, and once the run ended.
  follower: Option<RunFollower>,
  /// Whether the follower's next batch is its first, which holds the whole run.
  first: bool,
  /// The insert of the run's kept columns this tail caught up with; `None` while none is kept.
  generation: Option<u64>,
  /// The follower said the run ended: it opens again only once a trainer holds the run.
  ended: bool,
  /// The follower failed to open or read, and said so once: it is tried again at the next scan.
  failed: bool,
}

/// The scan thread.
#[derive(Debug)]
pub(crate) struct Tailer {
  /// Fired to stop it: its wait for the next tick ends at once.
  cancel: Cancel,
  /// The thread.
  thread: Option<JoinHandle<()>>,
}

impl Tailer {
  /// Starts the scan thread over `shared`; it holds `shared` weakly and leaves when the server is gone or stops.
  ///
  /// # Errors
  ///
  /// [`StreamError::Tailer`] when the thread cannot start.
  pub(crate) fn start(shared: Arc<Shared>) -> Result<Self, StreamError> {
    Self::with_tick(shared, TICK)
  }

  /// [`Tailer::start`], polling every `tick`.
  ///
  /// # Errors
  ///
  /// [`StreamError::Tailer`] when the thread cannot start.
  pub(crate) fn with_tick(shared: Arc<Shared>, tick: Duration) -> Result<Self, StreamError> {
    let cancel = Cancel::new();
    let weak = Arc::downgrade(&shared);
    drop(shared);

    let thread = {
      let cancel = cancel.clone();

      std::thread::Builder::new()
        .name("the-dash-scan".to_owned())
        .spawn(move || run(&weak, &cancel, tick))
        .map_err(|error| StreamError::Tailer(error.to_string()))?
    };

    Ok(Self {
      cancel,
      thread: Some(thread),
    })
  }

  /// Stops the scan thread and waits for it: at once, since its wait for the next tick ends when told.
  ///
  /// # Errors
  ///
  /// [`StreamError::Tailer`] when its thread panicked.
  pub(crate) fn stop(mut self) -> Result<(), StreamError> {
    self.cancel.cancel();

    match self.thread.take() {
      Some(thread) => thread
        .join()
        .map_err(|_| StreamError::Tailer("its thread panicked".to_owned())),
      None => Ok(()),
    }
  }
}

impl Drop for Tailer {
  fn drop(&mut self) {
    self.cancel.cancel();
  }
}

/// The scan thread's loop.
fn run(shared: &Weak<Shared>, cancel: &Cancel, tick: Duration) {
  debug_assert!(
    !the_store::io::on_runtime(),
    "the scan thread reads files, and this is an async runtime thread"
  );

  let mut tails: HashMap<Key, Tail> = HashMap::new();
  let mut listing = Listing::new();
  let listing_claims = Arc::new(AtomicBool::new(false));
  let mut ticks: u64 = 0;
  let _leaving = Leaving(shared);

  loop {
    // A request that asks for a pass fires this round's wake, so the wait below ends at once.
    let wake = cancel.child();

    {
      let Some(strong) = shared.upgrade() else { return };

      if strong.stopping.load(Ordering::SeqCst) {
        return;
      }

      let asks = strong.hub.next_round(Some(wake.clone()));
      let scanning = ticks.is_multiple_of(SCAN_EVERY) || !asks.is_empty();
      let mut scanned = false;

      if scanning {
        // With no stream open nobody reads the messages: the latest kept stay, and the first scan after a stream
        // opens sends what changed since them, which is what that stream was sent first. A request that asked is
        // answered all the same.
        if strong.hub.subscribed() || !asks.is_empty() {
          match scan_and_send(&strong, &mut listing) {
            Ok(()) => scanned = true,
            Err(error) => tracing::warn!(%error, "the scan of the run list failed"),
          }
        }

        let streamed = strong.hub.wanted();

        plan_tails(&mut tails, streamed, &crate::locked(&strong.columns));
      }

      // The live journals are local: a slow mount never holds up a tail.
      let local = strong.store.without_tier();

      poll_tails(&local, &strong.columns, &strong.hub, &mut tails, scanning);

      // Answered once the tails were polled, so the views hold every line written before the request asked; after a
      // failed pass the asks are dropped, and each request reads the store itself.
      if scanned && let Some(seen) = strong.hub.scanned() {
        for ask in asks {
          let _ = ask.send(Arc::clone(&seen));
        }
      }

      list_claims(shared, &strong, &listing_claims);
    }

    ticks += 1;

    if wake.wait_timeout(tick) && cancel.is_cancelled() {
      return;
    }
  }
}

/// Tells the hub the scan thread left, however it leaves: the requests still waiting for a pass are let go.
struct Leaving<'a>(&'a Weak<Shared>);

impl Drop for Leaving<'_> {
  fn drop(&mut self) {
    if let Some(shared) = self.0.upgrade() {
      drop(shared.hub.next_round(None));
    }
  }
}

/// Starts the tier's claims listing as one job on the store's call lane when its period has gone by and none is in
/// flight; the job holds the server weakly and upgrades it only for the call.
fn list_claims(weak: &Weak<Shared>, shared: &Shared, listing: &Arc<AtomicBool>) {
  if !shared.claims.due(Instant::now()) || listing.swap(true, Ordering::SeqCst) {
    return;
  }

  let pool = match the_store::io::try_pool(Lane::Call) {
    Ok(pool) => pool,
    Err(error) => {
      tracing::warn!(%error, "the claims could not be listed: the call lane did not start");
      listing.store(false, Ordering::SeqCst);

      return;
    }
  };

  let (weak, listing) = (weak.clone(), Arc::clone(listing));

  pool.spawn(move || {
    if let Some(shared) = weak.upgrade() {
      shared.claims.poll(Instant::now());
    }

    listing.store(false, Ordering::SeqCst);
  });
}

/// Keeps the tails of the journals a line must reach, a stream that carries its run (`streamed`) or kept `columns` of
/// a run with no record yet, and adds the missing ones. A tail already running stays as it is.
fn plan_tails(tails: &mut HashMap<Key, Tail>, streamed: BTreeSet<Key>, columns: &Columns) {
  let mut wanted = streamed;
  wanted.extend(columns.growing().map(|(run, _)| *run));

  tails.retain(|run, _| wanted.contains(run));

  for run in wanted {
    tails.entry(run).or_default();
  }
}

/// What one poll of a tail read, before the columns and the streams are given it.
#[derive(Debug)]
struct Polled {
  /// The follower's first batch, which holds the whole run.
  first: bool,
  /// The lines that are not lost, in order.
  lines: Vec<ReadLine>,
  /// Each line's encoding where one was made: for every line a stream is sent, so it is encoded once for both.
  texts: Vec<Option<Box<RawValue>>>,
  /// The `line` messages for the streams that carry the run, each rendered once for all of them.
  messages: Vec<Message>,
}

/// Polls every tail once, side by side on the store's call lane (as many at once as it has threads; a lone tail on
/// this thread), then gives each run's lines to its kept columns and its streams, one run after another in key order.
/// What a run's lines give does not depend on how the polls were spread.
fn poll_tails(local: &Store, columns: &Mutex<Columns>, hub: &Hub, tails: &mut HashMap<Key, Tail>, scanning: bool) {
  let mut order: Vec<(&Key, &mut Tail)> = tails.iter_mut().collect();
  order.sort_unstable_by_key(|(run, _)| **run);

  let mut polled: Vec<Option<Polled>> = std::iter::repeat_with(|| None).take(order.len()).collect();
  let pool = the_store::io::try_pool(Lane::Call).ok().filter(|_| order.len() > 1);

  match pool {
    Some(pool) => pool.scope(|scope| {
      for ((run, tail), slot) in order.iter_mut().zip(&mut polled) {
        let (run, tail) = (*run, &mut **tail);

        scope.spawn(move |_| *slot = read_tail(local, run, tail, scanning));
      }
    }),
    None => {
      for ((run, tail), slot) in order.iter_mut().zip(&mut polled) {
        *slot = read_tail(local, run, tail, scanning);
      }
    }
  }

  for ((run, tail), polled) in order.into_iter().zip(polled) {
    if let Some(polled) = polled {
      give(local, columns, hub, run, tail, &polled);
    }
  }
}

/// Polls `run`'s follower once, opening it first when needed: adds each line to the run's kept columns and sends it to
/// the streams that carry the run. A new follower's first batch is the whole run: the columns take all of it, and the
/// streams the open stretch alone (its live folder's lines), which they drop by `seq` where they sent it already.
/// `scanning` says this tick scans: a tail that failed is tried again then, and an ended run is looked at.
#[cfg(test)]
fn poll_tail(local: &Store, columns: &Mutex<Columns>, hub: &Hub, run: &Key, tail: &mut Tail, scanning: bool) {
  if let Some(polled) = read_tail(local, run, tail, scanning) {
    give(local, columns, hub, run, tail, &polled);
  }
}

/// The reading half of a tail's poll: the follower polled, opened first when needed, and the lines a stream is sent
/// encoded and rendered; `None` when it did not open or its read failed. Takes no lock.
fn read_tail(local: &Store, run: &Key, tail: &mut Tail, scanning: bool) -> Option<Polled> {
  if tail.follower.is_none() && !open_tail(local, run, tail, scanning) {
    return None;
  }

  let journal = tail.follower.as_mut()?;

  let followed = match journal.poll() {
    Ok(followed) => followed,
    Err(error) => {
      if !tail.failed {
        tracing::warn!(%run, %error, "a run's journal could not be followed; tried again at the next scan");
      }

      tail.follower = None;
      tail.failed = true;

      return None;
    }
  };

  let first = std::mem::take(&mut tail.first);
  let lines: Vec<ReadLine> = followed.lines.into_iter().filter(|line| !line.lost).collect();

  if let Following::Ended(_) = followed.following {
    tail.follower = None;
    tail.ended = true;
  }

  // A line that does not encode is sent to no stream, and the columns try it again, as they would any line.
  let texts: Vec<Option<Box<RawValue>>> = lines
    .iter()
    .map(|line| {
      let sent = !first || line.source == reader::Source::Journal;

      sent.then(|| crate::api::encoded(&line.line).ok()).flatten()
    })
    .collect();
  let messages = lines
    .iter()
    .zip(&texts)
    .filter_map(|(line, text)| {
      let text = text.as_ref()?;

      Some(Message::line(*run, line.line.seq, line.source, text.get()))
    })
    .collect();

  Some(Polled {
    first,
    lines,
    texts,
    messages,
  })
}

/// The giving half of a tail's poll: `polled`'s lines to `run`'s kept columns, then its messages to the streams.
fn give(local: &Store, columns: &Mutex<Columns>, hub: &Hub, run: &Key, tail: &mut Tail, polled: &Polled) {
  extend_columns(local, columns, run, tail, polled);
  hub.send_batch(Some(run), &polled.messages);
}

/// Opens `run`'s follower when it may open now: once for a new tail, at a scan for one that failed, and at a scan for
/// an ended run that a trainer holds again. Whether it opened.
fn open_tail(local: &Store, run: &Key, tail: &mut Tail, scanning: bool) -> bool {
  if (tail.failed || tail.ended) && !scanning {
    return false;
  }

  if tail.ended {
    let held = the_runs::live::observe(local, run).is_ok_and(|observed| observed.is_some_and(|seen| seen.live));

    if !held {
      return false;
    }
  }

  match RunFollower::open_with(local, run, ReadOptions { system: false }) {
    Ok(follower) => {
      tail.follower = Some(follower);
      tail.first = true;
      tail.ended = false;
      tail.failed = false;

      true
    }
    Err(error) => {
      if !tail.failed {
        tracing::warn!(%run, %error, "a run's journal could not be opened; tried again at the next scan");
      }

      tail.failed = true;

      false
    }
  }
}

/// Adds `polled`'s lines to `run`'s kept columns under one lock, when kept, each with the encoding the poll made where
/// it made one; the columns drop by `seq` what they hold. Columns kept by an insert this tail has not caught up with
/// were built while it read on: one read of the run, with no lock held, gives them what they may lack first. A tail's
/// first batch is the whole run, and is that read.
fn extend_columns(local: &Store, columns: &Mutex<Columns>, run: &Key, tail: &mut Tail, polled: &Polled) {
  let Polled {
    first, lines, texts, ..
  } = polled;

  let behind = {
    let mut kept = crate::locked(columns);

    #[cfg(test)]
    super::counts::locked_for(run, 1, 0);

    match kept.growing_one(run).map(|growing| growing.generation) {
      None => {
        tail.generation = None;
        return;
      }
      Some(generation) if *first || tail.generation == Some(generation) => {
        for (line, text) in lines.iter().zip(texts) {
          match text {
            Some(text) => kept.extend_encoded(run, generation, &line.line, text),
            None => kept.extend_kept(run, generation, &line.line),
          }
        }

        tail.generation = Some(generation);
        return;
      }
      Some(generation) => generation,
    }
  };

  let read = the_runs::open_with(local, &run.to_hex(), ReadOptions { system: false });
  let reader = match read {
    Ok(reader) => reader,
    Err(error) => {
      tracing::warn!(%run, %error, "kept columns could not catch up; tried again at the next poll");
      return;
    }
  };

  let mut kept = crate::locked(columns);

  #[cfg(test)]
  super::counts::locked_for(run, 1, 0);

  // Built again meanwhile: the next poll catches up with those.
  if kept.growing_one(run).map(|growing| growing.generation) != Some(behind) {
    return;
  }

  for line in reader.lines().iter().filter(|line| !line.lost) {
    kept.extend_kept(run, behind, &line.line);
  }

  for (line, text) in lines.iter().zip(texts) {
    match text {
      Some(text) => kept.extend_encoded(run, behind, &line.line, text),
      None => kept.extend_kept(run, behind, &line.line),
    }
  }

  tail.generation = Some(behind);
}

#[cfg(test)]
mod tests;
