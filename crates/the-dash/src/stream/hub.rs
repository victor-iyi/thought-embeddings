//! The streams open now, each with the runs it carries and a queue bounded in messages and in bytes; a stream whose
//! queue is full is dropped, and its client reconnects from its last id. The hub also holds what the newest scan of the
//! run list saw, and the requests that wait for the scan to catch up with the store.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use the_runs::list::RunSummary;
use the_runs::reader;
use the_store::{Cancel, Key};
use tokio::sync::mpsc::error::{TryRecvError, TrySendError};
use tokio::sync::mpsc::{Receiver, Sender, channel};
use tokio::sync::oneshot;

use super::render::line_body;
use crate::api::{Now, Source};

// Far above the requests a page makes at once; a request past it lists the store itself, as with no scan.
/// The most requests that wait at once for the scan to catch up.
const ASKS: usize = 256;

/// A request's wait for the scan to catch up: answered with what that pass saw.
pub(crate) type Ask = oneshot::Sender<Arc<Scanned>>;

/// One message for a stream; cloned once per stream that carries it, which costs a count, never a copy.
#[derive(Clone, Debug)]
pub(crate) enum Message {
  /// A whole line of a run's journal, as it was written, rendered once for every stream.
  Line {
    /// The run.
    run: Key,
    /// The line's `seq`.
    seq: u64,
    /// Its `line` message but the `id:` field each stream writes for itself: what every stream sends alike.
    body: Bytes,
  },
  /// What changed in the run list: `{"changed": [...], "removed": [...]}`.
  Runs(Arc<str>),
  /// The counts, the heartbeat and the home page's panels.
  Now(Arc<str>),
  /// Every job of the server: `{"jobs": [...]}`.
  Jobs(Arc<str>),
  /// New output of one job, by its end offset: `{"id": ..., "to": ...}`.
  JobLog(Arc<str>),
}

impl Message {
  /// The bytes it holds, as a queue's byte bound counts them.
  fn bytes(&self) -> usize {
    match self {
      Self::Line { body, .. } => body.len(),
      Self::Runs(text) | Self::Now(text) | Self::Jobs(text) | Self::JobLog(text) => text.len(),
    }
  }

  /// The `line` message of line `seq` of `run`, `text` as the journal wrote it without its newline, read from
  /// `source` (the live folder, or a segment sealed before the tail saw the line there). Shown by the `#[cfg(test)]`
  /// test `two_streams_of_one_run_get_the_same_bytes_of_each_line`.
  pub(crate) fn line(run: Key, seq: u64, source: reader::Source, text: &str) -> Self {
    let source = Source::of_line(&run, source, seq);

    Self::Line {
      run,
      seq,
      body: line_body(run, seq, &source, text),
    }
  }
}

/// What the newest scan of the run list saw, in [`the_runs::list()`]'s order.
#[derive(Debug)]
pub(crate) struct Scanned {
  /// The summaries as listed, before claims are merged: who holds a device.
  pub(crate) listed: Vec<RunSummary>,
  /// The summaries, settled: claims merged and foreign runs marked.
  pub(crate) summaries: Vec<RunSummary>,
  /// Each summary's row as JSON, by index.
  pub(crate) rows: Vec<Arc<str>>,
  /// The `now` data, before any event is read.
  pub(crate) head: Now,
  /// The `now` data as it was sent.
  #[cfg_attr(
    not(test),
    expect(dead_code, reason = "the stream sends its copy kept with the latest messages")
  )]
  pub(crate) now: Arc<str>,
  /// The scans before this one.
  #[cfg_attr(not(test), expect(dead_code, reason = "read by the tests, which count the scans"))]
  pub(crate) scan: u64,
  /// When the scan began: what it saw is no newer.
  pub(crate) at: std::time::Instant,
}

/// One open stream.
#[derive(Debug)]
struct Subscriber {
  /// Its id.
  id: u64,
  /// The runs it carries.
  runs: BTreeSet<Key>,
  /// Its queue.
  queue: Sender<Message>,
  /// The bytes its queue holds now.
  held: Arc<AtomicUsize>,
}

/// The receiving end of a stream's queue, which counts the bytes it hands out against the queue's byte bound.
#[derive(Debug)]
pub(crate) struct Queue {
  /// The messages.
  receiver: Receiver<Message>,
  /// The bytes the queue holds now.
  held: Arc<AtomicUsize>,
}

impl Queue {
  /// The next message, waiting for one; `None` once the stream is closed.
  pub(crate) async fn recv(&mut self) -> Option<Message> {
    let message = self.receiver.recv().await?;
    self.held.fetch_sub(message.bytes(), Ordering::Relaxed);

    Some(message)
  }

  /// The next message, if one waits.
  ///
  /// # Errors
  ///
  /// [`TryRecvError::Empty`] when none waits, [`TryRecvError::Disconnected`] once the stream is closed.
  pub(crate) fn try_recv(&mut self) -> Result<Message, TryRecvError> {
    let message = self.receiver.try_recv()?;
    self.held.fetch_sub(message.bytes(), Ordering::Relaxed);

    Ok(message)
  }
}

/// What the hub holds.
#[derive(Debug, Default)]
struct Inner {
  /// The next stream's id.
  next: u64,
  /// The streams open now.
  subscribers: Vec<Subscriber>,
  /// Set when the server stops: no stream opens again.
  closed: bool,
  /// The newest `runs` message, as a whole list, for a stream that opens.
  runs: Option<Arc<str>>,
  /// The newest `now` message.
  now: Option<Arc<str>>,
  /// The newest `jobs` message.
  jobs: Option<Arc<str>>,
  /// What the newest scan saw.
  scanned: Option<Arc<Scanned>>,
  /// The requests waiting for the scan's next pass.
  asks: Vec<Ask>,
  /// Fired to wake the scan thread for a pass; `None` while no scan thread runs.
  wake: Option<Cancel>,
}

impl Inner {
  /// Lets go of every stream whose receiver is gone: a body that ended without unsubscribing leaves nothing behind.
  fn prune(&mut self) {
    self.subscribers.retain(|subscriber| !subscriber.queue.is_closed());
  }
}

/// The streams open now.
#[derive(Debug)]
pub(crate) struct Hub {
  /// The streams and the newest messages.
  inner: Mutex<Inner>,
  /// How many messages wait for one stream before it is dropped.
  queue: usize,
  /// How many bytes of messages wait for one stream before it is dropped.
  bytes: usize,
}

impl Hub {
  /// No stream yet; each will hold at most `queue` waiting messages and `bytes` of them (at least one message, of any
  /// size).
  pub(crate) fn new(queue: usize, bytes: usize) -> Self {
    Self {
      inner: Mutex::new(Inner::default()),
      queue: queue.max(1),
      bytes,
    }
  }

  /// Opens a stream carrying `runs`; `None` once the server stops.
  pub(crate) fn subscribe(&self, runs: BTreeSet<Key>) -> Option<(u64, Queue)> {
    let mut inner = crate::locked(&self.inner);

    if inner.closed {
      return None;
    }

    let (queue, receiver) = channel(self.queue);
    let held = Arc::new(AtomicUsize::new(0));
    let id = inner.next;
    inner.next += 1;
    inner.subscribers.push(Subscriber {
      id,
      runs,
      queue,
      held: Arc::clone(&held),
    });

    Some((id, Queue { receiver, held }))
  }

  /// Closes stream `id`.
  pub(crate) fn unsubscribe(&self, id: u64) {
    crate::locked(&self.inner)
      .subscribers
      .retain(|subscriber| subscriber.id != id);
  }

  /// Closes every stream and opens no other.
  pub(crate) fn close(&self) {
    let mut inner = crate::locked(&self.inner);

    inner.closed = true;
    inner.subscribers.clear();
    inner.asks.clear();
    inner.wake = None;
  }

  /// Whether any stream is open.
  pub(crate) fn subscribed(&self) -> bool {
    let mut inner = crate::locked(&self.inner);
    inner.prune();

    !inner.subscribers.is_empty()
  }

  /// The runs some stream carries.
  pub(crate) fn wanted(&self) -> BTreeSet<Key> {
    let mut inner = crate::locked(&self.inner);
    inner.prune();

    inner
      .subscribers
      .iter()
      .flat_map(|subscriber| subscriber.runs.iter().copied())
      .collect()
  }

  /// The newest `runs`, `now` and `jobs` messages, as whole lists.
  pub(crate) fn latest(&self) -> Vec<Message> {
    let inner = crate::locked(&self.inner);

    [
      inner.runs.clone().map(Message::Runs),
      inner.now.clone().map(Message::Now),
      inner.jobs.clone().map(Message::Jobs),
    ]
    .into_iter()
    .flatten()
    .collect()
  }

  /// Keeps the newest whole run list and `now` data for streams that open later.
  pub(crate) fn keep_latest(&self, runs: Arc<str>, now: Arc<str>) {
    let mut inner = crate::locked(&self.inner);

    inner.runs = Some(runs);
    inner.now = Some(now);
  }

  /// Sends `jobs`, every job of the server, to every stream, and keeps it for streams that open later.
  pub(crate) fn send_jobs(&self, jobs: Arc<str>) {
    let mut inner = crate::locked(&self.inner);

    inner.jobs = Some(Arc::clone(&jobs));
    deliver(&mut inner.subscribers, None, &[Message::Jobs(jobs)], self.bytes);
  }

  /// Keeps what the newest scan saw, for readers of the run list.
  pub(crate) fn publish(&self, scanned: Arc<Scanned>) {
    crate::locked(&self.inner).scanned = Some(scanned);
  }

  /// What the newest scan saw; `None` before the first scan.
  pub(crate) fn scanned(&self) -> Option<Arc<Scanned>> {
    crate::locked(&self.inner).scanned.clone()
  }

  /// Asks the scan thread for a pass and wakes it: the receiver gets what that pass saw. `None` where no scan thread
  /// runs, once the server stops, or past [`ASKS`] waiting requests; the receiver errs when the pass fails.
  pub(crate) fn ask(&self) -> Option<oneshot::Receiver<Arc<Scanned>>> {
    let mut inner = crate::locked(&self.inner);

    if inner.closed || inner.asks.len() >= ASKS {
      return None;
    }

    let wake = inner.wake.clone()?;
    let (ask, answer) = oneshot::channel();
    inner.asks.push(ask);
    drop(inner);

    wake.cancel();

    Some(answer)
  }

  /// The scan thread's next round: `wake` is what a request fires from now on, and the requests that asked before are
  /// taken, both under one lock, so no request is missed between two rounds. `None` says the scan thread leaves: the
  /// requests waiting are let go, and their receivers err.
  pub(crate) fn next_round(&self, wake: Option<Cancel>) -> Vec<Ask> {
    let mut inner = crate::locked(&self.inner);

    if inner.closed {
      return Vec::new();
    }

    inner.wake = wake;

    std::mem::take(&mut inner.asks)
  }

  /// Sends `messages`, in order, to every stream that carries `run` (every stream for `None`), under one lock: the
  /// first message a stream's queue has no room for, in messages or in bytes, drops that stream, and a stream whose
  /// receiver is gone goes silently. Never waits: the queues are bounded and only tried.
  pub(crate) fn send_batch(&self, run: Option<&Key>, messages: &[Message]) {
    if messages.is_empty() {
      return;
    }

    #[cfg(test)]
    if let Some(run) = run {
      super::counts::locked_for(run, 0, 1);
    }

    deliver(&mut crate::locked(&self.inner).subscribers, run, messages, self.bytes);
  }

  /// [`Hub::send_batch`] for `run`'s lines: `rendered` when the caller rendered them, else what `render` gives,
  /// called under the lock and only when some stream carries the run. Whether a stream carries it.
  ///
  /// A stream that opens after this lock reads the run's view itself, which the lines reached first; so a caller
  /// that renders only for the runs it knew were streamed misses no stream.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tail_renders_for_a_stream_that_opened_since_it_was_planned`.
  pub(crate) fn send_run(
    &self,
    run: &Key,
    rendered: Option<&[Message]>,
    render: impl FnOnce() -> Vec<Message>,
  ) -> bool {
    if rendered.is_some_and(<[Message]>::is_empty) {
      return false;
    }

    #[cfg(test)]
    super::counts::locked_for(run, 0, 1);

    let mut inner = crate::locked(&self.inner);

    if !inner.subscribers.iter().any(|subscriber| subscriber.runs.contains(run)) {
      return false;
    }

    let made;
    let messages = if let Some(messages) = rendered {
      messages
    } else {
      made = render();
      &made
    };

    deliver(&mut inner.subscribers, Some(run), messages, self.bytes);

    true
  }
}

/// Sends `messages`, in order, to each of `subscribers` that carries `run` (every one for `None`), as
/// [`Hub::send_batch`] says; a queue holding something already takes no message past `bytes` in all.
///
/// # Examples
///
/// Shown through [`Hub::send_batch`] by the `#[cfg(test)]` test `a_batch_takes_each_lock_once`.
fn deliver(subscribers: &mut Vec<Subscriber>, run: Option<&Key>, messages: &[Message], bytes: usize) {
  subscribers.retain(|subscriber| {
    if run.is_some_and(|run| !subscriber.runs.contains(run)) {
      return true;
    }

    for message in messages {
      let size = message.bytes();
      let before = subscriber.held.fetch_add(size, Ordering::Relaxed);

      if before > 0 && before + size > bytes {
        subscriber.held.fetch_sub(size, Ordering::Relaxed);
        tracing::info!(
          stream = subscriber.id,
          "a slow stream was dropped; its client reconnects"
        );

        return false;
      }

      match subscriber.queue.try_send(message.clone()) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => {
          subscriber.held.fetch_sub(size, Ordering::Relaxed);
          tracing::info!(
            stream = subscriber.id,
            "a slow stream was dropped; its client reconnects"
          );

          return false;
        }
        Err(TrySendError::Closed(_)) => return false,
      }
    }

    true
  });
}
