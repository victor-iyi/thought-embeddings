//! The streams open now, each with the runs it carries and a bounded queue; a stream whose queue is full is dropped,
//! and its client reconnects from its last id.

use std::collections::BTreeSet;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};

use the_store::Key;

/// One message for a stream.
#[derive(Clone, Debug)]
pub(crate) enum Message {
  /// A whole line of a run's journal, as it was written.
  Line {
    /// The run.
    run: Key,
    /// The line's `seq`.
    seq: u64,
    /// The line, without its newline.
    text: Arc<str>,
  },
  /// What changed in the run list: `{"changed": [...], "removed": [...]}`.
  Runs(Arc<str>),
  /// The counts, the heartbeat and the home page's panels.
  Now(Arc<str>),
}

/// One open stream.
#[derive(Debug)]
struct Subscriber {
  /// Its id.
  id: u64,
  /// The runs it carries.
  runs: BTreeSet<Key>,
  /// Its queue.
  queue: SyncSender<Message>,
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
}

/// The streams open now.
#[derive(Debug)]
pub(crate) struct Hub {
  /// The streams and the newest messages.
  inner: Mutex<Inner>,
  /// How many messages wait for one stream before it is dropped.
  queue: usize,
}

impl Hub {
  /// No stream yet; each will hold at most `queue` waiting messages.
  pub(crate) fn new(queue: usize) -> Self {
    Self {
      inner: Mutex::new(Inner::default()),
      queue,
    }
  }

  /// Opens a stream carrying `runs`; `None` once the server stops.
  pub(crate) fn subscribe(&self, runs: BTreeSet<Key>) -> Option<(u64, Receiver<Message>)> {
    let mut inner = crate::locked(&self.inner);

    if inner.closed {
      return None;
    }

    let (queue, receiver) = sync_channel(self.queue);
    let id = inner.next;
    inner.next += 1;
    inner.subscribers.push(Subscriber { id, runs, queue });

    Some((id, receiver))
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
  }

  /// Whether any stream is open.
  pub(crate) fn subscribed(&self) -> bool {
    !crate::locked(&self.inner).subscribers.is_empty()
  }

  /// The runs some stream carries.
  pub(crate) fn wanted(&self) -> BTreeSet<Key> {
    crate::locked(&self.inner)
      .subscribers
      .iter()
      .flat_map(|subscriber| subscriber.runs.iter().copied())
      .collect()
  }

  /// The newest `runs` and `now` messages, as whole lists.
  pub(crate) fn latest(&self) -> Vec<Message> {
    let inner = crate::locked(&self.inner);

    [
      inner.runs.clone().map(Message::Runs),
      inner.now.clone().map(Message::Now),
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

  /// Sends `message` to every stream that carries `run`, or to every stream when `run` is `None`; a stream whose
  /// queue is full is dropped.
  pub(crate) fn send(&self, run: Option<&Key>, message: &Message) {
    crate::locked(&self.inner).subscribers.retain(|subscriber| {
      if run.is_some_and(|run| !subscriber.runs.contains(run)) {
        return true;
      }

      match subscriber.queue.try_send(message.clone()) {
        Ok(()) => true,
        Err(TrySendError::Full(_)) => {
          tracing::info!(
            stream = subscriber.id,
            "a slow stream was dropped; its client reconnects"
          );
          false
        }
        Err(TrySendError::Disconnected(_)) => false,
      }
    });
  }
}
