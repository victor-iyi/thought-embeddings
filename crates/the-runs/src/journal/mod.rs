//! The journal: the events since the last segment, appended one whole line at a time to the live folder's open
//! stretch, and sealed into a segment at each state.
//!
//! Events reach one writer thread through a bounded channel of [`QUEUE_LINES`] lines. A full channel blocks the
//! emitter and never drops an event; system samples are dropped and counted instead. The writer takes every line
//! queued at once and writes them with one call per batch of whole lines to an unbuffered file, so a line is on disk
//! as soon as the writer takes it, and always before a seal.

mod stretch;
mod writer;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde::Deserialize;
use serde_json::value::RawValue;
use the_store::Key;

pub use stretch::Stretch;
pub(crate) use stretch::{
  events_name, list, ordinal_of, parse_line, parse_lines_skipping, read_or_empty, system_name, whole_lines,
};

use crate::error::RunsError;
use crate::event::{Event, Line, Purpose, ScoreRole, Why};
use crate::live::{Live, now_unix_s};
use crate::probe::SystemSample;
use crate::segment::Joined;
use writer::{Failure, Message, Writer};

// Bounded so a burst cannot grow the queue without limit: a full queue blocks the emitter until the writer catches
// up, and never drops a line.
/// The most lines that wait for the writer thread at once.
pub const QUEUE_LINES: usize = 1 << 10;

/// The writer side of the journal: numbers each event, checks it, and queues it for the writer thread.
#[derive(Debug)]
pub struct EventSink {
  /// The writer's queue.
  queue: SyncSender<Message>,
  /// The writer thread, joined on close.
  thread: Option<JoinHandle<()>>,
  /// The writer's first failure.
  failure: Failure,
  /// System samples dropped because the queue was full.
  dropped: Arc<AtomicU64>,
  /// The live folder.
  dir: PathBuf,
  /// The next sequence number.
  next_seq: u64,
  /// The ordinal of the segment that will close the open stretch.
  ordinal: u64,
  /// The first and last `seq` of the open stretch.
  seq: Option<(u64, u64)>,
  /// The fewest and most units of the open stretch.
  units: Option<(u64, u64)>,
  /// Tails of earlier attempts the next seal keeps as lost work.
  lost: Vec<(u32, PathBuf)>,
}

/// The fields of a scorecard every metric must carry.
#[derive(Deserialize)]
struct CardShape<'a> {
  /// The metrics, each field kept unparsed.
  #[serde(borrow)]
  metrics: Vec<std::collections::BTreeMap<String, &'a RawValue>>,
}

impl EventSink {
  /// Starts the journal of the attempt `joined` describes in `live`'s folder.
  ///
  /// What earlier attempts left there is moved out of the way first: events past the chain's head are kept as the
  /// lost tail of the attempt before (the next seal puts it under `lost/`), and their stretch files are removed.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] if a file cannot be read, written or made, or the writer thread cannot start.
  pub fn start(live: &Live, joined: &Joined) -> Result<Self, RunsError> {
    let dir = live.dir().to_path_buf();
    let lost = stretch::keep_tail(&dir, joined.head_seq, joined.tail_attempt)?;

    let events_path = dir.join(events_name(joined.ordinal));
    let system_path = dir.join(system_name(joined.ordinal));
    let events = stretch::create_stretch(&events_path).map_err(crate::error::io(&events_path))?;
    let system = stretch::create_stretch(&system_path).map_err(crate::error::io(&system_path))?;

    let failure: Failure = Arc::new(Mutex::new(None));
    let (queue, receiver) = sync_channel(QUEUE_LINES);

    let writer = Writer {
      run: *live.run(),
      dir: dir.clone(),
      events,
      system,
      failure: Arc::clone(&failure),
      #[cfg(test)]
      writes: Arc::default(),
    };
    let thread = std::thread::Builder::new()
      .name("the-journal".to_owned())
      .spawn(move || writer.drain(&receiver))
      .map_err(crate::error::io(&dir))?;

    Ok(Self {
      queue,
      thread: Some(thread),
      failure,
      dropped: Arc::new(AtomicU64::new(0)),
      dir,
      next_seq: joined.next_seq,
      ordinal: joined.ordinal,
      seq: None,
      units: None,
      lost,
    })
  }

  /// Writes `event` at `units` units done and returns its `seq`. Blocks while the queue is full.
  ///
  /// # Errors
  ///
  /// [`RunsError::ScoreThroughEmit`] for a score (only [`EventSink::score`] writes one), the errors of
  /// [`Line::encode`], and [`RunsError::Writer`] once the writer has failed.
  pub fn emit(&mut self, units: u64, event: Event) -> Result<u64, RunsError> {
    if matches!(event, Event::Score { .. }) {
      return Err(RunsError::ScoreThroughEmit);
    }

    self.write(units, event)
  }

  /// The only way to write a score: Verdict's JSON bytes and the scorecard artifact's key. The card is written as
  /// it is, byte for byte; it is checked only for what every metric must carry (`basis`, `chance`, `floors`).
  ///
  /// # Errors
  ///
  /// [`RunsError::Card`] for a card on several lines, without metrics, or with a metric that lacks one of those, and
  /// the errors of [`EventSink::emit`].
  pub fn score(
    &mut self,
    units: u64,
    purpose: Purpose,
    label: &str,
    scorecard: Key,
    card: Box<RawValue>,
  ) -> Result<u64, RunsError> {
    // A line holds one event: a card written over several lines would split it.
    if card.get().contains('\n') {
      return Err(RunsError::Card("it spans several lines".to_owned()));
    }

    let shape: CardShape<'_> =
      serde_json::from_str(card.get()).map_err(|error| RunsError::Card(format!("it does not read: {error}")))?;

    if shape.metrics.is_empty() {
      return Err(RunsError::Card("it has no metric".to_owned()));
    }

    for (index, metric) in shape.metrics.iter().enumerate() {
      for field in ["basis", "chance", "floors"] {
        if !metric.contains_key(field) {
          return Err(RunsError::Card(format!("metric {index} has no `{field}`")));
        }
      }
    }

    self.write(
      units,
      Event::Score {
        role: ScoreRole::Validation,
        purpose,
        label: label.to_owned(),
        scorecard,
        card,
      },
    )
  }

  /// Queues a system sample; `false` when the queue was full and the sample was dropped (and counted).
  ///
  /// # Errors
  ///
  /// [`RunsError::Encode`] if the sample does not serialise.
  pub fn system(&self, sample: &SystemSample) -> Result<bool, RunsError> {
    let mut line = serde_json::to_vec(sample).map_err(RunsError::Encode)?;
    line.push(b'\n');

    match self.queue.try_send(Message::System(line)) {
      Ok(()) => Ok(true),
      Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
        self.dropped.fetch_add(1, Ordering::Relaxed);
        Ok(false)
      }
    }
  }

  /// System samples dropped so far.
  #[must_use]
  pub fn dropped(&self) -> u64 {
    self.dropped.load(Ordering::Relaxed)
  }

  /// The `seq` the next event takes.
  #[must_use]
  pub fn next_seq(&self) -> u64 {
    self.next_seq
  }

  /// The ordinal of the segment that will close the open stretch.
  #[must_use]
  pub fn ordinal(&self) -> u64 {
    self.ordinal
  }

  /// Waits until every event queued so far is written.
  ///
  /// # Errors
  ///
  /// [`RunsError::Writer`] if the writer failed or stopped.
  pub fn flush(&self) -> Result<(), RunsError> {
    let (done, answer) = sync_channel(1);

    self.queue.send(Message::Barrier(done)).map_err(|_| gone())?;
    answer.recv().map_err(|_| gone())?.map_err(RunsError::Writer)
  }

  /// Closes the open stretch, behind every event queued before, and opens the next: the stretch is handed over to
  /// be sealed by [`publish_segment`](crate::segment::publish_segment).
  ///
  /// # Errors
  ///
  /// [`RunsError::EmptyStretch`] when the stretch holds no event, and [`RunsError::Writer`] if the writer failed.
  pub fn seal(&mut self, why: Why) -> Result<Stretch, RunsError> {
    let (Some(seq), Some(units)) = (self.seq, self.units) else {
      return Err(RunsError::EmptyStretch { ordinal: self.ordinal });
    };

    let (done, answer) = sync_channel(1);
    let message = Message::Rotate {
      ordinal: self.ordinal + 1,
      done,
    };

    self.queue.send(message).map_err(|_| gone())?;
    answer.recv().map_err(|_| gone())?.map_err(RunsError::Writer)?;

    let stretch = Stretch {
      ordinal: self.ordinal,
      events: self.dir.join(events_name(self.ordinal)),
      system: self.dir.join(system_name(self.ordinal)),
      lost: std::mem::take(&mut self.lost),
      seq,
      units,
      why,
    };

    self.ordinal += 1;
    self.seq = None;
    self.units = None;

    Ok(stretch)
  }

  /// Writes what is queued and stops the writer thread.
  ///
  /// # Errors
  ///
  /// [`RunsError::Writer`] if the writer failed.
  pub fn close(mut self) -> Result<(), RunsError> {
    self.stop();

    match self.failure.lock() {
      Ok(failure) => failure.clone().map_or(Ok(()), |error| Err(RunsError::Writer(error))),
      Err(_) => Err(gone()),
    }
  }

  /// Numbers, encodes and queues one event.
  ///
  /// # Errors
  ///
  /// As [`EventSink::emit`].
  fn write(&mut self, units: u64, event: Event) -> Result<u64, RunsError> {
    if let Ok(failure) = self.failure.lock()
      && let Some(error) = failure.as_ref()
    {
      return Err(RunsError::Writer(error.clone()));
    }

    let seq = self.next_seq;
    let line = Line {
      seq,
      t: now_unix_s(),
      u: units,
      event,
    };
    let bytes = line.encode()?;

    self.queue.send(Message::Event(bytes)).map_err(|_| gone())?;

    self.next_seq += 1;
    self.seq = Some(self.seq.map_or((seq, seq), |(first, _)| (first, seq)));
    self.units = Some(
      self
        .units
        .map_or((units, units), |(low, high)| (low.min(units), high.max(units))),
    );

    Ok(seq)
  }

  /// Sends the stop and joins the thread, once.
  fn stop(&mut self) {
    if let Some(thread) = self.thread.take() {
      let _gone = self.queue.send(Message::Stop);
      let _panicked = thread.join();
    }
  }
}

impl Drop for EventSink {
  fn drop(&mut self) {
    self.stop();
  }
}

/// The error of a writer thread that is no longer there.
fn gone() -> RunsError {
  RunsError::Writer("the writer thread stopped".to_owned())
}
