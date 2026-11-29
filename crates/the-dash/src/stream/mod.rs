//! The event stream: one per browser tab, carrying every run the tab shows. The scan thread polls a follower of each
//! open journal four times a second and fans whole new lines out to the streams that carry their run, each through a
//! bounded queue (a slow stream is dropped and reconnects); once a second it scans the run list where it changed and
//! sends what changed as `runs` and `now` messages, so the page never polls. Each stream is one task: a body streamed
//! by hyper, one frame per batch of queued messages. Each line's message id names the newest line sent of every run,
//! `run:seq`, so a reconnect resumes exactly from `Last-Event-ID`.

mod claims;
#[cfg(test)]
mod counts;
mod hub;
mod listing;
mod render;
mod scan;
mod tail;
#[cfg(test)]
mod tests;

pub(crate) use claims::ClaimsCache;
pub(crate) use hub::{Hub, Message, Scanned};
pub(crate) use tail::Tailer;

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use futures_util::StreamExt as _;
use futures_util::stream::BoxStream;
use the_runs::event::Line;
use the_store::Key;
use the_store::io::Lane;
use tokio::sync::mpsc::Receiver;

use crate::api::{Sent, Source};
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;
use render::{Batch, write_line, write_message};

/// The errors of the `stream` module.
///
/// # Examples
///
/// ```
/// use the_dash::stream::StreamError;
///
/// let error = StreamError::Tailer("it could not start".to_owned());
///
/// assert_eq!(error.to_string(), "the thread that scans the runs failed: it could not start");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
  /// The scan thread could not start or did not end cleanly.
  #[error("the thread that scans the runs failed: {0}")]
  Tailer(String),
}

/// How long a quiet stream waits before it sends a keep-alive comment.
const KEEP_ALIVE: Duration = Duration::from_secs(15);

/// How long a browser waits before it reconnects a dropped stream, in milliseconds.
const RETRY_MS: u64 = 2000;

// Large enough that a backfill of thousands of lines is a frame or two, small enough that one frame never holds much
// of a long run's history at once.
/// The most bytes of messages one frame of a stream's body holds; a frame is cut only between messages, so one
/// message larger than this is a frame of its own.
pub(crate) const BATCH_BYTES: usize = 1 << 20;

/// The keep-alive comment, a frame of its own.
const KEEP_ALIVE_FRAME: &[u8] = b": keep-alive\n\n";

/// Where each run of a stream stands: the newest `seq` sent, by run.
type Positions = BTreeMap<Key, Option<u64>>;

/// A stream's body: its frames, in order.
type Frames = BoxStream<'static, Result<Bytes, Infallible>>;

/// An event stream's body, for hyper to send: frames of whole messages until the client leaves, the stream is
/// dropped as slow, or the server stops.
pub(crate) struct Streamed(Frames);

impl std::fmt::Debug for Streamed {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Streamed").finish_non_exhaustive()
  }
}

impl Streamed {
  /// The body, holding `keep` for as long as hyper holds the body.
  pub(crate) fn into_body(self, keep: impl Send + 'static) -> axum::body::Body {
    let held = futures_util::stream::unfold((self.0, keep), |(mut frames, keep)| async move {
      let frame = frames.next().await?;

      Some((frame, (frames, keep)))
    });

    axum::body::Body::from_stream(held)
  }
}

/// `GET /api/stream?runs=a,b`: the answer's head, and the body that holds the stream until the client leaves or the
/// server stops; a refusal (400, 404, 503) is a whole answer, with no body to stream.
///
/// The opening resolves the runs on the call lane, subscribes, and takes every line a resuming client missed from the
/// runs' views; a stream that names no run opens in memory.
pub(crate) async fn serve_stream(shared: &Arc<Shared>, request: Request) -> (Response, Option<Streamed>) {
  match open(shared, request).await {
    Ok(opening) => (
      Response::new(200, "text/event-stream", Vec::new()),
      Some(Streamed(pump(Arc::clone(shared), opening))),
    ),
    Err(refusal) => (refusal, None),
  }
}

/// A stream subscribed and its opening rendered.
struct Opening {
  /// Where each run stands after the opening.
  positions: Positions,
  /// The stream's queue.
  receiver: Receiver<Message>,
  /// The opening's frames: `retry:`, the newest `runs` and `now`, and every line the client missed.
  frames: Vec<Bytes>,
  /// Lets the stream go from the hub when the body goes.
  subscribed: Subscribed,
}

/// One stream in the hub, let go when this is dropped: with the body, however it ends.
struct Subscribed {
  /// The server.
  shared: Arc<Shared>,
  /// The stream's id in the hub.
  id: u64,
  /// The stream's id in the tests' counts.
  #[cfg(test)]
  counted: usize,
}

impl Drop for Subscribed {
  fn drop(&mut self) {
    self.shared.hub.unsubscribe(self.id);
  }
}

/// Resolves the stream's runs and positions, subscribes it, and renders its opening.
///
/// # Errors
///
/// The refusal: 400 past the server's bound, 404 for a run nobody knows, 503 once the server stops.
async fn open(shared: &Arc<Shared>, request: Request) -> Result<Opening, Response> {
  let mut positions = if crate::api::list_runs_param(&request).is_empty() {
    positions(shared, &request)?
  } else {
    let resolving = Arc::clone(shared);

    the_io::blocking(Lane::Call, &shared.cancel, move |_| positions(&resolving, &request))
      .await
      .map_err(|error| crate::http::failed(&error))??
  };

  let Some((id, receiver)) = shared.hub.subscribe(positions.keys().copied().collect()) else {
    return Err(Response::error(503, "the server is stopping"));
  };
  let subscribed = Subscribed {
    shared: Arc::clone(shared),
    id,
    #[cfg(test)]
    counted: counts::subscriber(&positions.keys().copied().collect()),
  };

  let mut batch = Batch::default();
  batch.push(|buffer| buffer.extend_from_slice(format!("retry: {RETRY_MS}\n\n").as_bytes()));

  for message in shared.hub.latest() {
    batch.push(|buffer| write_message(buffer, &message));
  }

  // Subscribed first, read second: a line written in between comes twice, and the stream drops it by `seq`.
  let resumed: Vec<(Key, u64)> = positions
    .iter()
    .filter_map(|(run, at)| at.map(|at| (*run, at)))
    .collect();

  // One run after another: a stream carries a handful, and each held view answers from memory.
  for (run, after) in resumed {
    for (seq, source, text) in missed(shared, run, after, u64::MAX).await? {
      positions.insert(run, Some(seq));
      batch.push(|buffer| write_line(buffer, &positions, run, seq, &source, text.get()));
    }
  }

  Ok(Opening {
    positions,
    receiver,
    frames: batch.finish(),
    subscribed,
  })
}

/// `run`'s lines with `seq` in `(after, before)` from its view: the stream's opening read and its gap fills. A run
/// whose view does not build is logged and gives none.
///
/// # Errors
///
/// The 503 refusal once the server stops.
async fn missed(shared: &Arc<Shared>, run: Key, after: u64, before: u64) -> Result<Vec<Sent>, Response> {
  match crate::api::lines_after(shared, run, after, before, &shared.cancel).await {
    Ok(lines) => Ok(lines),
    Err(error) if error.is_cancelled() => Err(Response::error(503, "the server is stopping")),
    Err(error) => {
      tracing::warn!(%run, %error, "a stream could not read the lines it missed");
      Ok(Vec::new())
    }
  }
}

/// The runs a stream carries and where each resumes: `runs` resolved, at most the server's bound, and positions from
/// `Last-Event-ID` or the `after` parameter.
fn positions(shared: &Shared, request: &Request) -> Result<Positions, Response> {
  let ids = crate::api::list_runs_param(request);

  if ids.len() > shared.limits.stream_runs {
    return Err(Response::error(
      400,
      &format!("one stream carries at most {} runs", shared.limits.stream_runs),
    ));
  }

  let mut positions = Positions::new();

  for id in ids {
    let run = the_runs::list::resolve(&shared.store, id).map_err(|error| crate::api::refusal(&error.into()))?;
    positions.insert(run, None);
  }

  let resume = request
    .header("last-event-id")
    .or_else(|| request.param("after"))
    .unwrap_or_default();

  for pair in resume.split(',') {
    let Some((short, seq)) = pair.split_once(':') else {
      continue;
    };
    let Ok(seq) = seq.parse::<u64>() else { continue };

    for (run, at) in &mut positions {
      if !short.is_empty() && run.to_hex().starts_with(short) {
        *at = Some(seq);
      }
    }
  }

  Ok(positions)
}

/// The body of a stream: what its opening rendered, then a frame per batch of queued messages.
struct Pump {
  /// The server.
  shared: Arc<Shared>,
  /// Where each run stands.
  positions: Positions,
  /// The stream's queue.
  receiver: Receiver<Message>,
  /// Frames rendered and not yet given to hyper.
  ready: VecDeque<Bytes>,
  /// The stream in the hub, let go with the body.
  #[cfg_attr(
    not(test),
    expect(dead_code, reason = "held for its drop, which lets the stream go from the hub")
  )]
  subscribed: Subscribed,
  /// Whether the opening's frames are still going out, for the tests' counts.
  #[cfg(test)]
  opening: bool,
}

/// The frames of the stream `opening` began.
fn pump(shared: Arc<Shared>, opening: Opening) -> Frames {
  let Opening {
    positions,
    receiver,
    frames,
    subscribed,
  } = opening;
  let pump = Pump {
    shared,
    positions,
    receiver,
    ready: frames.into(),
    subscribed,
    #[cfg(test)]
    opening: true,
  };

  futures_util::stream::unfold(pump, Pump::next).boxed()
}

impl Pump {
  /// The next frame: one the opening or the last batch left, else, once a message comes, every message queued then,
  /// else a keep-alive after [`KEEP_ALIVE`] of silence. `None` once the queue is closed (the stream was dropped as
  /// slow, or the server stops) or the server stops during a gap's read.
  async fn next(mut self) -> Option<(Result<Bytes, Infallible>, Self)> {
    loop {
      if let Some(frame) = self.ready.pop_front() {
        #[cfg(test)]
        self.count(&frame);

        return Some((Ok(frame), self));
      }

      let first = match tokio::time::timeout(KEEP_ALIVE, self.receiver.recv()).await {
        Err(_) => {
          self.ready.push_back(Bytes::from_static(KEEP_ALIVE_FRAME));
          continue;
        }
        Ok(None) => return None,
        Ok(Some(message)) => message,
      };

      let mut batch = Batch::default();

      if !self.render(first, &mut batch).await {
        return None;
      }

      while let Ok(message) = self.receiver.try_recv() {
        if !self.render(message, &mut batch).await {
          return None;
        }
      }

      self.ready = batch.finish().into();
    }
  }

  /// Counts `frame` as one write of this stream, of its opening while the opening's frames go out.
  #[cfg(test)]
  fn count(&mut self, frame: &Bytes) {
    counts::wrote(self.subscribed.counted, frame.len());

    if self.opening && self.ready.is_empty() {
      self.opening = false;
      counts::opened(self.subscribed.counted);
    }
  }

  /// Renders `message` into `batch`: a line sent already is dropped, and past a gap the missed lines come first, read
  /// off the runtime from where they are now (a segment, after a seal removed the stretch they were in). `false` when
  /// the server stopped during that read.
  async fn render(&mut self, message: Message, batch: &mut Batch) -> bool {
    let (run, seq, text, source) = match message {
      Message::Line { run, seq, text, source } => (run, seq, text, source),
      other => {
        batch.push(|buffer| write_message(buffer, &other));
        return true;
      }
    };

    let last = self.positions.get(&run).copied().flatten();

    if last.is_some_and(|last| seq <= last) {
      return true;
    }

    if let Some(last) = last
      && seq > last + 1
    {
      let Ok(missed) = missed(&self.shared, run, last, seq).await else {
        return false;
      };

      for (missed, source, text) in missed {
        self.positions.insert(run, Some(missed));
        batch.push(|buffer| write_line(buffer, &self.positions, run, missed, &source, text.get()));
      }
    }

    self.positions.insert(run, Some(seq));

    let source = Source::of_line(&run, source, seq);
    batch.push(|buffer| write_line(buffer, &self.positions, run, seq, &source, &text));

    true
  }
}

/// What the scan saw once it caught up with the store: a stat of each live folder and pin, a summary read again
/// where one changed, and the tails polled, so the answer is no older than the request. `None` where no scan thread
/// runs, once the server stops, or when the pass failed: the caller then reads the store itself.
///
/// Awaited on the runtime only: a call-lane job that waited for it would hold a thread of that lane for a whole pass.
pub(crate) async fn caught_up(shared: &Shared) -> Option<Arc<Scanned>> {
  let answer = shared.hub.ask()?;

  tokio::select! {
    scanned = answer => scanned.ok(),
    () = shared.cancel.cancelled() => None,
  }
}

/// A journal line read as an event; `None` for a line that is not one, or of a kind this version does not know.
#[cfg_attr(
  not(test),
  expect(
    dead_code,
    reason = "the tail reads parsed lines now; the tests read raw journal bytes through it"
  )
)]
pub(crate) fn line_of(text: &str) -> Option<Line> {
  Line::parse(text).ok().flatten()
}
