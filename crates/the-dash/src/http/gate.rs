//! The head gate: each connection's I/O. It reads every request head, and its body, itself, under one deadline and
//! the server's limits, with the server's own parser; it writes that parser's refusals; and it hands hyper one whole
//! request at a time, the next only once the last is answered. An event stream is a request like any other: its
//! answer's body is streamed by the task that serves the connection, which holds the connection's count.
//!
//! The deadline of a connection's first head starts at accept; a later one starts once the previous answer is out.
//! An idle kept-alive connection that sends nothing by then is closed quietly, since a refusal there would read as
//! the answer to the browser's next request. A peer that closes its socket while an answer is in flight (a stream
//! whose page was closed) ends the connection at once.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll, ready};

use axum::extract::connect_info::Connected;
use axum::serve::IncomingStream;
use futures_util::task::AtomicWaker;
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt as _, ReadBuf};
use tokio::net::TcpStream;
use tokio::time::{Instant, Sleep};

use super::request::{BODY_LIMIT, ParseError, content_length, head_end, parse_head_within};
use super::response::Response;
use super::server::{Gates, REFUSE_WAIT};
use super::{Open, Shared};

/// The most bytes one read from the socket takes.
const READ_CHUNK: usize = 4 << 10;

/// What a connection and the answers to its requests share: how many answers are done.
#[derive(Clone, Debug, Default)]
pub(crate) struct Conn(Arc<Answers>);

/// The count of a connection's answers done, and the gate's waker.
#[derive(Debug, Default)]
struct Answers {
  /// Answers whose body hyper has let go of.
  done: AtomicU64,
  /// The gate's task, woken when an answer is done.
  waker: AtomicWaker,
}

impl Conn {
  /// Marks one answer in flight until the mark is dropped, with the answer's body.
  pub(crate) fn answering(&self) -> Answering {
    Answering(self.clone())
  }

  /// Answers done so far.
  fn done(&self) -> u64 {
    self.0.done.load(Ordering::SeqCst)
  }
}

impl Connected<IncomingStream<'_, Gates>> for Conn {
  fn connect_info(stream: IncomingStream<'_, Gates>) -> Self {
    stream.io().conn.clone()
  }
}

/// One answer in flight; dropped with the answer's body, once hyper holds all of it.
#[derive(Debug)]
pub(crate) struct Answering(Conn);

impl Drop for Answering {
  fn drop(&mut self) {
    self.0.0.done.fetch_add(1, Ordering::SeqCst);
    self.0.0.waker.wake();
  }
}

/// Where a connection's gate stands.
#[derive(Debug)]
enum Phase {
  /// Reading the next request under the deadline.
  Reading,
  /// Handing hyper one request's bytes, `at` of them given.
  Handing {
    /// The head and body.
    bytes: Vec<u8>,
    /// How many hyper has.
    at: usize,
  },
  /// The request handed on is being answered; nothing more is read, but the socket is watched for its end.
  Waiting,
  /// No request comes: hyper reads the end, and the refusal, if any, is written when it shuts the socket down.
  Ended {
    /// The refusal's bytes, `Connection: close` among its headers; empty for a quiet close.
    refusal: Vec<u8>,
    /// How many are written.
    at: usize,
  },
}

/// One connection's I/O: the socket, what the gate holds of it, and the count that keeps it open.
pub(crate) struct Gate {
  /// The socket; taken by a refusal finished after hyper let go.
  stream: Option<TcpStream>,
  /// What every connection shares.
  shared: Arc<Shared>,
  /// The answers' count, shared with the handler.
  conn: Conn,
  /// The connection's place in the server's count, held as long as hyper holds the connection, an event stream's
  /// body included.
  open: Option<Open>,
  /// Bytes read and not yet handed on: at most a head and a body.
  buffer: Vec<u8>,
  /// How far into `buffer` the end of the head was looked for, so each read looks only at what it added.
  searched: usize,
  /// Where the gate stands.
  phase: Phase,
  /// When the head being read must be whole, or a refusal written.
  deadline: Pin<Box<Sleep>>,
  /// Whether the head being read is the connection's first.
  first: bool,
  /// Requests handed to hyper.
  handed: u64,
  /// Whether hyper flushed after the last answer was done: the answer is out, and hyper reads a head next.
  flushed: bool,
}

impl std::fmt::Debug for Gate {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Gate")
      .field("phase", &self.phase)
      .field("first", &self.first)
      .field("handed", &self.handed)
      .finish_non_exhaustive()
  }
}

/// What the bytes read so far make.
enum Examined {
  /// Not a whole request yet.
  More,
  /// A whole request for hyper: its head and body.
  Hand(Vec<u8>),
  /// A refusal.
  Refuse(Response),
}

impl Gate {
  /// The gate of a socket just accepted; the first head's deadline starts now.
  pub(super) fn new(stream: TcpStream, shared: Arc<Shared>, open: Open) -> Self {
    let deadline = Box::pin(tokio::time::sleep(shared.limits.read_timeout));

    Self {
      stream: Some(stream),
      shared,
      conn: Conn::default(),
      open: Some(open),
      buffer: Vec::new(),
      searched: 0,
      phase: Phase::Reading,
      deadline,
      first: true,
      handed: 0,
      flushed: false,
    }
  }

  /// The socket.
  #[cfg(test)]
  pub(super) fn socket(&self) -> Option<&TcpStream> {
    self.stream.as_ref()
  }

  /// The most bytes a request read here may take: a head and a body.
  fn limit(&self) -> usize {
    self.shared.limits.header_bytes + BODY_LIMIT
  }

  /// What the bytes read so far make, under today's parser and limits.
  fn examine(&mut self) -> Examined {
    let header_bytes = self.shared.limits.header_bytes;
    let window = self.buffer.len().min(header_bytes);

    // The blank line may straddle what was looked at and what was added: three bytes back.
    let from = self.searched.saturating_sub(3).min(window);
    let found = head_end(&self.buffer[from..window]).map(|end| from + end);

    // A head found while its body is still coming is found again next time.
    self.searched = found.map_or(window, |end| end - 4);

    let Some(end) = found else {
      return if self.buffer.len() >= header_bytes {
        refusal(&ParseError::TooLarge)
      } else {
        Examined::More
      };
    };

    let request = match parse_head_within(&self.buffer[..end], header_bytes) {
      Ok(request) => request,
      Err(error) => return refusal(&error),
    };
    let length = match content_length(&request) {
      Ok(length) => length,
      Err(error) => return refusal(&error),
    };

    if self.buffer.len() - end < length {
      return Examined::More;
    }

    // What follows the body is the next request's, kept for its round.
    let bytes: Vec<u8> = self.buffer.drain(..end + length).collect();
    self.searched = 0;

    Examined::Hand(bytes)
  }

  /// Reads until a request is whole, refused, or the deadline passes; `Pending` while the socket has nothing.
  fn poll_reading(&mut self, cx: &mut Context<'_>) -> Poll<()> {
    loop {
      match self.examine() {
        Examined::More => {}
        Examined::Hand(bytes) => {
          self.phase = Phase::Handing { bytes, at: 0 };
          return Poll::Ready(());
        }
        Examined::Refuse(response) => {
          self.end(Some(&response));
          return Poll::Ready(());
        }
      }

      // Never past a head and a body: a request that would need more was refused above.
      let room = self.limit().saturating_sub(self.buffer.len()).clamp(1, READ_CHUNK);
      let mut chunk = [0_u8; READ_CHUNK];
      let mut read = ReadBuf::new(&mut chunk[..room]);

      let Some(stream) = self.stream.as_mut() else {
        self.end(None);
        return Poll::Ready(());
      };
      let polled = Pin::new(stream).poll_read(cx, &mut read);

      match polled {
        Poll::Ready(Ok(())) if read.filled().is_empty() => {
          self.cut_short();
          return Poll::Ready(());
        }
        Poll::Ready(Ok(())) => self.buffer.extend_from_slice(read.filled()),
        Poll::Ready(Err(_)) => {
          self.cut_short();
          return Poll::Ready(());
        }
        Poll::Pending => {
          ready!(self.deadline.as_mut().poll(cx));
          self.cut_short();

          return Poll::Ready(());
        }
      }
    }
  }

  /// The end of a head that did not come whole: quiet on an idle kept-alive connection, else today's 400.
  fn cut_short(&mut self) {
    if self.buffer.is_empty() && !self.first {
      self.end(None);
    } else {
      self.end(Some(&Response::error(400, &ParseError::Incomplete.to_string())));
    }
  }

  /// Ends the connection: no request comes, and `refusal` is written once hyper lets go.
  fn end(&mut self, refusal: Option<&Response>) {
    let mut bytes = Vec::new();

    if let Some(refusal) = refusal {
      let _ = refusal.write_to(&mut bytes, true);
    }

    self.buffer = Vec::new();
    self.searched = 0;
    self.phase = Phase::Ended { refusal: bytes, at: 0 };
    self.deadline.as_mut().reset(Instant::now() + REFUSE_WAIT);
  }

  /// Whether the request handed on is answered and its answer is out.
  fn answered(&self) -> bool {
    self.flushed && self.conn.done() >= self.handed
  }

  /// Starts reading the next head; its deadline starts now.
  fn read_next(&mut self) {
    self.first = false;
    self.phase = Phase::Reading;

    let timeout = self.shared.limits.read_timeout;
    self.deadline.as_mut().reset(Instant::now() + timeout);
  }

  /// Whether the peer closed the socket while an answer is in flight: a look at the socket that takes nothing from
  /// it. Bytes waiting there (a request sent ahead) are left for their round; with nothing there, `cx` is woken when
  /// something comes, the end included.
  fn peer_left(&self, cx: &mut Context<'_>) -> bool {
    let Some(stream) = self.stream.as_ref() else {
      return false;
    };
    let mut byte = [0_u8; 1];
    let mut peeked = ReadBuf::new(&mut byte);

    matches!(stream.poll_peek(cx, &mut peeked), Poll::Ready(Ok(0) | Err(_)))
  }

  /// Writes what is left of the refusal, within [`REFUSE_WAIT`]; a socket that takes no more gives up.
  fn poll_refusal(&mut self, cx: &mut Context<'_>) -> Poll<()> {
    let Phase::Ended { refusal, at } = &mut self.phase else {
      return Poll::Ready(());
    };
    let Some(stream) = self.stream.as_mut() else {
      return Poll::Ready(());
    };

    while *at < refusal.len() {
      match Pin::new(&mut *stream).poll_write(cx, &refusal[*at..]) {
        Poll::Ready(Ok(written)) if written > 0 => *at += written,
        Poll::Ready(_) => *at = refusal.len(),
        Poll::Pending => {
          if self.deadline.as_mut().poll(cx).is_ready() {
            *at = refusal.len();
          } else {
            return Poll::Pending;
          }
        }
      }
    }

    Poll::Ready(())
  }

  /// Writes the rest of a refusal hyper let go of before it was written, on a task of its own.
  fn finish_refusal(&mut self, refusal: Vec<u8>, at: usize) {
    let (Some(mut stream), Some(open)) = (self.stream.take(), self.open.take()) else {
      return;
    };
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
      return;
    };

    runtime.spawn(async move {
      let _ = tokio::time::timeout(REFUSE_WAIT, async {
        stream.write_all(&refusal[at..]).await?;
        stream.shutdown().await
      })
      .await;
      drop(open);
    });
  }
}

impl AsyncRead for Gate {
  fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
    let gate = &mut *self;

    loop {
      match &mut gate.phase {
        Phase::Reading => ready!(gate.poll_reading(cx)),
        Phase::Handing { bytes, at } => {
          let given = buf.remaining().min(bytes.len() - *at);
          buf.put_slice(&bytes[*at..*at + given]);
          *at += given;

          if *at == bytes.len() {
            gate.phase = Phase::Waiting;
            gate.handed += 1;
            gate.flushed = false;
          }

          return Poll::Ready(Ok(()));
        }
        Phase::Waiting => {
          if gate.answered() {
            gate.read_next();
            continue;
          }

          gate.conn.0.waker.register(cx.waker());

          if gate.answered() {
            continue;
          }

          // A client that left while its answer streams: hyper sees the end, ends the connection and drops the
          // body, so the connection's count is freed now and not at the body's next write.
          if gate.peer_left(cx) {
            gate.end(None);
            continue;
          }

          return Poll::Pending;
        }
        // The end of input: hyper closes the connection, quietly when no request is in flight.
        Phase::Ended { .. } => return Poll::Ready(Ok(())),
      }
    }
  }
}

impl AsyncWrite for Gate {
  fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, data: &[u8]) -> Poll<io::Result<usize>> {
    match self.stream.as_mut() {
      Some(stream) => Pin::new(stream).poll_write(cx, data),
      None => Poll::Ready(Err(io::ErrorKind::NotConnected.into())),
    }
  }

  fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
    let gate = &mut *self;
    let Some(stream) = gate.stream.as_mut() else {
      return Poll::Ready(Ok(()));
    };

    ready!(Pin::new(stream).poll_flush(cx))?;

    // hyper flushes once everything it buffered is written: past the answer's end, the answer is out.
    if matches!(gate.phase, Phase::Waiting) && !gate.flushed && gate.conn.done() >= gate.handed {
      gate.flushed = true;
      cx.waker().wake_by_ref();
    }

    Poll::Ready(Ok(()))
  }

  fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
    let gate = &mut *self;

    // hyper is done: a refusal written now follows its last answer whole.
    ready!(gate.poll_refusal(cx));

    match gate.stream.as_mut() {
      Some(stream) => Pin::new(stream).poll_shutdown(cx),
      None => Poll::Ready(Ok(())),
    }
  }
}

impl Drop for Gate {
  fn drop(&mut self) {
    if let Phase::Ended { refusal, at } = std::mem::replace(&mut self.phase, Phase::Waiting)
      && at < refusal.len()
    {
      self.finish_refusal(refusal, at);
    }
  }
}

/// The refusal of a head the parser refused.
fn refusal(error: &ParseError) -> Examined {
  Examined::Refuse(Response::error(error.status(), &error.to_string()))
}
