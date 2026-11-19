//! The dashboard's event stream: one line written to a live run, and how long every subscribed stream takes to be
//! sent it.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use the::dash::http::{DashOptions, HostInfo, Limits, serve};
use the::runs::testing::{Attempt, Synthetic};

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Subscribers, each its own connection, at full size.
const SUBSCRIBERS: usize = 16;

/// The same in a quick run.
const QUICK_SUBSCRIBERS: usize = 2;

/// How long one iteration waits for every stream before it fails: far past the tailer's quarter of a second.
const PATIENCE: Duration = Duration::from_secs(15);

/// How long one read of a stream waits before the next stream is looked at.
const LOOK: Duration = Duration::from_millis(1);

/// One open event stream, read for the newest line it names.
struct Subscriber {
  /// The connection.
  reader: BufReader<TcpStream>,
  /// A line read in part.
  partial: Vec<u8>,
  /// The newest `seq` an `id:` line of the stream has named.
  latest: u64,
}

impl Subscriber {
  /// Opens `GET /api/stream` for `run` (its first 16 hex digits) from after `seq`, and reads past the head.
  ///
  /// # Errors
  ///
  /// [`BenchError::Io`] if the connection fails, and [`BenchError::Check`] if the server refuses the stream.
  fn open(address: &str, run: &str, seq: u64) -> Result<Self, BenchError> {
    let io = |source| BenchError::Io {
      path: address.into(),
      source,
    };

    let mut stream = TcpStream::connect(address).map_err(io)?;
    stream.set_read_timeout(Some(PATIENCE)).map_err(io)?;

    let request = format!("GET /api/stream?runs={run}&after={run}:{seq} HTTP/1.1\r\nHost: {address}\r\n\r\n");
    stream.write_all(request.as_bytes()).map_err(io)?;

    let mut reader = BufReader::new(stream);
    let mut status = String::new();

    reader.read_line(&mut status).map_err(io)?;
    check(status.contains(" 200 "), "the server accepts the stream")?;

    // The rest of the head, up to its blank line.
    loop {
      let mut line = String::new();

      reader.read_line(&mut line).map_err(io)?;

      if line == "\r\n" || line.is_empty() {
        break;
      }
    }

    reader.get_ref().set_read_timeout(Some(LOOK)).map_err(io)?;

    Ok(Self {
      reader,
      partial: Vec::new(),
      latest: seq,
    })
  }

  /// Reads what the stream has sent, for at most one [`LOOK`], and keeps the newest `seq` its `id:` lines name.
  fn look(&mut self) {
    loop {
      match self.reader.read_until(b'\n', &mut self.partial) {
        // A read timeout, like any other read error, ends the look.
        Ok(0) | Err(_) => return,
        Ok(_) if self.partial.ends_with(b"\n") => {}
        Ok(_) => continue,
      }

      let bytes = std::mem::take(&mut self.partial);

      if let Some(seq) = seq_of(&String::from_utf8_lossy(&bytes)) {
        self.latest = self.latest.max(seq);
      }
    }
  }
}

/// The `seq` an `id: <run>:<seq>` line names, if `line` is one.
fn seq_of(line: &str) -> Option<u64> {
  line
    .trim_end_matches(['\r', '\n'])
    .strip_prefix("id: ")?
    .rsplit(':')
    .next()?
    .parse()
    .ok()
}

/// The benchmark `stream/fan-out`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the server does not start, a stream is refused, or a stream does not name the newest
/// line within [`PATIENCE`].
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let count = suite.sized(SUBSCRIBERS, QUICK_SUBSCRIBERS);

  suite.bench("stream/fan-out", |b| {
    let store = b.scratch_store()?;
    let spec = Synthetic {
      seed: 4,
      ..Synthetic::default()
    };

    let mut attempt = Attempt::start(&store, &spec).map_err(BenchError::other)?;
    let start = attempt.last_seq();
    let run = attempt.run().to_hex()[..16].to_owned();

    let defaults = DashOptions::default();
    let options = DashOptions {
      port: 0,
      control: false,
      limits: Limits {
        disk_every: None,
        ..defaults.limits
      },
      ..defaults
    };

    let host = HostInfo {
      version: "bench".to_owned(),
      built: serde_json::json!([]),
      devices: serde_json::json!([]),
      parts: serde_json::json!({ "slots": [] }),
      numerics: Some(the::runs::testing::EPOCH.to_owned()),
    };

    let dashboard = serve(&store, host, &options).map_err(BenchError::other)?;
    let address = dashboard.address().to_string();

    let mut streams = (0..count)
      .map(|_| Subscriber::open(&address, &run, start))
      .collect::<Result<Vec<_>, _>>()?;

    b.throughput_items(count as u64);

    let measured = b.try_iter(|| {
      attempt.work(1).map_err(BenchError::other)?;

      let newest = attempt.last_seq();
      let deadline = Instant::now() + PATIENCE;

      while streams.iter().any(|stream| stream.latest < newest) {
        check(
          Instant::now() < deadline,
          "every stream is sent the line it was waiting for",
        )?;

        for stream in &mut streams {
          stream.look();
        }
      }

      Ok(newest)
    });

    drop(streams);
    dashboard.stop().map_err(BenchError::other)?;

    measured
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn an_id_line_names_the_sequence_number_after_the_run() {
    assert_eq!(seq_of("id: 0123456789abcdef:42\n"), Some(42));
    assert_eq!(seq_of("id: 0123456789abcdef:7\r\n"), Some(7));
    assert_eq!(seq_of("event: line\n"), None);
    assert_eq!(seq_of("id: nothing\n"), None);
  }
}
