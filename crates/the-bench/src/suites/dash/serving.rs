//! The serving rows: a stream backfilled from the start of a long run, a cheap request behind idle connections, and
//! cheap requests while a client sends its head a byte at a time.

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use the::runs::testing::{EPOCH, run};

use super::client::{Stream, get};
use super::{
  CHEAP_REQUESTS, IDLE_SOCKETS, LINES, QUICK_CHEAP_REQUESTS, QUICK_IDLE_SOCKETS, QUICK_LINES, SEGMENTS,
  SLOW_BYTE_EVERY, id_of, run_of, start,
};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The benchmarks `dash/stream/backfill-5k`, `dash/cheap/64-idle-sockets` and `dash/slow-client`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be written, a server cannot start, or a stream or request fails.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let lines = suite.sized(LINES, QUICK_LINES);
  let idle = suite.sized(IDLE_SOCKETS, QUICK_IDLE_SOCKETS);
  let mut status = None;

  suite.bench("dash/stream/backfill-5k", |b| {
    let store = b.scratch_store()?;
    let key = run(&store, &run_of(31, SEGMENTS, lines)).map_err(BenchError::other)?;
    let id = id_of(&key);

    let last = the::runs::RunReader::open(&store, &key, EPOCH)
      .map_err(BenchError::other)?
      .lines()
      .last()
      .map(|line| line.line.seq)
      .ok_or_else(|| BenchError::Check("the run holds lines".to_owned()))?;

    b.throughput_items(lines);

    // A server of its own each time, started before the clock: one server would keep the run's view after the first
    // opening, so every opening after it would time a hit and not the backfill.
    b.try_iter_with_setup(
      || start(&store),
      |dashboard| {
        let address = dashboard.address().to_string();
        // Asked to resume from before the first line, the server sends every line.
        let mut stream = Stream::open(&address, &id, Some(0))?;
        let carried = stream.until(last)?;

        check(carried >= lines, "the stream carries every line of the run")?;

        Ok((carried, dashboard))
      },
    )
  })?;

  suite.bench("dash/cheap/64-idle-sockets", |b| {
    let store = b.scratch_store()?;
    let dashboard = start(&store)?;
    let address = dashboard.address().to_string();
    let mut answered = None;

    b.try_iter_with_setup(
      || {
        // Connections that never send a byte: each holds a worker until the server's read deadline drops it.
        (0..idle)
          .map(|_| TcpStream::connect(&address).map_err(super::client::io(&address)))
          .collect::<Result<Vec<_>, _>>()
      },
      |sockets| {
        let reply = get(&address, "/api/meta")?;

        answered = Some(reply.status);

        Ok(sockets)
      },
    )?;

    status = answered;

    dashboard.stop().map_err(BenchError::other)
  })?;

  if let Some(code) = status {
    suite.note(format!(
      "dash: with {idle} idle connections open, GET /api/meta was answered with status {code}"
    ));
  }

  slow_client(suite)
}

/// `dash/slow-client`: one client sends a request head a byte at a time, one every [`SLOW_BYTE_EVERY`], while the
/// row times cheap `GET /api/meta` requests, each on a connection of its own. Its count is the requests refused, 0.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the server cannot start or a request fails.
fn slow_client(suite: &mut Suite) -> Result<(), BenchError> {
  let requests = suite.sized(CHEAP_REQUESTS, QUICK_CHEAP_REQUESTS);

  suite.bench("dash/slow-client", |b| {
    let store = b.scratch_store()?;
    let dashboard = start(&store)?;
    let address = dashboard.address().to_string();
    let refused = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));

    // A head that never ends: the server's read deadline cuts it off, and the client opens another.
    let dripping = {
      let (address, done) = (address.clone(), Arc::clone(&done));

      std::thread::spawn(move || {
        while !done.load(Ordering::SeqCst) {
          let Ok(mut socket) = TcpStream::connect(&address) else {
            return;
          };
          let head = format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\nX-Slow: ");

          for byte in head.bytes().chain(std::iter::repeat(b'a')) {
            if done.load(Ordering::SeqCst) || socket.write_all(&[byte]).is_err() {
              break;
            }

            std::thread::sleep(SLOW_BYTE_EVERY);
          }
        }
      })
    };

    {
      let refused = Arc::clone(&refused);
      b.ops("requests refused", move || refused.load(Ordering::SeqCst));
    }

    b.throughput_items(requests);

    let measured = b.try_iter(|| {
      for _ in 0..requests {
        if get(&address, "/api/meta")?.status != 200 {
          refused.fetch_add(1, Ordering::SeqCst);
        }
      }

      check(refused.load(Ordering::SeqCst) == 0, "no cheap request is refused")
    });

    done.store(true, Ordering::SeqCst);
    let _ = dripping.join();
    dashboard.stop().map_err(BenchError::other)?;

    measured
  })
}
