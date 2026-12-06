//! The reads of the Signals, Space and Store pages: a waveform, a spectrogram, a run's projected points, a row's
//! neighbours, two runs' pictures compared, a peek into an artifact's array and a page of the store's listing, each
//! asked of a server over a synthetic store, each row counting the bytes it was sent.

use std::cell::Cell;
use std::rc::Rc;

use the::dash::testing::{SignalsSpec, SpaceSpec, signals, space};
use the::runs::testing::{EPOCH, Synthetic, run};
use the::store::Store;

use super::client::get;
use super::{id_of, start};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Channels of the recording behind the signal rows.
const CHANNELS: usize = 105;

/// The same in a quick run.
const QUICK_CHANNELS: usize = 8;

/// Samples per second of that recording.
const RATE_HZ: f64 = 500.0;

/// Seconds of that recording, all of which the spectrogram row reads.
const SECONDS: f64 = 60.0;

/// The same in a quick run.
const QUICK_SECONDS: f64 = 4.0;

/// Seconds the waveform row reads.
const WAVE_SECONDS: f64 = 10.0;

/// The same in a quick run.
const QUICK_WAVE_SECONDS: f64 = 2.0;

/// Pixel columns both signal rows ask for.
const PX: usize = 1200;

/// The spectrogram's window.
const NFFT: usize = 256;

/// Rows of the space behind the space rows, every one a test row.
const ROWS: usize = 20_000;

/// The same in a quick run.
const QUICK_ROWS: usize = 600;

/// Values per row of that space.
const DIM: usize = 768;

/// The same in a quick run.
const QUICK_DIM: usize = 16;

/// Neighbours the neighbours row asks for.
const NEIGHBOURS: usize = 10;

/// Artifacts one page of the store's listing asks for.
const PAGE_SIZE: usize = 100;

/// The benchmarks `dash/signals/wave`, `dash/signals/spectrogram`, `dash/space/points`, `dash/space/neighbours`,
/// `dash/space/compare`, `dash/store/peek` and `dash/store/page`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a fixture cannot be written, a server cannot start or a read is refused.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let channels = suite.sized(CHANNELS, QUICK_CHANNELS);
  let seconds = suite.sized(SECONDS, QUICK_SECONDS);
  let wave_seconds = suite.sized(WAVE_SECONDS, QUICK_WAVE_SECONDS);
  let (rows, dim) = (suite.sized(ROWS, QUICK_ROWS), suite.sized(DIM, QUICK_DIM));

  let signal_paths = [
    (
      "dash/signals/wave",
      format!("/api/data/synthetic/S01.read/wave?t0=0&t1={wave_seconds}&px={PX}"),
    ),
    (
      "dash/signals/spectrogram",
      format!("/api/data/synthetic/S01.read/spectrogram?ch=0&t0=0&t1={seconds}&px={PX}&nfft={NFFT}"),
    ),
  ];

  for (name, path) in signal_paths {
    suite.bench(name, |b| {
      let outer = b.scratch_dir()?;
      let store = Store::open(outer.path().join("store"))?;
      let spec = SignalsSpec {
        subjects: 1,
        channels,
        rate_hz: RATE_HZ,
        seconds,
        ..SignalsSpec::default()
      };

      signals(&store, &spec).map_err(BenchError::other)?;

      let dashboard = start(&store)?;
      let address = dashboard.address().to_string();
      let sent = bytes_counter(b);

      b.try_iter(|| read(&address, &path, &sent))?;

      Ok(())
    })?;
  }

  suite.bench("dash/space/points", |b| {
    let (_outer, _store, dashboard, id) = served_space(b, rows, dim)?;
    let address = dashboard.address().to_string();
    let path = format!("/api/space/{id}/points?role=test");
    let sent = bytes_counter(b);

    b.throughput_items(rows as u64);
    b.try_iter(|| read(&address, &path, &sent))
  })?;

  suite.bench("dash/space/neighbours", |b| {
    let (_outer, _store, dashboard, id) = served_space(b, rows, dim)?;
    let address = dashboard.address().to_string();
    let path = format!("/api/space/{id}/neighbours?role=test&row=0&k={NEIGHBOURS}");
    let sent = bytes_counter(b);

    b.throughput_items(rows as u64);
    b.try_iter(|| read(&address, &path, &sent))
  })?;

  // The comparison's GET aligns the two stored pictures; the CKA beside it is read from the store, not computed.
  suite.bench("dash/space/compare", |b| {
    let (_outer, store, dashboard, a) = served_space(b, rows, dim)?;
    let second = run(
      &store,
      &Synthetic {
        seed: 2,
        ..Synthetic::default()
      },
    )
    .map_err(BenchError::other)?;
    let spec = SpaceSpec {
      seed: 2,
      ..space_spec(rows, dim)
    };

    space(&store, &second, &spec).map_err(BenchError::other)?;

    let address = dashboard.address().to_string();
    let path = format!("/api/space/compare?a={a}&b={}&role=test", id_of(&second));
    let sent = bytes_counter(b);

    b.throughput_items(rows as u64);
    b.try_iter(|| read(&address, &path, &sent))
  })?;

  suite.bench("dash/store/peek", |b| {
    let (_outer, store, dashboard, id) = served_space(b, rows, dim)?;
    let run = the::runs::list::resolve(&store, &id).map_err(BenchError::other)?;
    let embeddings = the::runs::artifacts::find_embeddings(&store, &run, None)
      .map_err(BenchError::other)?
      .ok_or_else(|| BenchError::other("the space has no embeddings"))?;
    let address = dashboard.address().to_string();
    let path = format!("/api/artifacts/{}/peek?path=vectors.npy", embeddings.key());
    let sent = bytes_counter(b);

    b.try_iter(|| read(&address, &path, &sent))
  })?;

  suite.bench("dash/store/page", |b| {
    let (_outer, _store, dashboard, _id) = served_space(b, rows, dim)?;
    let address = dashboard.address().to_string();
    let path = format!("/api/store?page=0&size={PAGE_SIZE}");
    let sent = bytes_counter(b);

    b.try_iter(|| read(&address, &path, &sent))
  })
}

/// The space of `rows` test rows of `dim` values the space rows serve, with no report.
fn space_spec(rows: usize, dim: usize) -> SpaceSpec {
  SpaceSpec {
    rows,
    dim,
    epoch: EPOCH.to_owned(),
    report: false,
    test_only: true,
    ..SpaceSpec::default()
  }
}

/// A count of the reply bytes this row's reads were sent, reported beside the time.
fn bytes_counter(b: &mut crate::measure::Bencher<'_>) -> Rc<Cell<u64>> {
  let sent = Rc::new(Cell::new(0));
  let read = Rc::clone(&sent);

  b.ops("bytes sent", move || read.get());

  sent
}

/// Asks `path`, checks it is answered 200 and counts its body's bytes into `sent`.
fn read(address: &str, path: &str, sent: &Cell<u64>) -> Result<(), BenchError> {
  let reply = get(address, path)?;

  check(reply.status == 200, "the read is answered")?;
  sent.set(sent.get() + reply.body.len() as u64);

  Ok(())
}

/// A served store holding one run with a space of `rows` test rows of `dim` values, its PCA pinned; the run's id.
fn served_space(
  b: &crate::measure::Bencher<'_>,
  rows: usize,
  dim: usize,
) -> Result<(tempfile::TempDir, Store, the::dash::Dashboard, String), BenchError> {
  let outer = b.scratch_dir()?;
  let store = Store::open(outer.path().join("store"))?;
  let key = run(&store, &Synthetic::default()).map_err(BenchError::other)?;

  space(&store, &key, &space_spec(rows, dim)).map_err(BenchError::other)?;

  let dashboard = start(&store)?;

  Ok((outer, store, dashboard, id_of(&key)))
}
