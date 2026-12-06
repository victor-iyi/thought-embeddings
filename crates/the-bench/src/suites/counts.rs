//! Properties of every counting row together: a count does not depend on the thread count, and no suite builds an
//! address that leaves the machine.

use std::sync::Arc;

use rayon::ThreadPoolBuilder;
use the::adapter::IngestError;
use the::hub::HubError;

use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::probe::counted;
use crate::testing::TestResult;

/// The exact count of the row of `suite` whose name holds `row`, on a rayon pool of `threads` threads.
fn on_pool(
  threads: usize,
  suite: impl Fn(&mut Suite) -> Result<(), BenchError> + Send + Sync,
  row: &str,
) -> Result<u64, Box<dyn std::error::Error>> {
  let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;

  Ok(pool.install(|| counted(suite, row))?.count)
}

/// The exact count of the row of `suite` whose name holds `row`, run on a plain thread started from inside a rayon
/// pool of `threads` threads.
fn beside_pool(
  threads: usize,
  suite: impl Fn(&mut Suite) -> Result<(), BenchError> + Send + Sync,
  row: &str,
) -> Result<u64, Box<dyn std::error::Error>> {
  let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
  let count = pool.install(|| std::thread::scope(|scope| scope.spawn(|| counted(suite, row)).join()));

  match count {
    Ok(count) => Ok(count?.count),
    Err(panic) => std::panic::resume_unwind(panic),
  }
}

/// Whether `error`, or an error it wraps, is the refusal of a blocking network call on a rayon thread.
fn refused_on_rayon(error: &(dyn std::error::Error + 'static)) -> bool {
  let inner: Option<&(dyn std::error::Error + 'static)> = if let Some(bench) = error.downcast_ref::<BenchError>() {
    match bench {
      BenchError::Ingest(IngestError::WrongThread { .. }) => return true,
      BenchError::Benchmark { source, .. } | BenchError::Other(source) => Some(source.as_ref()),
      _ => error.source(),
    }
  } else if let Some(hub) = error.downcast_ref::<HubError>() {
    match hub {
      HubError::Ingest(IngestError::WrongThread { .. }) => return true,
      _ => error.source(),
    }
  } else if let Some(ingest) = error.downcast_ref::<IngestError>() {
    return matches!(ingest, IngestError::WrongThread { .. });
  } else {
    error.source()
  };

  inner.is_some_and(refused_on_rayon)
}

#[test]
fn exact_counts_do_not_depend_on_the_thread_count() -> TestResult {
  type Row = (&'static str, fn(&mut Suite) -> Result<(), BenchError>, &'static str);

  let rows: [Row; 6] = [
    ("store", crate::suites::store, "tier/remote-hit"),
    ("store", crate::suites::store, "tier/push"),
    ("store", crate::suites::store, "tier/publish"),
    ("runs", crate::suites::runs, "chain/walk"),
    ("view", crate::suites::view, "prefetch/36-recordings"),
    ("train", crate::suites::train, "matrix/prescan/16-runs/slow-tier"),
  ];

  for (suite, run, row) in rows {
    let one = on_pool(1, run, row)?;
    let many = on_pool(rayon::current_num_threads().max(2), run, row)?;

    assert_eq!(
      one, many,
      "{suite} {row}: the count is the same on one thread and on many"
    );
  }

  // The download rows call the blocking network forms, which refuse a rayon thread: their work runs on the async
  // runtime, which no rayon pool sizes. So each is refused inside the pool, and counts the same from a plain thread
  // started inside a one-thread pool and inside a larger one.
  let network: [Row; 2] = [
    ("net", crate::suites::net, "fetch/64x1MiB"),
    ("net", crate::suites::net, "hub/pin/8-headers"),
  ];

  for (suite, run, row) in network {
    let inside = ThreadPoolBuilder::new()
      .num_threads(2)
      .build()?
      .install(|| counted(run, row));

    assert!(
      inside.as_ref().is_err_and(|error| refused_on_rayon(error)),
      "{suite} {row}: a rayon thread is refused, got {inside:?}"
    );

    let one = beside_pool(1, run, row)?;
    let many = beside_pool(rayon::current_num_threads().max(2), run, row)?;

    assert_eq!(
      one, many,
      "{suite} {row}: the count is the same beside one thread and beside many"
    );
  }

  Ok(())
}

#[test]
fn every_url_a_suite_builds_points_at_the_local_server() -> TestResult {
  use the::ingest::testing::Server;

  const LOCAL: &str = "http://127.0.0.1";

  // The hosts of the download rows and the journey: their files, and the Hub endpoint the options name.
  let server = Server::files([("a.bin", vec![0_u8; 8])])?;
  let remote = crate::suites::net::rig_files(&server);

  assert!(server.address().starts_with(LOCAL), "{}", server.address());
  assert!(remote.iter().all(|file| file.url.starts_with(LOCAL)), "{remote:?}");

  let hub = the::hub::testing::hub(the::hub::testing::files());

  assert!(
    the::hub::testing::options(&hub)
      .endpoint
      .is_some_and(|endpoint| endpoint.starts_with(LOCAL)),
    "the Hub's endpoint is the local server"
  );

  let (host, demo) = crate::suites::journey::journey_dataset(0)?;
  let urls: Vec<String> = demo.remote.iter().flatten().map(|file| file.url.clone()).collect();

  assert!(
    host.address().starts_with(LOCAL) && urls.iter().all(|url| url.starts_with(LOCAL)),
    "{urls:?}"
  );

  // The dashboard binds the loopback address.
  let root = tempfile::tempdir_in(the::store::scratch_root()?)?;
  let store = Arc::new(the::store::Store::open(root.path())?);
  let dashboard = crate::suites::dash::start(&store)?;

  assert!(
    format!("http://{}", dashboard.address()).starts_with(LOCAL),
    "{}",
    dashboard.address()
  );

  Ok(())
}
