//! Tests of a fetch and a build side by side: units start as their files land, the result is a fetch then a build,
//! and the build slots, the threads and the pools stay bounded.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use the_adapter::{Adapter, IngestError, RemoteFile};
use the_store::{Cancel, Determinism, DirTier, Producer, Recipe, Store};

use super::gauge::{LIVE, MOST};
use super::{BUILDS, fetch_and_build, fetch_and_build_blocking};
use crate::engine::test_adapter::{Arriving, Gate};
use crate::index::pinned_source;
use crate::jobs::Options;
use crate::test_support::TestResult;
use crate::testing::{Reply, Seen, Server, sha256};
use crate::{BuildSummary, FetchSummary, build, fetch, pinned_dataset};

/// How long a test waits for something that should happen at once before calling it stuck.
const PATIENCE: Duration = Duration::from_secs(30);

/// The demo files each test publishes: names and texts of different lengths.
const FILES: [(&str, &str); 3] = [
  ("S1.csv", "The cat sat.;1 2 3 4\n"),
  ("S2.csv", "A dog ran.;5 6 7\nThe end.;8 9\n"),
  ("S3.csv", "Rain.;1\n"),
];

/// The variable that tells a re-run test binary which test it runs as a child.
const CHILD: &str = "THE_INGEST_PIPELINE_CHILD";

/// Keys the prefetch beside a fetch and build reads from its slow tier.
const PREFETCHED: usize = 16;

/// What the slow tier waits in each call it answers.
const TIER_LATENCY: Duration = Duration::from_millis(50);

/// Runs `body` in a child process of this test binary, as the test `name` of this module alone, with `THE_NO_DOTENV`
/// set and `env` added: the build slots and the runtime's counts are per process.
fn in_child(name: &str, env: &[(&str, &str)], body: impl FnOnce() -> TestResult) -> TestResult {
  let module = module_path!();
  let test = format!("{}::{name}", module.split_once("::").map_or(module, |(_, rest)| rest));

  if std::env::var(CHILD).is_ok_and(|child| child == test) {
    return body();
  }

  let mut command = std::process::Command::new(std::env::current_exe()?);

  command
    .args([test.as_str(), "--exact", "--test-threads", "1", "--nocapture"])
    .env(CHILD, &test)
    .env("THE_NO_DOTENV", "1")
    .envs(env.iter().copied());

  let output = command.output()?;
  let (out, err) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  if !output.status.success() || !out.contains("1 passed") {
    return Err(format!("{test} failed in its child process:\n{out}\n{err}").into());
  }

  Ok(())
}

/// [`FILES`] as published under `prefix` of the server at `address`.
fn published(address: &str, prefix: &str) -> Vec<RemoteFile> {
  FILES
    .iter()
    .map(|(name, text)| RemoteFile {
      path: (*name).to_owned(),
      url: format!("{address}{prefix}/{name}"),
      bytes: Some(text.len() as u64),
      sha256: Some(sha256(text.as_bytes())),
    })
    .collect()
}

/// The body of `path` (any prefix) among [`FILES`], whole or from where a range asks.
fn reply(request: &Seen) -> Reply {
  FILES
    .iter()
    .find(|(name, _)| request.path.ends_with(&format!("/{name}")))
    .map_or_else(
      || Reply::status(404),
      |(_, text)| Reply::file(text.as_bytes(), request.range),
    )
}

/// An honest host of [`FILES`] that holds back `/S2.csv` until `gate` opens; `held` says if it gave up waiting.
fn holding_server(gate: &Arc<Gate>, held: &Arc<AtomicBool>) -> Result<Server, std::io::Error> {
  let (gate, held) = (Arc::clone(gate), Arc::clone(held));

  Server::start(move |request, _| {
    if request.path == "/S2.csv" && !gate.wait(PATIENCE) {
      held.store(true, Ordering::Release);
    }

    reply(request)
  })
}

/// What two runs must agree on: each fetched file, and every key of the build and the pins.
fn keyed(
  store: &Store,
  fetched: &FetchSummary,
  built: &BuildSummary,
) -> Result<impl PartialEq + std::fmt::Debug + use<>, IngestError> {
  let files: Vec<_> = fetched
    .files
    .iter()
    .map(|file| (file.path.clone(), file.bytes, file.outcome))
    .collect();

  let units: Vec<_> = built
    .units
    .iter()
    .map(|unit| (unit.name.clone(), unit.recording))
    .collect();
  let source = pinned_source(store, built.dataset.as_str())?;
  let dataset = pinned_dataset(store, built.dataset.as_str())?.map(|(key, _)| key);

  Ok((files, units, built.source_key, built.key, source, dataset))
}

/// A leaked adapter, as the async form wants one.
fn leaked(adapter: Arriving) -> &'static Arriving {
  Box::leak(Box::new(adapter))
}

#[test]
fn a_unit_starts_while_another_file_still_downloads() -> TestResult {
  let (gate, held) = (Arc::new(Gate::default()), Arc::new(AtomicBool::new(false)));
  let server = holding_server(&gate, &held)?;

  let adapter = Arriving {
    names_files: true,
    remote: Some(published(server.address(), "")),
    gate: Some(("S1.csv".to_owned(), Arc::clone(&gate))),
    ..Arriving::default()
  };

  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;

  let (fetched, built) = fetch_and_build_blocking(&store, &adapter, &work.path().join("source"), &Options::default())?;

  assert!(
    !held.load(Ordering::Acquire),
    "S2 was released by S1's lowering, so S1 started while S2 downloaded"
  );

  assert_eq!((fetched.files.len(), built.lowered()), (3, 3));

  Ok(())
}

#[test]
fn no_unit_starts_before_its_files_fingerprints_are_in_the_store() -> TestResult {
  let server = Server::start(|request, _| reply(request))?;
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;

  let adapter = leaked(Arriving {
    names_files: true,
    remote: Some(published(server.address(), "")),
    store: Some(store.clone()),
    ..Arriving::default()
  });

  let cancel = Cancel::new();
  let both = fetch_and_build(
    store,
    adapter,
    work.path().join("source"),
    Options::new(cancel.clone()),
    None,
  );
  let (_, built) = the_io::block_on(both, &cancel)??;
  let starts = adapter.starts();

  assert_eq!((built.lowered(), starts.len()), (3, 3));
  assert!(starts.iter().all(|start| start.fingerprinted), "{starts:?}");

  Ok(())
}

#[test]
fn fetch_and_build_equals_fetch_then_build() -> TestResult {
  let server = Server::start(|request, _| reply(request))?;
  let work = tempfile::tempdir()?;

  let adapter = leaked(Arriving {
    names_files: true,
    remote: Some(published(server.address(), "")),
    ..Arriving::default()
  });

  let serial = Store::open(work.path().join("serial"))?;
  let root = work.path().join("serial-source");
  let fetched = fetch(&serial, adapter, &root, &Options::default())?;
  let built = build(&serial, adapter, &root, &Options::default())?;
  let expected = keyed(&serial, &fetched, &built)?;

  let blocking = Store::open(work.path().join("blocking"))?;
  let (fetched, built) = fetch_and_build_blocking(
    &blocking,
    adapter,
    &work.path().join("blocking-source"),
    &Options::default(),
  )?;

  assert_eq!(keyed(&blocking, &fetched, &built)?, expected);

  let awaited = Store::open(work.path().join("awaited"))?;
  let cancel = Cancel::new();

  let both = fetch_and_build(
    awaited.clone(),
    adapter,
    work.path().join("awaited-source"),
    Options::new(cancel.clone()),
    None,
  );

  let (fetched, built) = the_io::block_on(both, &cancel)??;

  assert_eq!(keyed(&awaited, &fetched, &built)?, expected);

  Ok(())
}

#[test]
fn a_failed_download_pins_nothing() -> TestResult {
  // S3 is missing from the host: the fetch fails, the build is abandoned, and the fetch's error is the answer.
  let server = Server::start(|request, _| {
    if request.path.ends_with("/S3.csv") {
      Reply::status(404)
    } else {
      reply(request)
    }
  })?;

  let work = tempfile::tempdir()?;

  let adapter = leaked(Arriving {
    names_files: true,
    remote: Some(published(server.address(), "")),
    ..Arriving::default()
  });

  let store = Store::open(work.path().join("blocking"))?;
  let failed = fetch_and_build_blocking(
    &store,
    adapter,
    &work.path().join("blocking-source"),
    &Options::default(),
  );

  assert!(matches!(failed, Err(IngestError::Files { .. })), "{failed:?}");
  assert!(pinned_dataset(&store, adapter.id())?.is_none());

  let store = Store::open(work.path().join("awaited"))?;
  let cancel = Cancel::new();

  let both = fetch_and_build(
    store.clone(),
    adapter,
    work.path().join("awaited-source"),
    Options::new(cancel.clone()),
    None,
  );

  let failed = the_io::block_on(both, &cancel)?;

  assert!(matches!(failed, Err(IngestError::Files { .. })), "{failed:?}");
  assert!(pinned_dataset(&store, adapter.id())?.is_none());
  assert!(pinned_source(&store, adapter.id())?.is_none());

  Ok(())
}

/// Waits, a moment at a time and for at most [`PATIENCE`], until `done` says so.
fn until(done: impl Fn() -> bool) -> bool {
  let began = Instant::now();

  while !done() {
    if began.elapsed() > PATIENCE {
      return false;
    }

    std::thread::sleep(Duration::from_millis(5));
  }

  true
}

#[test]
fn dropping_the_future_cancels_and_frees_the_build_slot() -> TestResult {
  in_child("dropping_the_future_cancels_and_frees_the_build_slot", &[], || {
    let (gate, held) = (Arc::new(Gate::default()), Arc::new(AtomicBool::new(false)));
    let started = Arc::new(Gate::default());
    let server = holding_server(&gate, &held)?;
    let work = tempfile::tempdir()?;
    let store = Store::open(work.path().join("store"))?;

    // S1 lowers and says so; S2 is held back until the test ends, so the build stays open.
    let adapter = leaked(Arriving {
      names_files: true,
      remote: Some(published(server.address(), "")),
      gate: Some(("S1.csv".to_owned(), Arc::clone(&started))),
      ..Arriving::default()
    });

    let both = fetch_and_build(
      store.clone(),
      adapter,
      work.path().join("source"),
      Options::default(),
      None,
    );

    let task = the_io::runtime().spawn(both);

    assert!(started.wait(PATIENCE), "S1 lowered while S2 was held");
    assert_eq!(LIVE.load(Ordering::Acquire), 1, "one build thread runs");

    task.abort();

    assert!(until(|| LIVE.load(Ordering::Acquire) == 0), "the build thread ended");
    assert!(pinned_dataset(&store, adapter.id())?.is_none());

    let both = [BUILDS.try_acquire(), BUILDS.try_acquire()];
    assert!(both.iter().all(Option::is_some), "both build slots are free again");

    gate.open();

    Ok(())
  })
}

#[test]
fn both_forms_finish_on_a_one_thread_pool() -> TestResult {
  let server = Server::start(|request, _| reply(request))?;
  let work = tempfile::tempdir()?;
  let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build()?);

  let adapter = leaked(Arriving {
    names_files: true,
    remote: Some(published(server.address(), "")),
    ..Arriving::default()
  });

  let cancel = Cancel::new();

  let both = fetch_and_build(
    Store::open(work.path().join("awaited"))?,
    adapter,
    work.path().join("awaited-source"),
    Options::new(cancel.clone()).with_jobs(Some(1)),
    Some(pool),
  );

  let (_, built) = the_io::block_on(both, &cancel)??;
  assert_eq!(built.lowered(), 3);

  let store = Store::open(work.path().join("blocking"))?;
  let options = Options::default().with_jobs(Some(1));
  let (_, built) = fetch_and_build_blocking(&store, adapter, &work.path().join("blocking-source"), &options)?;
  assert_eq!(built.lowered(), 3);

  Ok(())
}

#[test]
fn a_par_iter_finishes_while_many_calls_run() -> TestResult {
  in_child("a_par_iter_finishes_while_many_calls_run", &[], || {
    let calls = 2 * std::thread::available_parallelism().map_or(4, std::num::NonZero::get);

    // No file is served before every call's fetch has started: so every fetch starts before any build leg ends.
    let (count, all_started) = (Arc::new(AtomicUsize::new(0)), Arc::new(Gate::default()));
    let gave_up = Arc::new(AtomicBool::new(false));

    let server = Server::start({
      let (all_started, gave_up) = (Arc::clone(&all_started), Arc::clone(&gave_up));

      move |request, _| {
        if !all_started.wait(PATIENCE) {
          gave_up.store(true, Ordering::Release);
        }

        reply(request)
      }
    })?;

    let work = tempfile::tempdir()?;
    let mut tasks = Vec::with_capacity(calls);

    for call in 0..calls {
      let adapter = leaked(Arriving {
        names_files: true,
        remote: Some(published(server.address(), &format!("/c{call}"))),
        fetches: Some((Arc::clone(&count), calls, Arc::clone(&all_started))),
        ..Arriving::default()
      });

      let both = fetch_and_build(
        Store::open(work.path().join(format!("store-{call}")))?,
        adapter,
        work.path().join(format!("source-{call}")),
        Options::default(),
        None,
      );

      tasks.push(the_io::runtime().spawn(both));
    }

    // The global pool is free while the build legs wait for their files: their threads wait, its workers do not.
    let sum: u64 = (0..10_000_u64).into_par_iter().sum();
    assert_eq!(sum, 49_995_000);

    let results = Mutex::new(Vec::with_capacity(calls));

    for task in tasks {
      let cancel = Cancel::new();
      let joined = the_io::block_on(task, &cancel)?;

      results
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(joined.map_err(|error| error.to_string()));
    }

    let results = results.into_inner().unwrap_or_else(PoisonError::into_inner);

    assert!(
      !gave_up.load(Ordering::Acquire),
      "every call's fetch started before any file was served"
    );
    assert_eq!(count.load(Ordering::Acquire), calls);
    assert!(
      results
        .iter()
        .all(|result| matches!(result, Ok(Ok((_, built))) if built.lowered() == 3)),
      "{results:?}"
    );

    assert!(MOST.load(Ordering::Acquire) <= 2, "at most two build threads at once");
    assert_eq!(LIVE.load(Ordering::Acquire), 0);

    Ok(())
  })
}

#[test]
fn the_blocking_form_refuses_on_rayon_and_the_runtime() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let root = work.path().join("source");
  let adapter = leaked(Arriving::default());
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let on_rayon = pool.install(|| fetch_and_build_blocking(&store, adapter, &root, &Options::default()));

  assert!(matches!(on_rayon, Err(IngestError::WrongThread { .. })), "{on_rayon:?}");

  let cancel = Cancel::new();

  let on_runtime = the_io::block_on(
    async move { fetch_and_build_blocking(&store, adapter, &root, &Options::default()) },
    &cancel,
  )?;

  assert!(
    matches!(on_runtime, Err(IngestError::WrongThread { use_instead }) if use_instead == "the_ingest::fetch_and_build"),
    "{on_runtime:?}"
  );

  Ok(())
}

/// Compiles only if `value` can be handed to another thread and outlive its caller.
fn send_static<T: Send + 'static>(value: T) -> T {
  value
}

#[test]
fn the_fetch_and_build_future_is_send_and_static() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let adapter = leaked(Arriving::default());

  // Built and dropped unpolled: only its type is checked.
  drop(send_static(fetch_and_build(
    store,
    adapter,
    work.path().join("source"),
    Options::default(),
    None,
  )));

  Ok(())
}

/// A store whose remote tier, slow in every call, holds [`PREFETCHED`] artifacts; their keys beside it.
fn slow_store(
  work: &Path,
) -> Result<(Store, the_store::testing::tier::Probe, Vec<the_store::Key>), Box<dyn std::error::Error>> {
  use the_store::testing::tier::{Probe, SlowTier};

  let tier = work.join("tier");
  std::fs::create_dir_all(&tier)?;

  let maker = Store::open(work.join("maker"))?.with_remote(DirTier::open(&tier)?);
  let mut keys = Vec::with_capacity(PREFETCHED);

  for at in 0..PREFETCHED {
    let recipe = Recipe::new("test.prefetched", Producer::built_in("the-ingest-pipeline-test", "1")).params(&at)?;
    let (artifact, _) = maker.get_or_create(&recipe, Determinism::Exact, |dir| {
      Ok(std::fs::write(dir.join("value.txt"), at.to_string())?)
    })?;

    keys.push(artifact.key());
  }

  let probe = Probe::new(TIER_LATENCY);
  let store = Store::open(work.join("reader"))?.with_remote(SlowTier::new(DirTier::open(&tier)?, probe.clone()));

  Ok((store, probe, keys))
}

#[test]
fn a_ready_mark_completes_while_a_16_key_prefetch_runs() -> TestResult {
  in_child(
    "a_ready_mark_completes_while_a_16_key_prefetch_runs",
    &[("THE_IO_CALLS", "3")],
    || {
      let work = tempfile::tempdir()?;
      let (slow, probe, keys) = slow_store(work.path())?;

      let prefetching = std::thread::spawn(move || {
        let fetched = slow.prefetch(&keys, &Cancel::new());
        (fetched, Instant::now())
      });

      assert!(until(|| probe.total() > 0), "the prefetch has begun");

      let server = Server::start(|request, _| reply(request))?;
      let store = Store::open(work.path().join("store"))?;

      let adapter = Arriving {
        names_files: true,
        remote: Some(published(server.address(), "")[..2].to_vec()),
        ..Arriving::default()
      };

      let (fetched, built) =
        fetch_and_build_blocking(&store, &adapter, &work.path().join("source"), &Options::default())?;
      let finished = Instant::now();

      let (prefetched, prefetch_ended) = prefetching.join().map_err(|_| "the prefetch panicked")?;

      assert_eq!((fetched.files.len(), built.lowered()), (2, 2));
      assert!(
        prefetched?.iter().all(|&fetched| fetched),
        "every key came from the tier"
      );
      assert!(
        finished < prefetch_ended,
        "the fetch and the build ended before the prefetch"
      );

      Ok(())
    },
  )
}
