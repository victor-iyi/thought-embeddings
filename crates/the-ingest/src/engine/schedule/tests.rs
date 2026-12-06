//! Tests of the build that runs as files arrive: when units start, and that its result is a build's.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use the_adapter::{Adapter, IngestError};
use the_store::Store;

use super::{build_as_ready, schedule};
use crate::engine::Ready;
use crate::engine::test_adapter::{Arriving, Gate};
use crate::index::pinned_source;
use crate::jobs::Options;
use crate::test_support::TestResult;
use crate::{BuildSummary, build, pinned_dataset};

/// How long a test waits for a unit to start before calling it stuck.
const PATIENCE: Duration = Duration::from_secs(30);

/// Wakes that change nothing, in `a_finished_unit_starts_no_new_discovery`.
const POKES: usize = 40;

/// The demo files every test builds: names and texts of different lengths, so the largest-first order is fixed.
const FILES: [(&str, &str); 4] = [
  ("S1.csv", "The cat sat.;1 2 3 4\n"),
  ("S2.csv", "A dog ran.;5 6 7\nThe end.;8 9\n"),
  ("S3.csv", "Rain.;1\n"),
  ("S4.csv", "Long words follow here.;1 2 3 4 5 6 7 8 9 10 11 12\n"),
];

/// Writes [`FILES`] into a fresh source folder under `work`.
fn source(work: &Path) -> Result<std::path::PathBuf, std::io::Error> {
  let root = work.join("source");
  std::fs::create_dir_all(&root)?;

  for (name, text) in FILES {
    std::fs::write(root.join(name), text)?;
  }

  Ok(root)
}

/// What two builds must agree on: every key of the summary, the pinned indexes and both pins.
fn keyed(store: &Store, built: &BuildSummary) -> Result<impl PartialEq + std::fmt::Debug + use<>, IngestError> {
  let units: Vec<_> = built
    .units
    .iter()
    .map(|unit| (unit.name.clone(), unit.recording, unit.native.is_some()))
    .collect();

  let pinned = pinned_source(store, built.dataset.as_str())?;
  let dataset = pinned_dataset(store, built.dataset.as_str())?.map(|(key, _)| key);

  Ok((
    units,
    built.source_key,
    built.source.clone(),
    built.key,
    pinned,
    dataset,
  ))
}

#[test]
fn a_unit_starts_once_its_files_are_marked_and_not_before() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let ready = Arc::new(Ready::new());
  let gate = Arc::new(Gate::default());

  let adapter = Arc::new(Arriving {
    names_files: true,
    ready: Some(Arc::clone(&ready)),
    gate: Some(("S1.csv".to_owned(), Arc::clone(&gate))),
    ..Arriving::default()
  });

  let building = std::thread::spawn({
    let (adapter, ready, root, store) = (Arc::clone(&adapter), Arc::clone(&ready), root.clone(), store.clone());
    move || build_as_ready(&store, adapter.as_ref(), &root, &Options::default(), &ready)
  });

  ready.mark("S1.csv");

  assert!(gate.wait(PATIENCE), "S1 started once its file was marked");
  assert_eq!(
    adapter
      .starts()
      .iter()
      .map(|start| start.name.as_str())
      .collect::<Vec<_>>(),
    ["S1.csv"],
    "no other unit starts before its file is marked"
  );

  for name in ["S4.csv", "S2.csv", "S3.csv"] {
    ready.mark(name);
  }

  ready.close();

  let built = building.join().map_err(|_| "the build panicked")??;
  let starts = adapter.starts();

  assert_eq!(built.units.len(), 4);
  assert_eq!(starts.len(), 4);
  assert!(starts.iter().all(|start| start.marked), "{starts:?}");
  assert!(!starts[0].closed, "S1 started before the fetch ended");

  Ok(())
}

// Each poke wakes the scheduler. A walk of the folder per wake would cost a fetch of N files O(N^2) reads.
#[test]
fn a_finished_unit_starts_no_new_discovery() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let ready = Arc::new(Ready::new());
  let gate = Arc::new(Gate::default());

  let adapter = Arc::new(Arriving {
    names_files: true,
    ready: Some(Arc::clone(&ready)),
    gate: Some(("S1.csv".to_owned(), Arc::clone(&gate))),
    ..Arriving::default()
  });

  let building = std::thread::spawn({
    let (adapter, ready, root, store) = (Arc::clone(&adapter), Arc::clone(&ready), root.clone(), store.clone());
    move || build_as_ready(&store, adapter.as_ref(), &root, &Options::default(), &ready)
  });

  ready.mark("S1.csv");
  assert!(gate.wait(PATIENCE), "S1 started once its file was marked");

  for _ in 0..POKES {
    ready.poke();
    std::thread::sleep(Duration::from_millis(1));
  }

  for name in ["S4.csv", "S2.csv", "S3.csv"] {
    ready.mark(name);
  }

  ready.close();

  let built = building.join().map_err(|_| "the build panicked")??;
  let discoveries = adapter.discoveries.load(std::sync::atomic::Ordering::Acquire);

  assert_eq!(built.units.len(), 4);

  // At most one before the first mark, one per mark, and the closing one.
  assert!(
    discoveries <= 1 + FILES.len() + 1,
    "{discoveries} discoveries for {POKES} pokes"
  );

  Ok(())
}

#[test]
fn an_adapter_that_says_nothing_waits_for_the_close() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let ready = Arc::new(Ready::new());

  let adapter = Arc::new(Arriving {
    names_files: false,
    ready: Some(Arc::clone(&ready)),
    ..Arriving::default()
  });

  let building = std::thread::spawn({
    let (adapter, ready, root, store) = (Arc::clone(&adapter), Arc::clone(&ready), root.clone(), store.clone());
    move || build_as_ready(&store, adapter.as_ref(), &root, &Options::default(), &ready)
  });

  for (name, _) in FILES {
    ready.mark(name);
  }

  ready.close();

  let built = building.join().map_err(|_| "the build panicked")??;
  let starts = adapter.starts();

  assert_eq!(built.units.len(), 4);
  assert!(
    starts.iter().all(|start| start.closed),
    "every unit waited for the close: {starts:?}"
  );

  Ok(())
}

#[test]
fn build_as_ready_equals_build() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let adapter = Arriving {
    names_files: true,
    ..Arriving::default()
  };

  let reference = Store::open(work.path().join("reference"))?;
  let built = build(&reference, &adapter, &root, &Options::default())?;
  let expected = keyed(&reference, &built)?;

  let names: Vec<&str> = FILES.iter().map(|(name, _)| *name).collect();
  let orders = [
    names.clone(),
    names.iter().rev().copied().collect(),
    vec![names[2], names[0], names[3], names[1]],
  ];

  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  for (at, order) in orders.iter().enumerate() {
    for pool in [Some(&one), None] {
      let store = Store::open(work.path().join(format!("store-{at}-{}", pool.is_some())))?;
      let ready = Arc::new(Ready::new());

      let marking = std::thread::spawn({
        let (ready, order) = (
          Arc::clone(&ready),
          order.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>(),
        );

        move || {
          for name in order {
            ready.mark(&name);
          }

          ready.close();
        }
      });

      let again = schedule(&store, &adapter, &root, &Options::default(), &ready, pool)?;
      marking.join().map_err(|_| "the marking thread panicked")?;

      assert_eq!(
        keyed(&store, &again)?,
        expected,
        "order {order:?}, a pool of one: {}",
        pool.is_some()
      );
    }
  }

  Ok(())
}

#[test]
fn an_abandoned_ready_pins_nothing() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let ready = Arc::new(Ready::new());

  let adapter = Arriving {
    names_files: true,
    ..Arriving::default()
  };

  let abandoning = std::thread::spawn({
    let ready = Arc::clone(&ready);

    move || {
      ready.mark("S1.csv");
      ready.abandon();
    }
  });

  let stopped = build_as_ready(&store, &adapter, &root, &Options::default(), &ready);
  abandoning.join().map_err(|_| "the abandoning thread panicked")?;

  assert!(matches!(stopped, Err(IngestError::Cancelled)), "{stopped:?}");
  assert!(pinned_dataset(&store, adapter.id())?.is_none());
  assert!(pinned_source(&store, adapter.id())?.is_none());

  Ok(())
}

#[test]
fn a_failed_unit_is_reported_as_build_reports_it() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;

  // Two malformed files: the error names both, in the same order.
  std::fs::write(root.join("S2.csv"), "no separator here\n")?;
  std::fs::write(root.join("S4.csv"), "nor here, in a longer line\n")?;

  let adapter = Arriving {
    names_files: true,
    ..Arriving::default()
  };

  let reference = build(
    &adapter_store(work.path(), "reference")?,
    &adapter,
    &root,
    &Options::default(),
  );

  let ready = Ready::new();

  for (name, _) in FILES {
    ready.mark(name);
  }

  let closing = Arc::new(ready);

  let marking = std::thread::spawn({
    let ready = Arc::clone(&closing);
    move || ready.close()
  });

  let store = adapter_store(work.path(), "as-ready")?;
  let again = schedule(&store, &adapter, &root, &Options::default(), &closing, None);
  marking.join().map_err(|_| "the closing thread panicked")?;

  match (reference, again) {
    (
      Err(IngestError::Files { total, failures }),
      Err(IngestError::Files {
        total: total_again,
        failures: again,
      }),
    ) => {
      assert_eq!((total, failures.len()), (4, 2));
      assert_eq!((total, &failures), (total_again, &again));
    }
    other => panic!("both builds fail on the same two units: {other:?}"),
  }

  assert!(pinned_dataset(&store, adapter.id())?.is_none());

  Ok(())
}

/// A fresh store named `name` under `work`.
fn adapter_store(work: &Path, name: &str) -> Result<Store, the_store::StoreError> {
  Store::open(work.join(name))
}

#[test]
fn an_open_ready_on_a_rayon_worker_is_refused() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let refused =
    pool.install(|| build_as_ready(&store, &Arriving::default(), &root, &Options::default(), &Ready::new()));

  assert!(matches!(refused, Err(IngestError::WrongThread { .. })), "{refused:?}");

  Ok(())
}

#[test]
fn build_still_runs_inside_pool_install() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let built =
    pool.install(|| build_as_ready(&store, &Arriving::default(), &root, &Options::default(), &Ready::all()))?;

  assert_eq!(built.lowered(), 4);

  Ok(())
}

#[test]
fn a_unit_that_panics_ends_the_build_with_its_panic_and_never_leaves_it_waiting() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let ready = Arc::new(Ready::new());

  let adapter = Arc::new(Arriving {
    names_files: true,
    panics: Some("S1.csv".to_owned()),
    ..Arriving::default()
  });

  let (sender, receiver) = std::sync::mpsc::channel();

  let building = std::thread::spawn({
    let (adapter, ready, root, store) = (Arc::clone(&adapter), Arc::clone(&ready), root.clone(), store.clone());

    move || {
      let options = Options::default();
      let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
      let ended = pool.map(|pool| schedule(&store, adapter.as_ref(), &root, &options, &ready, Some(&pool)));

      // Reached only if the panic was swallowed.
      let _ = sender.send(ended.is_ok());
    }
  });

  for (name, _) in FILES {
    ready.mark(name);
  }

  ready.close();

  // The sender is dropped without a send when the build thread panics, so the wait ends either way.
  let answer = receiver.recv_timeout(PATIENCE);

  assert!(
    matches!(answer, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)),
    "the build swallowed the panic or kept waiting: {answer:?}"
  );

  assert!(building.join().is_err(), "the unit's panic reaches the build's caller");
  assert!(pinned_dataset(&store, adapter.id())?.is_none());

  Ok(())
}
