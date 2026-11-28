//! `obtain`: two datasets and a model in one call, equal to the serial path, on the process's network budget.

use std::time::Duration;

use the_ingest::testing::{Demo, Server, sha256};
use the_ingest::{IngestError, RemoteFile};
use the_store::io::Lane;
use the_store::{Cancel, Key, Store};

use super::{DatasetPlan, ObtainOptions, ObtainSummary, obtain, obtain_async};
use crate::HubError;
use crate::fetch::{ModelState, fetch};
use crate::test_support::{TestResult, in_child, serial};
use crate::testing;

/// Datasets each test obtains.
const DATASETS: usize = 2;

/// The files of dataset `index`: two demo files whose text no other dataset has, served at `/d<index>-<name>`.
fn dataset_files(index: usize) -> Vec<(String, String)> {
  ["S1.csv", "S2.csv"]
    .iter()
    .map(|name| {
      (
        (*name).to_owned(),
        format!("Dataset {index} of {name}.;1 2 3 4\nAnother {index}.;5 6\n"),
      )
    })
    .collect()
}

/// One host for the fixture model and every dataset's files.
fn host() -> Server {
  let extra: Vec<(String, String)> = (0..DATASETS)
    .flat_map(|index| {
      dataset_files(index)
        .into_iter()
        .map(move |(name, body)| (format!("d{index}-{name}"), body))
    })
    .collect();

  testing::hub_with(testing::files(), extra)
}

/// Dataset `index` as `server` publishes it, into `folder`.
fn plan(server: &Server, index: usize, folder: &std::path::Path) -> DatasetPlan {
  let remote = dataset_files(index)
    .into_iter()
    .map(|(name, body)| RemoteFile {
      url: format!("{}/d{index}-{name}", server.address()),
      bytes: Some(body.len() as u64),
      sha256: Some(sha256(body.as_bytes())),
      path: name,
    })
    .collect();

  // `Demo` is the one adapter the engine's fixtures offer; each dataset gets its own folder and files.
  let adapter: &'static Demo = Box::leak(Box::new(Demo { remote: Some(remote) }));

  DatasetPlan::new(adapter, folder.join(format!("dataset-{index}")))
}

/// Every plan of [`DATASETS`] for `server`, into `folder`.
fn plans(server: &Server, folder: &std::path::Path) -> Vec<DatasetPlan> {
  (0..DATASETS).map(|index| plan(server, index, folder)).collect()
}

/// Options that ask `server` for the models and build the datasets.
fn building(server: &Server) -> ObtainOptions {
  ObtainOptions {
    hub: testing::options(server),
    build: true,
  }
}

/// What two ways of obtaining must agree on: per dataset its files, its units' recordings and its keys; the models.
type Agreed = (
  Vec<(Vec<(String, u64)>, Vec<(String, Key)>, Option<Key>, Option<Key>)>,
  Vec<ModelState>,
);

/// [`Agreed`] of `summary`.
fn agreed(summary: &ObtainSummary) -> Agreed {
  let datasets = summary
    .datasets
    .iter()
    .map(|dataset| {
      let files = dataset
        .fetched
        .files
        .iter()
        .map(|file| (file.path.clone(), file.bytes))
        .collect();

      let (units, source, key) = dataset.built.as_ref().map_or_else(
        || (Vec::new(), None, None),
        |built| {
          let units = built
            .units
            .iter()
            .map(|unit| (unit.name.clone(), unit.recording))
            .collect();

          (units, Some(built.source_key), Some(built.key))
        },
      );

      (files, units, source, key)
    })
    .collect();

  (datasets, summary.models.clone())
}

#[test]
fn obtain_fetches_two_datasets_and_a_model() -> TestResult {
  let server = host();
  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;
  let entry = testing::entry();

  let summary = obtain(
    &store,
    plans(&server, folder.path()),
    std::slice::from_ref(&entry),
    &building(&server),
    &Cancel::new(),
  )?;

  assert_eq!(summary.datasets.len(), DATASETS);

  for dataset in &summary.datasets {
    assert_eq!(dataset.id, Demo::ID);
    assert_eq!(dataset.fetched.files.len(), 2);
    assert_eq!(dataset.built.as_ref().map(the_ingest::BuildSummary::lowered), Some(2));
  }

  assert!(summary.models[0].complete());
  assert_eq!(
    server.counts().requests,
    4 + 4,
    "four dataset files and four model files, each once"
  );

  Ok(())
}

#[test]
fn obtain_equals_the_serial_path() -> TestResult {
  let server = host();
  let entry = testing::entry();

  let together = tempfile::tempdir()?;
  let store = Store::open(together.path().join("store"))?;
  let summary = obtain(
    &store,
    plans(&server, together.path()),
    std::slice::from_ref(&entry),
    &building(&server),
    &Cancel::new(),
  )?;

  // The same datasets and model, one after another, as a caller obtained them before.
  let apart = tempfile::tempdir()?;
  let serial_store = Store::open(apart.path().join("store"))?;
  let mut datasets = Vec::new();

  for plan in plans(&server, apart.path()) {
    let options = the_ingest::Options::new(Cancel::new());
    let fetched = the_ingest::fetch(&serial_store, plan.adapter, &plan.root, &options)?;
    let built = the_ingest::build(&serial_store, plan.adapter, &plan.root, &options)?;

    datasets.push(super::DatasetObtained {
      id: plan.adapter.id(),
      fetched,
      built: Some(built),
    });
  }

  let models = fetch(&serial_store, &[&entry], &testing::options(&server), &Cancel::new())?;
  let one_by_one = ObtainSummary { datasets, models };

  assert_eq!(agreed(&summary), agreed(&one_by_one));
  assert_eq!(store.keys()?, serial_store.keys()?, "the same artifacts in both stores");

  Ok(())
}

#[test]
fn obtain_passes_refresh_to_each_dataset() {
  let folder = std::path::PathBuf::from("data");
  let adapter: &'static Demo = Box::leak(Box::new(Demo::default()));

  let plain = DatasetPlan::new(adapter, folder.clone());
  let fresh = DatasetPlan {
    refresh: true,
    jobs: Some(3),
    downloads: Some(2),
    ..DatasetPlan::new(adapter, folder)
  };

  let (plain, fresh) = (plain.options(Cancel::new()), fresh.options(Cancel::new()));

  assert!(!plain.refresh);
  assert!(fresh.refresh);
  assert_eq!((fresh.jobs, fresh.downloads), (3, 2));
  assert_eq!(plain.downloads, the_ingest::fetch::MAX_DOWNLOADS);
}

/// The child of the two one-permit tests: both forms finish, one exchange at a time, reusing their connections.
fn one_at_a_time() -> TestResult {
  for form in ["blocking", "async"] {
    let server = host();
    server.set_keep_alive(true);

    let folder = tempfile::tempdir()?;
    let store = Store::open(folder.path().join("store"))?;
    let (datasets, entry, options) = (plans(&server, folder.path()), testing::entry(), building(&server));

    let summary = if form == "blocking" {
      obtain(&store, datasets, std::slice::from_ref(&entry), &options, &Cancel::new())?
    } else {
      let cancel = Cancel::new();

      the_io::block_on(
        obtain_async(store, datasets, vec![entry], options, cancel.clone()),
        &cancel,
      )??
    };

    assert_eq!(summary.datasets.len(), DATASETS, "{form}");
    assert!(summary.models[0].complete(), "{form}");

    let counts = server.counts();

    assert_eq!(counts.most_in_flight, 1, "{form}: {counts:?}");

    // hyper hands a connection back to its pool from the connection's own task once the body ends, so on a loaded
    // machine the next request can start first and open another. Reuse is the promise, not an exact count.
    assert!(
      counts.connections < counts.requests,
      "{form}: the exchanges reused a connection: {counts:?}"
    );
  }

  Ok(())
}

#[test]
fn obtain_finishes_with_one_download_permit() -> TestResult {
  in_child(
    "obtain::tests::obtain_finishes_with_one_download_permit",
    &[("THE_DOWNLOADS", "1"), ("RAYON_NUM_THREADS", "1")],
    one_at_a_time,
  )
}

#[test]
fn obtain_finishes_on_one_rayon_thread() -> TestResult {
  in_child(
    "obtain::tests::obtain_finishes_on_one_rayon_thread",
    &[
      ("THE_DOWNLOADS", "1"),
      ("RAYON_NUM_THREADS", "1"),
      ("THE_IO_WORKERS", "1"),
      ("THE_IO_CALLS", "1"),
      ("THE_IO_THREADS", "1"),
    ],
    one_at_a_time,
  )
}

#[test]
fn obtain_overlaps_legs_by_default() -> TestResult {
  let _serial = serial();

  let server = host();
  server.set_delay(Duration::from_millis(50));

  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;
  let options = ObtainOptions {
    hub: testing::options(&server),
    build: false,
  };

  // One file per leg at a time: what overlaps is the legs.
  let datasets: Vec<DatasetPlan> = plans(&server, folder.path())
    .into_iter()
    .map(|plan| DatasetPlan {
      downloads: Some(1),
      ..plan
    })
    .collect();

  let models = [testing::entry()];
  let one_stream = ObtainOptions {
    hub: crate::fetch::HubOptions { jobs: 1, ..options.hub },
    ..options
  };

  obtain(&store, datasets, &models, &one_stream, &Cancel::new())?;

  assert!(server.counts().most_in_flight >= 2, "{:?}", server.counts());

  Ok(())
}

#[test]
fn obtain_on_a_rayon_worker_returns_wrong_thread() -> TestResult {
  let server = host();
  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;
  let (datasets, options) = (plans(&server, folder.path()), building(&server));

  let refused =
    the_store::io::pool(Lane::Leaf).install(|| obtain(&store, datasets, &[testing::entry()], &options, &Cancel::new()));

  assert!(
    matches!(
      &refused,
      Err(HubError::Ingest(IngestError::WrongThread {
        use_instead: "the_hub::obtain_async"
      }))
    ),
    "{refused:?}"
  );
  assert_eq!(server.counts().requests, 0);

  Ok(())
}

#[test]
fn obtain_on_a_the_io_worker_returns_wrong_thread() -> TestResult {
  let server = host();
  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;
  let (datasets, options) = (plans(&server, folder.path()), building(&server));
  let cancel = Cancel::new();

  let inside = async move { obtain(&store, datasets, &[testing::entry()], &options, &Cancel::new()) };
  let refused = the_io::block_on(inside, &cancel)?;

  assert!(
    matches!(
      &refused,
      Err(HubError::Ingest(IngestError::WrongThread {
        use_instead: "the_hub::obtain_async"
      }))
    ),
    "{refused:?}"
  );
  assert_eq!(server.counts().requests, 0);

  Ok(())
}

#[test]
fn obtain_async_is_send_and_static() -> TestResult {
  fn send_and_static<T: Send + 'static>(_: &T) {}

  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;
  let work = obtain_async(store, Vec::new(), Vec::new(), ObtainOptions::default(), Cancel::new());

  send_and_static(&work);

  Ok(())
}

#[test]
fn obtain_of_nothing_is_an_empty_summary() -> TestResult {
  let folder = tempfile::tempdir()?;
  let store = Store::open(folder.path().join("store"))?;

  let summary = obtain(&store, Vec::new(), &[], &ObtainOptions::default(), &Cancel::new())?;

  assert!(summary.datasets.is_empty() && summary.models.is_empty());

  Ok(())
}
