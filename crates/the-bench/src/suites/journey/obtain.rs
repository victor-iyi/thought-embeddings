//! `journey/obtain-2ds-3models`: two datasets and three models in one `obtain` call, and the same done one after
//! another as `journey/obtain-2ds-3models/old-path`.

use the::hub::fetch as fetch_models;
use the::hub::testing::{hub, options};
use the::hub::{DatasetPlan, ObtainOptions, obtain};
use the::ingest::testing::{Demo, Server};
use the::ingest::{Options, RemoteFile, build, fetch};
use the::store::Cancel;

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Datasets the journey obtains.
pub(super) const DATASETS: usize = 2;

/// Files of each dataset.
pub(super) const FILES: usize = 4;

/// Models the journey fetches.
pub(super) const MODELS: usize = 3;

/// The files and host of dataset number `index`: small demo files whose text differs from every other dataset's.
pub(super) fn dataset(index: usize) -> Result<(Server, Demo), BenchError> {
  let bodies: Vec<(String, String)> = (0..FILES)
    .map(|file| {
      (
        format!("S{file:02}.csv"),
        format!("Dataset {index} sentence {file}.;1 2 3 4\nDataset {index} other {file}.;5 6 7\n"),
      )
    })
    .collect();

  let server = Server::files(bodies.clone()).map_err(BenchError::other)?;
  server.set_log(false);

  let remote = bodies
    .iter()
    .map(|(name, body)| RemoteFile {
      path: name.clone(),
      url: format!("{}/{name}", server.address()),
      bytes: Some(body.len() as u64),
      sha256: Some(the::ingest::testing::sha256(body.as_bytes())),
    })
    .collect();

  Ok((server, Demo { remote: Some(remote) }))
}

/// The benchmarks `journey/obtain-2ds-3models` (one `obtain` call) and `journey/obtain-2ds-3models/old-path` (the
/// same steps in series).
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a download, a build or a model fetch fails, or the two paths leave different keys.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("journey/obtain-2ds-3models", |b| {
    let (datasets, models, server, counted) = journey()?;
    let hub_options = ObtainOptions {
      hub: options(&server),
      build: true,
    };
    let adapters: Vec<&'static Demo> = datasets
      .iter()
      .map(|(_, demo)| &*Box::leak(Box::new(demo.clone())))
      .collect();
    let entries: Vec<the::hub::ModelEntry> = models.iter().map(|(entry, _)| entry.clone()).collect();
    let scratch = b.scratch();

    // Both paths leave the same artifacts: checked once, before anything is timed.
    let (one, other) = (scratch.store()?, scratch.store()?);
    let (here, there) = (scratch.dir()?, scratch.dir()?);

    obtain_all(&one, &adapters, here.path(), &entries, &hub_options)?;
    old_path(&other, &datasets, there.path(), &models, &options(&server))?;
    check(
      one.keys()? == other.keys()?,
      "obtain and the old path leave the same store keys",
    )?;

    b.throughput_items((DATASETS + MODELS) as u64);
    b.ops("connections", move || {
      counted.iter().map(|server| server.counts().connections).sum()
    });

    b.try_iter_with_setup(
      || Ok((scratch.store()?, scratch.dir()?)),
      |(store, folder)| {
        obtain_all(&store, &adapters, folder.path(), &entries, &hub_options)?;

        Ok((store, folder))
      },
    )
  })?;

  suite.bench("journey/obtain-2ds-3models/old-path", |b| {
    let (datasets, models, server, counted) = journey()?;
    let hub_options = options(&server);
    let scratch = b.scratch();

    b.throughput_items((DATASETS + MODELS) as u64);

    // Connections to every host the journey visits, summed.
    b.ops("connections", move || {
      counted.iter().map(|server| server.counts().connections).sum()
    });

    b.try_iter_with_setup(
      || Ok((scratch.store()?, scratch.dir()?)),
      |(store, folder)| {
        old_path(&store, &datasets, folder.path(), &models, &hub_options)?;

        Ok((store, folder))
      },
    )
  })
}

/// A model of the journey: its entry, and each of its files' name and bytes as the Hub serves them.
type Model = (the::hub::ModelEntry, Vec<(String, Vec<u8>)>);

/// The hosts of the journey: each dataset with its server, the models, the Hub's server, and every server to count.
type Journey = (Vec<(Server, Demo)>, Vec<Model>, Server, Vec<Server>);

/// The datasets, the models and their hosts.
///
/// # Errors
///
/// [`BenchError::Other`] when a host cannot start.
fn journey() -> Result<Journey, BenchError> {
  let datasets: Vec<(Server, Demo)> = (0..DATASETS).map(dataset).collect::<Result<_, _>>()?;
  let models: Vec<_> = (0..MODELS).map(the_hub_model).collect();
  let server = hub(models.iter().flat_map(|(_, bodies)| bodies.clone()));

  let counted: Vec<Server> = datasets
    .iter()
    .map(|(server, _)| server.clone())
    .chain(std::iter::once(server.clone()))
    .collect();

  Ok((datasets, models, server, counted))
}

/// The one call: every dataset fetched and built, and every model fetched, side by side.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the call fails or leaves something out.
fn obtain_all(
  store: &the::store::Store,
  adapters: &[&'static Demo],
  folder: &std::path::Path,
  entries: &[the::hub::ModelEntry],
  options: &ObtainOptions,
) -> Result<(), BenchError> {
  let plans = adapters
    .iter()
    .enumerate()
    .map(|(index, adapter)| DatasetPlan::new(*adapter, folder.join(format!("dataset-{index}"))))
    .collect();

  let summary = obtain(store, plans, entries, options, &Cancel::new()).map_err(BenchError::other)?;

  check(
    summary.datasets.iter().all(|dataset| {
      dataset.fetched.files.len() == FILES && dataset.built.as_ref().is_some_and(|built| built.units.len() == FILES)
    }),
    "every dataset is obtained",
  )?;
  check(
    summary.models.iter().all(the::hub::ModelState::complete),
    "every model is in the store",
  )
}

/// The steps one after another: each dataset fetched then built, then the models fetched.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a step fails or leaves something out.
fn old_path(
  store: &the::store::Store,
  datasets: &[(Server, Demo)],
  folder: &std::path::Path,
  models: &[Model],
  hub_options: &the::hub::HubOptions,
) -> Result<(), BenchError> {
  for (index, (_, demo)) in datasets.iter().enumerate() {
    let root = folder.join(format!("dataset-{index}"));
    let options = Options::new(Cancel::new());

    let fetched = fetch(store, demo, &root, &options)?;
    let built = build(store, demo, &root, &options)?;

    check(
      fetched.files.len() == FILES && built.units.len() == FILES,
      "the dataset is obtained",
    )?;
  }

  let entries: Vec<_> = models.iter().map(|(entry, _)| entry).collect();
  let states = fetch_models(store, &entries, hub_options, &Cancel::new()).map_err(BenchError::other)?;

  check(
    states.iter().all(the::hub::ModelState::complete),
    "every model is in the store",
  )
}

/// Model number `index` and the files of it the Hub serves.
fn the_hub_model(index: usize) -> (the::hub::ModelEntry, Vec<(String, Vec<u8>)>) {
  let bodies: Vec<(String, Vec<u8>)> = the::hub::testing::files()
    .into_iter()
    .map(|(path, mut bytes)| {
      if !path.ends_with(".safetensors") {
        bytes.extend(std::iter::repeat_n(b' ', index));
      }

      (format!("j{index}/{path}"), bytes)
    })
    .collect();

  let mut model = the::hub::testing::entry();

  model.name = format!("tiny-encoder-j{index}");

  model.source.files = bodies
    .iter()
    .map(|(path, bytes)| the::hub::source::SourceFile {
      path: path.clone(),
      bytes: bytes.len() as u64,
      sha256: the::ingest::testing::sha256(bytes).parse().ok(),
    })
    .collect();

  (model, bodies)
}
