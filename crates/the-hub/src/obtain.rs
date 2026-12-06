//! `obtain`: datasets (fetched, and built if asked) and models in one call, on one network budget.
//!
//! Each dataset and the models together are one leg; the legs run side by side. No leg takes a network permit of its
//! own: the client and the download engine take one per exchange, so every leg shares the process's budget.

use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use the_ingest::{Adapter, BuildSummary, FetchSummary, Options, fetch_and_build, fetch_async};
use the_io::OnDrop;
use the_store::{Cancel, Store};

use crate::HubError;
use crate::error::TASK_PANICKED;
use crate::fetch::{HubOptions, ModelState, fetch_core};
use crate::source::ModelEntry;

/// The async form a refused blocking `obtain` names.
const OBTAIN_ASYNC: &str = "the_hub::obtain_async";

/// One dataset to obtain: its adapter, its source folder, and how its fetch and build run.
#[derive(Clone)]
pub struct DatasetPlan {
  /// The dataset's adapter.
  pub adapter: &'static dyn Adapter,
  /// The folder its source files go to (`the_ingest::source_dir` of its id, say).
  pub root: PathBuf,
  /// Units built at once; `None` for the engine's default.
  pub jobs: Option<usize>,
  /// Files downloaded at once; `None` for the engine's default.
  pub downloads: Option<usize>,
  /// Lists the remote again even when the pinned source index covers every file.
  pub refresh: bool,
}

impl fmt::Debug for DatasetPlan {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("DatasetPlan")
      .field("adapter", &self.adapter.id())
      .field("root", &self.root)
      .field("jobs", &self.jobs)
      .field("downloads", &self.downloads)
      .field("refresh", &self.refresh)
      .finish()
  }
}

impl DatasetPlan {
  /// The dataset of `adapter` into `root`, with the engine's defaults and no refresh.
  #[must_use]
  pub fn new(adapter: &'static dyn Adapter, root: PathBuf) -> Self {
    Self {
      adapter,
      root,
      jobs: None,
      downloads: None,
      refresh: false,
    }
  }

  /// The engine's options for this dataset's leg, stopped by `cancel`.
  fn options(&self, cancel: Cancel) -> Options {
    Options::new(cancel)
      .with_jobs(self.jobs)
      .with_downloads(self.downloads)
      .with_refresh(self.refresh)
  }
}

/// How an `obtain` runs: how the Hub is reached, and whether each dataset is built once fetched.
#[derive(Clone, Debug, Default)]
pub struct ObtainOptions {
  /// The Hub's endpoint, token and streams, for the models.
  pub hub: HubOptions,
  /// Builds each dataset as its files land, beside its fetch.
  pub build: bool,
}

/// What an `obtain` did: each dataset, in the order given, and the models' states.
#[derive(Debug)]
pub struct ObtainSummary {
  /// Each dataset, in the order of the plans.
  pub datasets: Vec<DatasetObtained>,
  /// Each model's state after its fetch, in the order given.
  pub models: Vec<ModelState>,
}

/// What one dataset's leg did.
#[derive(Debug)]
pub struct DatasetObtained {
  /// The dataset's id.
  pub id: &'static str,
  /// Its fetch.
  pub fetched: FetchSummary,
  /// Its build, when [`ObtainOptions::build`] asked for one.
  pub built: Option<BuildSummary>,
}

/// What one leg gave.
enum Leg {
  /// A dataset.
  Dataset(Box<DatasetObtained>),
  /// The models.
  Models(Vec<ModelState>),
}

/// One leg's future.
type LegFuture<'a> = Pin<Box<dyn Future<Output = Result<Leg, HubError>> + Send + 'a>>;

/// Obtains `datasets` and `models` in one call: each dataset fetched (and built, with [`ObtainOptions::build`]) and
/// the models fetched, all side by side on the process's network budget.
///
/// It waits for the async runtime, so a thread of that runtime or of a rayon pool is refused; [`obtain_async`] is the
/// form to use there.
///
/// # Errors
///
/// The error of the lowest leg that failed (the datasets in order, then the models), which cancels the legs after
/// it; [`HubError::Ingest`] for a dataset's fetch or build and for a thread that must not wait
/// ([`the_ingest::IngestError::WrongThread`]); the models' errors as `fetch` gives them; [`HubError::Cancelled`] once
/// `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store};
///
/// let entry = the_hub::testing::entry();
/// let server = the_hub::testing::hub(the_hub::testing::files());
/// let options = the_hub::ObtainOptions { hub: the_hub::testing::options(&server), build: false };
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// let summary = the_hub::obtain(&store, Vec::new(), &[entry], &options, &Cancel::new())?;
///
/// assert!(summary.datasets.is_empty() && summary.models[0].complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn obtain(
  store: &Store,
  datasets: Vec<DatasetPlan>,
  models: &[ModelEntry],
  options: &ObtainOptions,
  cancel: &Cancel,
) -> Result<ObtainSummary, HubError> {
  let work = obtain_core(
    store.clone(),
    datasets,
    models.to_vec(),
    options.clone(),
    cancel.clone(),
  );

  the_io::block_on(work, cancel).map_err(|error| HubError::from(error.instead(OBTAIN_ASYNC)))?
}

/// [`obtain`] awaited: the legs run as a task of the async runtime, and this future waits for it.
///
/// It returns as soon as `cancel` fires or the future is dropped (which cancels the task).
///
/// # Errors
///
/// As [`obtain`], but never a refusal of the thread.
pub async fn obtain_async(
  store: Store,
  datasets: Vec<DatasetPlan>,
  models: Vec<ModelEntry>,
  options: ObtainOptions,
  cancel: Cancel,
) -> Result<ObtainSummary, HubError> {
  the_io::spawned(&cancel, OnDrop::RunOn, TASK_PANICKED, HubError::from, move |child| {
    obtain_core(store, datasets, models, options, child)
  })
  .await
}

/// The legs side by side, collected in order.
async fn obtain_core(
  store: Store,
  datasets: Vec<DatasetPlan>,
  models: Vec<ModelEntry>,
  options: ObtainOptions,
  cancel: Cancel,
) -> Result<ObtainSummary, HubError> {
  let legs = datasets.len() + usize::from(!models.is_empty());

  // `ordered` takes a limit of at least one; with no leg there is nothing to wait for.
  let Some(limit) = NonZeroUsize::new(legs) else {
    return Ok(ObtainSummary {
      datasets: Vec::new(),
      models: Vec::new(),
    });
  };

  let models: Arc<[ModelEntry]> = models.into();
  let (store, datasets, models, options) = (&store, &datasets, &models, &options);

  let each = |index: usize, child: Cancel| -> LegFuture<'_> {
    match datasets.get(index) {
      Some(plan) => Box::pin(dataset_leg(store.clone(), plan.clone(), options.build, child)),
      None => Box::pin(async move {
        let states = fetch_core(store.clone(), Arc::clone(models), None, options.hub.clone(), child).await?;

        Ok(Leg::Models(states))
      }),
    }
  };

  let mut summary = ObtainSummary {
    datasets: Vec::with_capacity(datasets.len()),
    models: Vec::new(),
  };

  for leg in the_io::ordered(legs, limit, cancel, each).await? {
    match leg {
      Leg::Dataset(dataset) => summary.datasets.push(*dataset),
      Leg::Models(states) => summary.models = states,
    }
  }

  Ok(summary)
}

/// One dataset's leg: its fetch, and its build beside it when `and_build`.
async fn dataset_leg(store: Store, plan: DatasetPlan, and_build: bool, cancel: Cancel) -> Result<Leg, HubError> {
  let id = plan.adapter.id();
  let options = plan.options(cancel);

  let (fetched, built) = if and_build {
    let (fetched, built) = fetch_and_build(store, plan.adapter, plan.root, options, None).await?;

    (fetched, Some(built))
  } else {
    (fetch_async(store, plan.adapter, plan.root, options).await?, None)
  };

  Ok(Leg::Dataset(Box::new(DatasetObtained { id, fetched, built })))
}

#[cfg(test)]
mod tests;
