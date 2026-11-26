//! `obtain`: the one call that turns dataset ids and model names into plans and runs them on one network budget.
//!
//! Hosts do not look names up themselves: they call [`obtain_plan`] (or [`obtain`], which is that and then
//! [`the_hub::obtain()`]), so an id or a name means the same thing in every host.

use std::collections::HashSet;

use the_hub::{DatasetPlan, HubError, ModelEntry, ObtainOptions, ObtainSummary, Registry};
use the_store::{Cancel, Store};

/// The datasets and models [`obtain`] would fetch, resolved from ids and names, in the caller's order.
///
/// A repeated id or name is kept once, at its first position: two legs on one folder would race one `.part` file, and a
/// model listed twice would be fetched twice. Each plan is as [`DatasetPlan::new`] makes it (no refresh, the engine's
/// defaults); a host that needs other fields sets them on the plans and calls [`the_hub::obtain()`] itself.
///
/// The registry file is read only when `model_names` is not empty, so a call for datasets alone works where no
/// registry exists. It reads that file, so it never runs on a thread of the async runtime.
///
/// # Errors
///
/// [`HubError::Ingest`] wrapping [`the_ingest::IngestError::UnknownDataset`] for an id no adapter implements, or the
/// error of locating its source folder; [`HubError::Unknown`] for a model name the registry lacks, and the errors of
/// [`Registry::find`].
///
/// # Examples
///
/// ```
/// let (datasets, models) = the::obtain_plan(&["zuco1", "zuco2", "zuco1"], &[] as &[&str])?;
/// let ids: Vec<&str> = datasets.iter().map(|plan| plan.adapter.id().as_str()).collect();
///
/// assert_eq!(ids, ["zuco1", "zuco2"]);
/// assert!(models.is_empty());
///
/// let unknown = the::obtain_plan(&["no-such-dataset"], &[] as &[&str]).unwrap_err();
/// assert!(unknown.to_string().contains("zuco1"), "{unknown}");
/// # Ok::<(), the::hub::HubError>(())
/// ```
pub fn obtain_plan<S: AsRef<str>>(
  dataset_ids: &[S],
  model_names: &[S],
) -> Result<(Vec<DatasetPlan>, Vec<ModelEntry>), HubError> {
  plan_with(dataset_ids, model_names, Registry::find)
}

/// Fetches (and, with `options.build`, builds) the datasets `dataset_ids` and fetches the models `model_names`, in one
/// call on one network budget.
///
/// Every name is resolved before the first request, so an unknown one sends nothing. A repeated id or name is obtained
/// once. It blocks, so call it from a host's own thread, never from async code; a rayon worker is refused.
///
/// # Errors
///
/// The errors of [`obtain_plan`], before any request is made, then those of [`the_hub::obtain()`].
///
/// # Examples
///
/// ```
/// use the::hub::ObtainOptions;
/// use the::store::{Cancel, Store};
///
/// let dir = tempfile::tempdir()?;
/// let store = Store::open(dir.path())?;
///
/// let summary = the::obtain(&store, &[] as &[&str], &[] as &[&str], &ObtainOptions::default(), &Cancel::new())?;
///
/// assert!(summary.datasets.is_empty() && summary.models.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn obtain<S: AsRef<str>>(
  store: &Store,
  dataset_ids: &[S],
  model_names: &[S],
  options: &ObtainOptions,
  cancel: &Cancel,
) -> Result<ObtainSummary, HubError> {
  obtain_with(store, dataset_ids, model_names, Registry::find, options, cancel)
}

/// [`obtain`] with the registry given, so a test reads a registry of its own.
fn obtain_with<S: AsRef<str>>(
  store: &Store,
  dataset_ids: &[S],
  model_names: &[S],
  registry: impl FnOnce() -> Result<Registry, HubError>,
  options: &ObtainOptions,
  cancel: &Cancel,
) -> Result<ObtainSummary, HubError> {
  let (datasets, models) = plan_with(dataset_ids, model_names, registry)?;

  the_hub::obtain(store, datasets, &models, options, cancel)
}

/// [`obtain_plan`] with the registry given; `registry` is called only when there is a model name.
fn plan_with<S: AsRef<str>>(
  dataset_ids: &[S],
  model_names: &[S],
  registry: impl FnOnce() -> Result<Registry, HubError>,
) -> Result<(Vec<DatasetPlan>, Vec<ModelEntry>), HubError> {
  let mut datasets = Vec::new();

  for id in first_of_each(dataset_ids) {
    let adapter = the_data::adapter(id)?;

    datasets.push(DatasetPlan::new(adapter, the_ingest::source_dir(id)?));
  }

  let names = first_of_each(model_names);
  let mut models = Vec::with_capacity(names.len());

  if !names.is_empty() {
    let registry = registry()?;

    for name in names {
      models.push(registry.get(name)?.clone());
    }
  }

  Ok((datasets, models))
}

/// The distinct items of `items`, each at its first position.
fn first_of_each<S: AsRef<str>>(items: &[S]) -> Vec<&str> {
  let mut seen = HashSet::with_capacity(items.len());

  items
    .iter()
    .map(AsRef::as_ref)
    .filter(|item| seen.insert(*item))
    .collect()
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "probes", feature = "testing"))]
mod build_tests;
