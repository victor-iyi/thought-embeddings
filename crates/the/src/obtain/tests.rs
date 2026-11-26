//! What `obtain_plan` and `obtain` promise: names resolve once, in order, and before any request.

use std::error::Error;

use the_hub::{HubError, HubOptions, ObtainOptions, Registry};
use the_ingest::IngestError;
use the_store::{Cancel, Store};

use super::{obtain_with, plan_with};

type TestResult = Result<(), Box<dyn Error>>;

/// A local port nothing listens on: a request to it fails at once, so a call that reaches the network fails loudly.
const REFUSED_ENDPOINT: &str = "http://127.0.0.1:1";

/// Options whose Hub endpoint is [`REFUSED_ENDPOINT`].
fn refused() -> ObtainOptions {
  ObtainOptions {
    hub: HubOptions {
      endpoint: Some(REFUSED_ENDPOINT.into()),
      ..HubOptions::default()
    },
    ..ObtainOptions::default()
  }
}

/// The demo workspace's registry, which names `tiny-bert`, and the scratch folder that holds it.
fn demo_registry() -> Result<(tempfile::TempDir, Registry), Box<dyn Error>> {
  let scratch = tempfile::tempdir()?;
  let demo = crate::testing::demo_workspace(scratch.path())?;
  let registry = Registry::load(&demo.root)?;

  Ok((scratch, registry))
}

#[test]
fn obtain_plan_resolves_ids_to_adapters_and_names_to_entries() -> TestResult {
  let (_scratch, registry) = demo_registry()?;
  let expected = registry.get("tiny-bert")?.clone();

  let (datasets, models) = plan_with(&["zuco1", "zuco2"], &["tiny-bert"], || Ok(registry))?;

  let ids: Vec<&str> = datasets.iter().map(|plan| plan.adapter.id().as_str()).collect();
  assert_eq!(ids, ["zuco1", "zuco2"]);

  for plan in &datasets {
    assert!(plan.root.ends_with(plan.adapter.id().as_str()), "{plan:?}");
    assert!(!plan.refresh && plan.jobs.is_none() && plan.downloads.is_none());
  }

  assert_eq!(models, [expected]);

  Ok(())
}

#[test]
fn an_unknown_dataset_id_names_the_implemented_ones() {
  let error = plan_with(&["no-such-dataset"], &[], || Err(HubError::Cancelled)).unwrap_err();

  assert!(
    matches!(error, HubError::Ingest(IngestError::UnknownDataset { .. })),
    "{error:?}"
  );

  let message = error.to_string();
  for id in the_data::IMPLEMENTED {
    assert!(message.contains(id), "{message}");
  }
}

#[test]
fn an_unknown_model_name_fails_before_any_request() -> TestResult {
  let (_scratch, registry) = demo_registry()?;
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path())?;

  let error = obtain_with(
    &store,
    &[],
    &["tiny-bert", "no-such-model"],
    || Ok(registry),
    &refused(),
    &Cancel::new(),
  )
  .unwrap_err();

  // A request first would have given a fetch error against the refused port instead.
  assert!(matches!(error, HubError::Unknown { .. }), "{error:?}");
  assert_eq!(store.status()?.artifacts, 0);

  Ok(())
}

#[test]
fn a_repeated_id_or_name_is_obtained_once() -> TestResult {
  let (_scratch, registry) = demo_registry()?;

  let (datasets, models) = plan_with(&["zuco1", "zuco2", "zuco1"], &["tiny-bert", "tiny-bert"], || {
    Ok(registry)
  })?;

  let ids: Vec<&str> = datasets.iter().map(|plan| plan.adapter.id().as_str()).collect();
  assert_eq!(ids, ["zuco1", "zuco2"]);
  assert_eq!(models.len(), 1);

  Ok(())
}

#[test]
fn obtaining_nothing_makes_no_request_and_returns_an_empty_summary() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path())?;

  // No model name, so the registry is never read.
  let summary = obtain_with(
    &store,
    &[] as &[&str],
    &[],
    || Err(HubError::Cancelled),
    &refused(),
    &Cancel::new(),
  )?;

  assert!(summary.datasets.is_empty() && summary.models.is_empty());
  assert_eq!(store.status()?.artifacts, 0);

  Ok(())
}

#[test]
fn obtain_on_a_rayon_worker_returns_wrong_thread() -> TestResult {
  let (_scratch, registry) = demo_registry()?;
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path())?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let error = pool
    .install(|| obtain_with(&store, &[], &["tiny-bert"], || Ok(registry), &refused(), &Cancel::new()))
    .unwrap_err();

  assert!(
    matches!(error, HubError::Ingest(IngestError::WrongThread { .. })),
    "{error:?}"
  );

  Ok(())
}
