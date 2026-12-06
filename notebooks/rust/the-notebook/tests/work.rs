//! A Rust notebook's flow on the demo workspace, with the calls the walkthrough makes: open the store, catalogue and
//! device, plan, train a run, read where it trained, evaluate it, ask for the run again, then show the plan, the
//! devices and the report's scores and floors as frames.

use std::error::Error;

use the_notebook::report::RunLabel;
use the_notebook::runs::report_rows;
use the_notebook::the::compute::{Compute, ComputeError, Settings};
use the_notebook::the::hub::Registry;
use the_notebook::the::store::{Area, Cancel, Store};
use the_notebook::the::testing::demo_workspace;
use the_notebook::the::text::Provider;
use the_notebook::the::train::{self, Catalog, Outcome, PlanOptions};
use the_notebook::{Status, devices, metrics, plans};

type TestResult = Result<(), Box<dyn Error>>;

// One test, since the compute runtime is set up once per process (`Compute::resolve` does it).
#[test]
fn a_plan_is_trained_evaluated_and_read_back_as_frames_on_the_demo_workspace() -> TestResult {
  let dir = tempfile::tempdir()?;
  let demo = demo_workspace(&dir.path().join("demo"))?;
  let store = Store::open(&demo.store)?;
  let catalog = Catalog::load(&demo.root)?;
  let settings = Settings::in_dir(store.local(Area::Compute)?);
  let compute = Compute::resolve(Some("flex".parse()?), &settings)?;

  // The device cell answers a backend the kernel lacks with the set-up line; it matches on this error.
  if !cfg!(feature = "cuda") {
    assert!(
      matches!(
        Compute::resolve(Some("cuda".parse()?), &settings),
        Err(ComputeError::NotCompiled { feature: "cuda", .. })
      ),
      "a backend this build lacks is `NotCompiled`, naming its feature"
    );
  }
  let provider = Provider::new(Registry::load(&demo.root)?).with_compute(compute.clone());
  let cancel = Cancel::new();

  let plan = train::plan(
    &store,
    &catalog,
    demo.experiment,
    demo.dataset,
    &PlanOptions::default(),
    &provider,
    &cancel,
  )?;
  let planned = plan.runs.first().ok_or("the demo plan holds no run")?;
  let probe = Some(the_notebook::the::dash::probe::system());
  let outcome = train::run(
    &store,
    &planned.spec,
    &compute,
    &planned.spec.recipe.exec,
    &provider,
    probe,
    &cancel,
  )?;
  let Outcome::Finished(run) = outcome else {
    return Err("the first run of a fresh store trains".into());
  };
  let summary = the_notebook::the::runs::list::summary(&store, &run.key())?.ok_or("the run has no summary")?;
  let device = compute.identity().id.to_string();

  assert_eq!(
    summary.device, device,
    "the run's own record names the device it trained on"
  );

  let report = train::evaluate(&store, &run, &compute, &cancel)?;
  let status = Status::new(Some(&summary.device), true).report(&report);

  assert!(
    status.to_string().contains(&format!("device {device}")),
    "the strip names the device the run trained on: {status}"
  );
  assert!(status.fixture(), "a demo run's strip carries the fixture mark");

  let listed = devices::devices(&settings)?;
  let ids = listed.column("id")?.str()?;

  assert!(
    (0..ids.len()).any(|row| ids.get(row) == Some(device.as_str())),
    "the device the run trained on is listed"
  );

  let again = train::run(
    &store,
    &planned.spec,
    &compute,
    &planned.spec.recipe.exec,
    &provider,
    None,
    &cancel,
  )?;

  assert!(matches!(again, Outcome::Hit(_)), "the same run asked again is a hit");

  let frame = plans::frame(&store, &plan)?;
  let finished = frame.column("finished")?.bool()?;

  assert_eq!(frame.height(), plan.runs.len(), "one row per planned run");
  assert_eq!(finished.get(0), Some(true), "the trained run reads finished");

  let rows = report_rows(&report, &RunLabel::new(&run.key(), &planned.spec, true));
  let scores = rows.scores()?;
  let floors = rows.floors()?;
  let names = scores.column("metric")?.str()?;

  assert!(scores.height() > 0);
  assert_eq!(
    scores.column("chance")?.null_count(),
    0,
    "every score row carries its chance level"
  );
  assert!(
    (0..names.len()).all(|row| names.get(row).is_some_and(|name| metrics::ALL.contains(&name))),
    "every metric of the frame is one of the constants the figures take"
  );
  assert!(floors.height() > 0, "the scores' floors are compared row by row");

  Ok(())
}
