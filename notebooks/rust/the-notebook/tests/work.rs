//! A Rust notebook's flow on the demo workspace, as the walkthrough calls it: plan, train a run, say where it trained,
//! evaluate it, take its strip, list the devices and read the report's scores and floors as frames.

use std::error::Error;

use the_notebook::env::Env;
use the_notebook::runs::report_rows;
use the_notebook::the::testing::demo_workspace;
use the_notebook::{Context, metrics};

type TestResult = Result<(), Box<dyn Error>>;

// One test, since the compute runtime is set up once per process and every part needs a context.
#[test]
fn a_plan_is_trained_evaluated_and_read_back_as_frames_on_the_demo_workspace() -> TestResult {
  let dir = tempfile::tempdir()?;
  let demo = demo_workspace(&dir.path().join("demo"))?;
  let book = Context::open_env(Env {
    workspace: demo.root.clone(),
    root: demo.root.clone(),
    session: None,
    tier: None,
    device: "flex".to_owned(),
    fixture: true,
    store: demo.store.clone(),
  })?;

  let plan = book.plan(demo.experiment, demo.dataset)?;
  let planned = plan.runs.first().ok_or("the demo plan holds no run")?;
  let run = book.run(planned)?;
  let trained_on = book.trained_on(&run)?;

  assert_eq!(
    trained_on,
    book.device(),
    "the run's own record names this session's device"
  );

  let report = book.evaluate(&run)?;
  let status = book.status_of(&run)?;

  assert!(
    status.to_string().contains(&format!("device {trained_on}")),
    "the strip names the device the run trained on: {status}"
  );
  assert!(status.fixture(), "a demo run's strip carries the fixture mark");

  let devices = book.devices()?;
  let ids = devices.column("id")?.str()?;

  assert!(
    (0..ids.len()).any(|row| ids.get(row) == Some(book.device())),
    "the context's own device is listed"
  );

  let rows = report_rows(&report, &book.label(&run, &planned.spec));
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
