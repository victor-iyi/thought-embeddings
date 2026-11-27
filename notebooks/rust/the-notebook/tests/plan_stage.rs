//! A plan stage is `computed` the first time a plan is made on a store and `hit` the second, in the session's marks.

use std::error::Error;
use std::path::Path;

use the_notebook::Context;
use the_notebook::env::Env;
use the_notebook::stages::STAGES_FILE;
use the_notebook::the::testing::demo_workspace;

/// The outcomes of the stop lines of `session`'s stages called `name`, in order.
fn outcomes(session: &Path, name: &str) -> Result<Vec<String>, Box<dyn Error>> {
  let text = std::fs::read_to_string(session.join(STAGES_FILE))?;
  let mut said = Vec::new();

  for line in text.lines() {
    let mark: serde_json::Value = serde_json::from_str(line)?;

    if mark["event"] == "stop" && mark["name"] == name {
      said.push(mark["outcome"].as_str().unwrap_or("none").to_owned());
    }
  }

  Ok(said)
}

#[test]
fn the_first_plan_on_a_store_is_computed_and_the_same_plan_again_is_a_hit() -> Result<(), Box<dyn Error>> {
  let dir = tempfile::tempdir()?;
  let demo = demo_workspace(&dir.path().join("demo"))?;
  let session = dir.path().join("session");
  std::fs::create_dir_all(&session)?;

  let book = Context::open_env(Env {
    workspace: demo.root.clone(),
    root: demo.root.clone(),
    session: Some(session.clone()),
    tier: None,
    device: "flex".to_owned(),
    fixture: true,
    store: demo.store.clone(),
  })?;

  let first = book.plan(demo.experiment, demo.dataset)?;
  let again = book.plan(demo.experiment, demo.dataset)?;

  assert_eq!(first.key, again.key);
  assert_eq!(
    outcomes(&session, "plan")?,
    ["computed", "hit"],
    "the first plan here is billed, the same plan again is a hit"
  );

  Ok(())
}
