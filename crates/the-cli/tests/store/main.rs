//! `the store`: every action end to end, as text and as JSON, on its success and failure paths.
//!
//! One file per group of actions (`status` with `ls`, `verify`, `pins`, `gc`, `push`); this one holds what they share.

#[path = "../common/mod.rs"]
mod common;

mod gc;
mod pins;
mod push;
mod status;
mod verify;

use std::fs;
use std::path::Path;

use common::{TestResult, text, the};
use serde_json::Value;
use the::store::{Artifact, BoxError, Determinism, Recipe, Store};

/// Publishes a one-file artifact whose recipe and content are told apart by `n`.
fn publish(store: &Store, n: u32) -> Result<Artifact, Box<dyn std::error::Error>> {
  let recipe = Recipe::new("test.cli", the::store::producer!("the-cli/test", 1)).params(&n)?;

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
    fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
    Ok(())
  })?;

  Ok(artifact)
}

/// The artifact's `manifest.json`.
fn manifest(artifact: &Artifact) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
  Ok(artifact.path("a.txt")?.with_file_name("manifest.json"))
}

/// Sets `path`'s modification time to `hours` hours ago, so garbage collection and status judge it that old.
fn age(path: &Path, hours: u64) -> Result<(), Box<dyn std::error::Error>> {
  let then = std::time::SystemTime::now() - std::time::Duration::from_hours(hours);
  fs::File::open(path)?.set_modified(then)?;

  Ok(())
}

/// Runs `the --json <args>` and parses stdout, whatever the exit status.
fn the_json(store: &Path, args: &[&str]) -> Result<(bool, Value), Box<dyn std::error::Error>> {
  let output = the(store, &[&["--json"], args].concat())?;

  let value = serde_json::from_slice(&output.stdout).map_err(|error| {
    format!(
      "{error}: stdout {:?}, stderr {:?}",
      text(&output.stdout),
      text(&output.stderr)
    )
  })?;

  Ok((output.status.success(), value))
}
