//! The one run `the train run` names, as the command line spells it: the flag combinations that do not make sense,
//! the `--set` text, and the protocol a recipe file runs under. The spec itself is the library's.

use std::path::Path;

use color_eyre::eyre::{Result, WrapErr as _, bail, ensure, eyre};
use serde_json::Value;
use the::store::Store;
use the::train::{Catalog, Recipe, RunSpec};

/// What the command line asks of one run.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
  /// The catalogue experiment; `None` with a recipe file.
  pub experiment: Option<&'a str>,
  /// The arm [default: the experiment's first].
  pub arm: Option<&'a str>,
  /// The recipe file, run as scratch.
  pub recipe: Option<&'a Path>,
  /// Whether `--scratch` was given.
  pub scratch: bool,
  /// The dataset.
  pub dataset: &'a str,
  /// The held-out subject.
  pub held_out: &'a str,
  /// The seed [default: the experiment's first, or 0 for a scratch run].
  pub seed: Option<u64>,
  /// The protocol, when the catalogue has several.
  pub protocol: Option<&'a str>,
  /// A scratch run's tasks [default: every task of the dataset].
  pub tasks: Option<&'a [String]>,
  /// The `PATH=VALUE` changes.
  pub sets: &'a [String],
}

/// The spec of the run `wanted` names, its inputs looked up in `store`, with every `--set` applied.
///
/// # Errors
///
/// A catalogue name with `--scratch`, a recipe file without it, a recipe file that does not read, a `--set` that is
/// not `PATH=VALUE`, and the library's errors for the rest (a `--set` outside `exec` on a catalogue run, a held-out
/// subject with no fold, an unknown experiment, arm or protocol).
pub fn spec(store: &Store, wanted: &Wanted<'_>) -> Result<RunSpec> {
  let catalog = Catalog::find()?;

  let mut spec = match (wanted.experiment, wanted.recipe) {
    (Some(experiment), None) => catalogued(store, &catalog, experiment, wanted)?,
    (None, Some(file)) => scratch(store, &catalog, file, wanted)?,
    _ => bail!("name a catalogue experiment, or a recipe file with --recipe FILE --scratch"),
  };

  // A scratch run took its sets while its recipe was read; a catalogue run takes them here, where the library refuses
  // any path that would move a key.
  if wanted.recipe.is_none() {
    for set in wanted.sets {
      let (path, value) = parse_set(set)?;
      spec = spec.with_set(path, value)?;
    }
  }

  Ok(spec)
}

/// An arm of a catalogue experiment on one fold and seed.
///
/// # Errors
///
/// As [`spec`].
fn catalogued(store: &Store, catalog: &Catalog, experiment: &str, wanted: &Wanted<'_>) -> Result<RunSpec> {
  ensure!(
    !wanted.scratch,
    "{experiment} is in the catalogue, so it is not scratch: drop --scratch, or run a recipe file with --recipe"
  );
  ensure!(
    wanted.tasks.is_none(),
    "a catalogue experiment names its own tasks: --tasks is for a scratch run"
  );

  Ok(catalog.spec(
    store,
    experiment,
    wanted.arm,
    wanted.dataset,
    wanted.held_out,
    wanted.seed,
    wanted.protocol,
  )?)
}

/// A recipe file on one fold of the catalogue's protocol, marked scratch.
///
/// # Errors
///
/// As [`spec`].
fn scratch(store: &Store, catalog: &Catalog, file: &Path, wanted: &Wanted<'_>) -> Result<RunSpec> {
  ensure!(
    wanted.scratch,
    "a recipe file is not in the catalogue: it runs only with --scratch, and every number from it is marked scratch"
  );
  ensure!(wanted.arm.is_none(), "a recipe file has no arms: vary it with --set");

  let text = std::fs::read_to_string(file).wrap_err_with(|| format!("cannot read {}", file.display()))?;
  let mut recipe = Recipe::parse(&text).wrap_err_with(|| format!("the recipe {}", file.display()))?;

  // The sets change the recipe before the folds are split, since a path such as `view.window` moves the split.
  for set in wanted.sets {
    let (path, value) = parse_set(set)?;
    recipe = recipe.with(path, value)?;
  }

  let protocol = catalog
    .choose_protocol(wanted.protocol)
    .wrap_err("a recipe file runs under one protocol of the catalogue: --protocol NAME chooses it")?;

  Ok(RunSpec::scratch(
    store,
    recipe,
    protocol,
    wanted.dataset,
    wanted.tasks,
    wanted.held_out,
    wanted.seed.unwrap_or(0),
  )?)
}

/// `PATH=VALUE` as a dotted path and a JSON value; a value that is not JSON is a string (`exec.feed=resident`).
///
/// # Errors
///
/// A change with no `=` or an empty path.
pub fn parse_set(text: &str) -> Result<(&str, Value)> {
  let (path, value) = text
    .split_once('=')
    .ok_or_else(|| eyre!("--set {text}: write PATH=VALUE, as `budget.epochs=40`"))?;
  ensure!(!path.is_empty(), "--set {text}: the path is empty");

  let value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()));

  Ok((path, value))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_set_value_is_json_when_it_reads_as_json_and_a_string_otherwise() -> Result<()> {
    assert_eq!(parse_set("budget.epochs=40")?, ("budget.epochs", serde_json::json!(40)));
    assert_eq!(
      parse_set("exec.feed=resident")?,
      ("exec.feed", serde_json::json!("resident"))
    );
    assert_eq!(
      parse_set(r#"view.window={"onset_ms":[0,100]}"#)?,
      ("view.window", serde_json::json!({ "onset_ms": [0, 100] }))
    );
    assert!(parse_set("budget.epochs").is_err());
    assert!(parse_set("=3").is_err());

    Ok(())
  }
}
