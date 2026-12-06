//! Test helpers: [`Counter`] and [`Bandit`], two programs that use no tensor, so every pause, crash and resume test
//! of the lifecycle runs without a device; [`HashedText`], text targets with no model; [`identity`], a run's
//! identity for either program; [`scratch_spec`], a scratch contrastive run on a synthetic dataset;
//! [`demo_plan_options`], the demo experiment's plan options; [`demo_catalogue`], [`workspace`] and [`demo_stores`],
//! the demo catalogue's folder, the workspace and the catalogue's datasets; [`test_compute`] and [`flex_compute`],
//! the tests' devices; [`pause_once_at`], a hook that pauses a run once and resumes it; [`word_recipe`] and
//! [`windowed_recipe`], the recipes of fixated words for the encoder and the windowed model; [`with_lag`], a lag
//! for the contrastive programs a test builds; and [`read_probe`], what a device read does when it is issued early.

mod bandit;
mod counter;
mod pause;
mod read_probe;
mod scratch;
mod text;
mod windowed;

use std::cell::Cell;
use std::collections::BTreeMap;

use serde_json::json;
use serde_json::value::RawValue;
use the_runs::AttemptId;
use the_runs::artifacts::{CURSOR, publish_inputs, read_json, run_recipe};
use the_runs::event::{Fold, Host, Open, SCHEMA};
use the_store::{Artifact, Key, Store};

pub use bandit::Bandit;
pub use counter::Counter;
pub use pause::{PauseAnswers, pause_once_at};
pub use read_probe::{ReadProbe, read_probe};
pub use scratch::{
  DEMO_RECIPE, DEMO_TRIALS_RECIPE, demo_catalogue, demo_plan_options, demo_stores, flex_compute, loso, loso_stimulus,
  scratch_spec, scratch_spec_under, test_compute, workspace,
};
pub use text::{HASHED_DIM, HashedText};
pub use windowed::{WINDOWED_WINDOW, windowed_recipe, word_recipe};

thread_local! {
  /// The lag every contrastive program built on this thread uses, when a test set one.
  static LAG: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Runs `run` with every contrastive program built on this thread using `lag` (updates its lagged drains leave
/// queued), whatever its backend's lag; the lag before is put back after, even when `run` panics.
pub fn with_lag<T>(lag: usize, run: impl FnOnce() -> T) -> T {
  /// Puts the lag before back when dropped.
  struct Restore(Option<usize>);

  impl Drop for Restore {
    fn drop(&mut self) {
      LAG.set(self.0);
    }
  }

  let _restore = Restore(LAG.replace(Some(lag)));

  run()
}

/// The lag a test set on this thread, if any.
pub(crate) fn lag_override() -> Option<usize> {
  LAG.get()
}

/// The numerics epoch test runs are keyed under.
pub use the_runs::testing::EPOCH;

use crate::error::TrainError;
use crate::lifecycle::{LifecycleError, RunIdentity, Scored, SelectionRule, Unit};

/// The identity of a test run called `name` of a program counting in `unit`, with `rule`: its bill (empty) is
/// published in `store`, and its key is a function of `name` alone.
///
/// # Errors
///
/// The store's errors.
pub fn identity(store: &Store, name: &str, unit: Unit, rule: SelectionRule) -> Result<RunIdentity, TrainError> {
  let (bill, _) = publish_inputs(&store.without_tier(), &[])?;
  let recipe = run_recipe(&json!({ "program": name, "experiment": "lifecycle" }), &[], EPOCH)?;
  let key = recipe.key();

  let open = Open {
    schema: SCHEMA.to_owned(),
    run: key,
    attempt: 0,
    id: AttemptId::from_bytes([0; 8]),
    name: format!("lifecycle/{name}/synthetic/none/S00/s0"),
    experiment: "lifecycle".to_owned(),
    arm: name.to_owned(),
    scratch: true,
    dataset: "synthetic".to_owned(),
    tasks: vec!["synthetic".to_owned()],
    protocol: "none".to_owned(),
    seed: 0,
    fold: Fold {
      held_out: vec!["S00".to_owned()],
      validation: vec!["S01".to_owned()],
      train: vec!["S02".to_owned()],
    },
    recipe: json!({ "program": name }),
    exec: json!({}),
    inputs: bill.manifest.key,
    unit: unit.name().to_owned(),
    total: None,
    build: json!({ "numerics": EPOCH }),
    host: Host {
      name: the_runs::live::host_name().to_owned(),
      os: std::env::consts::OS.to_owned(),
      cores: 1,
      memory_bytes: 0,
    },
    device: json!({ "id": "none:0", "backend": "none" }),
    numerics: json!({}),
    text: json!({}),
    refused: BTreeMap::new(),
    pid: 0,
  };

  let card = json!({
    "name": open.name,
    "experiment": open.experiment,
    "arm": open.arm,
    "dataset": open.dataset,
    "scratch": true,
    "seed": 0,
    "fold": open.fold,
    "build": open.build,
    "device": open.device,
  });

  Ok(RunIdentity {
    recipe,
    bill: bill.manifest.key,
    open,
    card,
    epoch: EPOCH,
    selection: rule,
  })
}

/// A score of the committed Verdict scorecard under `label`, with `value` as its selection value.
///
/// # Errors
///
/// [`the_runs::RunsError::Card`] if the committed card does not read as JSON.
pub(crate) fn fixture_card(label: &str, value: f64) -> Result<Scored, TrainError> {
  let card = RawValue::from_string(the_runs::testing::card().to_owned())
    .map_err(|error| the_runs::RunsError::Card(error.to_string()))?;

  Ok(Scored {
    label: label.to_owned(),
    key: the_runs::testing::scorecard(),
    card,
    value,
  })
}

/// The bytes of `state`'s file `name`.
///
/// # Errors
///
/// The store's error for a name no artifact file may have, and [`the_runs::RunsError::Io`] if it cannot be read.
pub(crate) fn read_file(state: &Artifact, name: &str) -> Result<Vec<u8>, TrainError> {
  let path = state.path(name)?;

  std::fs::read(&path).map_err(|source| the_runs::RunsError::Io { path, source }.into())
}

/// The little-endian integer `bytes` holds.
///
/// # Errors
///
/// [`LifecycleError::Unreadable`] when they are not 8 bytes.
pub(crate) fn u64_of(bytes: &[u8], key: Key) -> Result<u64, TrainError> {
  let bytes: [u8; 8] = bytes.try_into().map_err(|_| LifecycleError::Unreadable {
    key,
    reason: format!("{} bytes where an integer takes 8", bytes.len()),
  })?;

  Ok(u64::from_le_bytes(bytes))
}

/// The units done a state's cursor says.
///
/// # Errors
///
/// [`LifecycleError::Unreadable`] when the cursor has no `done`, and the errors of reading it.
pub(crate) fn read_cursor_done(state: &Artifact) -> Result<u64, TrainError> {
  let cursor: serde_json::Value = read_json(state, CURSOR)?;

  cursor.get("done").and_then(serde_json::Value::as_u64).ok_or_else(|| {
    LifecycleError::Unreadable {
      key: state.manifest.key,
      reason: "the cursor holds no `done`".to_owned(),
    }
    .into()
  })
}
