//! The kinds, versions and recipes of everything a run publishes.
//!
//! What is expensive and not bit-reproducible (states, segments, the record, embeddings, the report) is keyed by the
//! numerics epoch the caller trained under ([`run_producer`]); the bill of inputs is cheap and exact, and keyed by
//! this crate's closure.

use serde::{Deserialize, Serialize};
use the_store::{Key, Producer, Recipe, StoreError, producer};

use crate::AttemptId;

/// The version of the record's producer.
pub const RUN_VERSION: u32 = 1;
/// The version of a state's producer.
pub const STATE_VERSION: u32 = 1;
/// The version of a segment's producer.
pub const SEGMENT_VERSION: u32 = 1;
/// The version of the bill's producer.
pub const INPUTS_VERSION: u32 = 1;
/// The version of the held-out embeddings' producer.
pub const EMBEDDINGS_VERSION: u32 = 1;
// 2: a report's gaze floors read each fixation's own duration and its word's fixations; a report of 1 read the
// epoch's length, which a fixed window makes one value for every reading.
/// The version of the report's producer.
pub const REPORT_VERSION: u32 = 2;

/// The record's kind.
pub const RUN_KIND: &str = "train.run";
/// A state's kind.
pub const STATE_KIND: &str = "train.state";
/// A segment's kind.
pub const SEGMENT_KIND: &str = "train.segment";
/// The bill's kind.
pub const INPUTS_KIND: &str = "train.inputs";
/// The held-out embeddings' kind.
pub const EMBEDDINGS_KIND: &str = "train.embeddings";
/// The report's kind.
pub const REPORT_KIND: &str = "train.report";

/// What a state holds: everything needed to continue, or the weights of a best alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatePart {
  /// The model, the optimiser and the program's cursor.
  Full,
  /// The model alone.
  Weights,
}

/// The producer of everything a run publishes: keyed by the numerics epoch the caller trained under.
#[must_use]
pub fn run_producer(stage: &str, version: u32, epoch: &str) -> Producer {
  Producer::with_closure(format!("the-train/{stage}"), version.to_string(), epoch)
}

/// The key of a run: its keyed recipe, its place in the matrix, its inputs (each by content or by key).
///
/// It names no state, segment or scorecard: it must be computable before anything exists.
///
/// # Errors
///
/// [`StoreError::Params`] if `params` holds a non-finite number.
pub fn run_recipe(params: &serde_json::Value, inputs: &[Key], epoch: &str) -> Result<Recipe, StoreError> {
  Ok(
    Recipe::new(RUN_KIND, run_producer("run", RUN_VERSION, epoch))
      .params(params)?
      .inputs(inputs.iter().copied()),
  )
}

/// The parameters of a state's recipe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateParams {
  /// The run's key, in hex.
  pub run: Key,
  /// The units the state holds.
  pub unit: u64,
  /// The attempt that wrote it.
  pub attempt: AttemptId,
  /// Which part.
  pub part: StatePart,
}

/// The state of a run after `unit` units, as one attempt wrote it. No inputs, so thinning one never orphans
/// another. The attempt's id is in the key, so no two attempts, on one machine or on two, ever share a state key:
/// a state is found only through the segment that names it.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub fn state_recipe(
  run: &Key,
  unit: u64,
  attempt: AttemptId,
  part: StatePart,
  epoch: &str,
) -> Result<Recipe, StoreError> {
  let params = StateParams {
    run: *run,
    unit,
    attempt,
    part,
  };

  Recipe::new(STATE_KIND, run_producer("state", STATE_VERSION, epoch)).params(&params)
}

/// The parameters of a segment's recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SegmentParams {
  /// The run's key.
  run: Key,
  /// The segment's place in the chain.
  ordinal: u64,
}

/// Segment `ordinal` of a run. Its one input is the segment before it. Nothing a worker computes enters the key
/// (no attempt, no scorecard key, no hash of events). So the chain can be walked by key alone, and two attempts
/// that seal after the same segment collide on the next one.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub fn segment_recipe(run: &Key, ordinal: u64, previous: Option<Key>, epoch: &str) -> Result<Recipe, StoreError> {
  let recipe = Recipe::new(SEGMENT_KIND, run_producer("segment", SEGMENT_VERSION, epoch))
    .params(&SegmentParams { run: *run, ordinal })?;

  Ok(match previous {
    Some(previous) => recipe.input(previous),
    None => recipe,
  })
}

/// The recipe of a run's held-out report: the record is its one input. Its files are written by the crate that
/// reaches Verdict; this crate reads a report as bytes only.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub fn report_recipe(run: &Key, epoch: &str) -> Result<Recipe, StoreError> {
  Recipe::new(REPORT_KIND, run_producer("report", REPORT_VERSION, epoch))
    .params(&serde_json::json!({}))
    .map(|recipe| recipe.input(*run))
}

/// The recipe of a run's held-out embeddings: the record is its one input.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub fn embeddings_recipe(run: &Key, epoch: &str) -> Result<Recipe, StoreError> {
  Recipe::new(EMBEDDINGS_KIND, run_producer("embeddings", EMBEDDINGS_VERSION, epoch))
    .params(&serde_json::json!({}))
    .map(|recipe| recipe.input(*run))
}

/// The recipe of a run's bill: the upstream keys as inputs, and how each is named.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub(crate) fn inputs_recipe(lines: &[super::InputLine]) -> Result<Recipe, StoreError> {
  let named: Vec<_> = lines.iter().map(|line| line.named).collect();

  Ok(
    Recipe::new(INPUTS_KIND, producer!("the-runs/inputs", INPUTS_VERSION))
      .params(&serde_json::json!({ "named": named }))?
      .inputs(lines.iter().map(|line| line.key)),
  )
}
