//! Every artifact a run publishes, written and read here, so the trainer and the dashboard share one layout: the
//! bill of inputs, states, segments, the record and the held-out embeddings, with their keys.
//!
//! A run's report is written by the crate that reaches Verdict, under [`report_recipe`]; here it is read as bytes.

mod embeddings;
mod keys;
pub mod labels;
mod record;
mod state;

use std::path::Path;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, BoxError, Determinism, FileEntry, Key, Outcome, Recipe, Store, StoreError, write_file};

pub use embeddings::{Embeddings, MappedEmbeddings, NO_ROLE, find_embeddings, publish_embeddings, read_embeddings};
pub use keys::{
  EMBEDDINGS_KIND, EMBEDDINGS_VERSION, INPUTS_KIND, INPUTS_VERSION, REPORT_KIND, REPORT_VERSION, RUN_KIND, RUN_VERSION,
  SEGMENT_KIND, SEGMENT_VERSION, STATE_KIND, STATE_VERSION, StateParams, StatePart, embeddings_recipe, report_recipe,
  run_producer, run_recipe, segment_recipe, state_recipe,
};
pub use record::{Evaluation, HistoryEntry, RunParts, SelectionRecord, publish_run};
pub use state::publish_state;

pub use crate::segment::publish_segment;

use crate::error::{RunsError, json};

/// The bill's file inside a `train.inputs` artifact.
pub const BILL: &str = "bill.json";

/// The card file of a state and of a run's record.
pub const CARD: &str = "card.json";

/// The cursor a state holds beside its files: where in its plan the run stood. A record's `last/` keeps it too.
pub const CURSOR: &str = "cursor.json";

/// The selected weights inside a run's record.
pub const SELECTED_MODEL: &str = "selected/model.bpk";

/// How a run names one of its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Naming {
  /// By its content hash: the input is exact, its bytes the same on every machine.
  Content,
  /// By its key: the input is not bit-reproducible, so its key is what is stable.
  Key,
}

/// One line of a run's bill: an input's key, how the run names it, and the content hash actually read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputLine {
  /// The input's key.
  pub key: Key,
  /// How the run's key names it.
  pub named: Naming,
  /// The content hash read: the artifact's output, or the group hash of the part read.
  pub content: Key,
}

/// The bill as written: its schema and its lines, in the order the run reads them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bill {
  /// `the.bill/1`.
  pub schema: String,
  /// The lines.
  pub lines: Vec<InputLine>,
}

/// Publishes a run's bill of inputs: its recipe inputs are the upstream keys, so garbage collection follows them,
/// and it records each line's content hash. Exact: another machine whose content differs gets the store's
/// `Nondeterministic` error.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Json`] if the bill does not serialise.
pub fn publish_inputs(store: &Store, lines: &[InputLine]) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = keys::inputs_recipe(lines)?;
  let bill = Bill {
    schema: "the.bill/1".to_owned(),
    lines: lines.to_vec(),
  };

  produce(store, &recipe, Determinism::Exact, move |dir| {
    let bytes = serde_json::to_vec_pretty(&bill).map_err(json(BILL))?;

    Ok(vec![write_file(dir, BILL, &bytes)?])
  })
}

/// Runs `build` as the producer of `recipe`, prehashed, keeping this crate's error type on the way out.
///
/// # Errors
///
/// The store's errors, and `build`'s own.
pub(crate) fn produce(
  store: &Store,
  recipe: &Recipe,
  determinism: Determinism,
  build: impl FnOnce(&Path) -> Result<Vec<FileEntry>, RunsError> + Send,
) -> Result<(Artifact, Outcome), RunsError> {
  let made = store.get_or_create_prehashed(recipe, determinism, |dir| {
    build(dir).map_err(|error| -> BoxError {
      // The store reports a producer's cancellation only when it is its own error type.
      match error {
        RunsError::Store(StoreError::Cancelled) => Box::new(StoreError::Cancelled),
        error => Box::new(error),
      }
    })
  });

  match made {
    Ok(found) => Ok(found),
    Err(StoreError::Producer { key, source }) => match source.downcast::<RunsError>() {
      Ok(error) => Err(*error),
      Err(source) => Err(RunsError::Store(StoreError::Producer { key, source })),
    },
    Err(error) => Err(error.into()),
  }
}

/// Reads the JSON file `name` of `artifact`.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it cannot be read, and the store's error for a name no artifact file
/// may have.
pub fn read_json<T: serde::de::DeserializeOwned>(artifact: &Artifact, name: &str) -> Result<T, RunsError> {
  let path = artifact.path(name)?;
  let bytes = std::fs::read(&path).map_err(crate::error::io(&path))?;

  serde_json::from_slice(&bytes).map_err(json(&path))
}
