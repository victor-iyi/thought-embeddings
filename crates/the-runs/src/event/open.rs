//! The `open` event: who the run is, what it trains, on which build, host and device.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_store::Key;

use crate::AttemptId;

/// The content of an `open` event, also written once per attempt as the live folder's `open.json`.
///
/// The fields other crates own the shape of (the recipe, the exec settings, the build, the device, the numerics and
/// the text encoder) are kept as the JSON those crates wrote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Open {
  /// The event schema, [`SCHEMA`](super::SCHEMA).
  pub schema: String,
  /// The run's key.
  pub run: Key,
  /// The attempt's number, from 1.
  pub attempt: u32,
  /// The attempt's id.
  pub id: AttemptId,
  /// The run's name.
  pub name: String,
  /// The experiment.
  pub experiment: String,
  /// The arm.
  pub arm: String,
  /// A recipe outside the catalogue.
  pub scratch: bool,
  /// The dataset it was measured on.
  pub dataset: String,
  /// The tasks read.
  pub tasks: Vec<String>,
  /// The protocol.
  pub protocol: String,
  /// The seed.
  pub seed: u64,
  /// The subjects of each role.
  pub fold: Fold,
  /// The keyed recipe, as the recipe crate writes it.
  pub recipe: serde_json::Value,
  /// The exec settings, which do not enter the key.
  pub exec: serde_json::Value,
  /// The bill of inputs' key.
  pub inputs: Key,
  /// What one unit is (`update`, `env_step`).
  pub unit: String,
  /// The units planned, when known.
  pub total: Option<u64>,
  /// The build: numerics epoch, versions, features, closure hash.
  pub build: serde_json::Value,
  /// The host.
  pub host: Host,
  /// The device: id, backend, name, fingerprint, tuning digest.
  pub device: serde_json::Value,
  /// The numerics: precision, replay class, masks, chunking.
  pub numerics: serde_json::Value,
  /// The text encoder's card.
  pub text: serde_json::Value,
  /// Readings refused while preparing, by reason.
  pub refused: BTreeMap<String, u64>,
  /// The trainer's process id.
  pub pid: u32,
}

/// The subjects of each role of a fold.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Fold {
  /// Held out: never seen by training or selection.
  pub held_out: Vec<String>,
  /// Used for selection.
  pub validation: Vec<String>,
  /// Trained on.
  pub train: Vec<String>,
}

/// The machine a run ran on.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Host {
  /// Its name.
  pub name: String,
  /// Its operating system.
  pub os: String,
  /// Its logical cores.
  pub cores: u32,
  /// Its memory.
  pub memory_bytes: u64,
}
