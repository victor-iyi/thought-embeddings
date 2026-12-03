//! A run's key and its bill of inputs.
//!
//! A run is named by what decides its numbers: the keyed recipe and its parts, the feed's and the record's versions,
//! its place in the matrix (experiment, arm, scratch, dataset, tasks, protocol and split seed, held-out and validation
//! subjects by name, seed), the text encoder's keyed spec, and its inputs. An exact input (epochs, samples, masks,
//! splits, the fit, piece counts) enters by its content hash, so an artifact re-keyed with the same bytes moves no
//! run; an inexact one (the text targets) enters by its key, so two machines that hold different bytes under one key
//! compute one run key. The numerics epoch keys the producer. `[exec]` and the machine are never in it.

mod bill;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use the_runs::artifacts::{Naming, RUN_VERSION, run_recipe};
use the_store::{Closed, Key};
use the_view::{ReadRole, Split};

pub(crate) use bill::vectors_group;
pub use bill::{bill, line};

use crate::catalog::Protocol;
use crate::error::TrainError;
use crate::recipe::Recipe;

/// The version of the feed's sample semantics: bumped when the batches a recipe yields change, so every run key
/// moves.
pub const FEED_VERSION: u32 = 1;

/// The feed version of a recipe whose fit is clamped: from this version on the device fit holds values within the
/// clamp, so a run packed before, unclamped, is never served under a clamped recipe.
pub const CLAMPED_FEED_VERSION: u32 = 2;

/// The feed version a run of `recipe` is keyed under: [`CLAMPED_FEED_VERSION`] when its fit is clamped, else
/// [`FEED_VERSION`], so no unclamped recipe's key moves.
///
/// # Examples
///
/// ```
/// use the_train::keys::{CLAMPED_FEED_VERSION, FEED_VERSION, feed_version};
/// use the_train::recipe::Recipe;
///
/// let plain = Recipe::parse("[text]\nmodel = \"tiny-bert\"\n")?;
/// let clamped = plain.with("fit.clamp", serde_json::json!(5.0))?;
///
/// assert_eq!(feed_version(&plain), FEED_VERSION);
/// assert_eq!(feed_version(&clamped), CLAMPED_FEED_VERSION);
/// # Ok::<(), the_train::error::TrainError>(())
/// ```
#[must_use]
pub fn feed_version(recipe: &Recipe) -> u32 {
  if recipe.clamp().is_some() {
    CLAMPED_FEED_VERSION
  } else {
    FEED_VERSION
  }
}

/// The errors of the `keys` module.
///
/// # Examples
///
/// ```
/// use the_train::keys::{InputRole, KeysError};
///
/// let key = the_store::Key::from_bytes([0xab; 32]);
/// let error = KeysError::Missing { role: InputRole::Text, key };
///
/// assert_eq!(error.to_string(), format!("the text input {key} is not in this store"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum KeysError {
  /// An input the bill names is not in the store.
  #[error("the {role} input {key} is not in this store")]
  Missing {
    /// What the run reads it for.
    role: InputRole,
    /// Its key.
    key: Key,
  },
}

/// What a run reads an input for: one of a frame's [`ReadRole`]s, then the fit, the text targets, the piece counts
/// and imported weights. Its name is the `role` a bill line records.
///
/// # Examples
///
/// ```
/// use the_train::keys::InputRole;
/// use the_view::ReadRole;
///
/// assert_eq!(InputRole::from(ReadRole::Masks), InputRole::Masks);
/// assert_eq!(InputRole::Text.to_string(), "text");
/// assert_eq!(serde_json::to_string(&InputRole::Resampled)?, r#""resampled""#);
/// assert!(ReadRole::NAMES.iter().all(|name| InputRole::from_name(name).is_some()), "every read role is a role");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
  /// [`ReadRole::Epochs`].
  Epochs,
  /// [`ReadRole::Samples`].
  Samples,
  /// [`ReadRole::Spans`].
  Spans,
  /// [`ReadRole::Resampled`].
  Resampled,
  /// [`ReadRole::Masks`].
  Masks,
  /// [`ReadRole::Splits`].
  Splits,
  /// The fitted transform the batches are packed with.
  Fit,
  /// The text targets: the vectors the run's embeddings are trained towards.
  Text,
  /// The piece counts of the text targets.
  Pieces,
  /// The weights a recipe imports to start from.
  Weights,
}

impl From<ReadRole> for InputRole {
  fn from(role: ReadRole) -> Self {
    match role {
      ReadRole::Epochs => Self::Epochs,
      ReadRole::Samples => Self::Samples,
      ReadRole::Spans => Self::Spans,
      ReadRole::Resampled => Self::Resampled,
      ReadRole::Masks => Self::Masks,
      ReadRole::Splits => Self::Splits,
    }
  }
}

/// One run: a recipe at a place in a matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSpec {
  /// The experiment.
  pub experiment: String,
  /// The arm.
  pub arm: String,
  /// Whether the recipe is outside the catalogue: such a run is marked, and no matrix or summary takes it.
  pub scratch: bool,
  /// The arm's recipe.
  pub recipe: Recipe,
  /// The dataset it is measured on.
  pub dataset: String,
  /// The task names it runs on, sorted.
  pub tasks: Vec<String>,
  /// The protocol, with its split seed.
  pub protocol: Protocol,
  /// The held-out subject.
  pub held_out: String,
  /// The named training subjects that validate.
  pub validation: Vec<String>,
  /// The training seed.
  pub seed: u64,
}

/// The bytes a run reads, as one list in a fixed order, and the text encoder's keyed spec.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputsBill {
  /// Every input, in the order the run reads them: the frame's reads, the fit, the text targets and piece counts,
  /// imported weights.
  pub reads: Vec<InputLine>,
  /// The text encoder's keyed spec (family, pooling, prefix, max length).
  pub text: Value,
}

/// One input of a run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputLine {
  /// What the run reads it for: the frame's read roles, then `fit`, `text`, `pieces`, `weights`.
  pub role: InputRole,
  /// The artifact's key.
  pub key: Key,
  /// The file group read, as a path prefix inside the artifact; `None` for all of it.
  pub group: Option<String>,
  /// The content hash read: the artifact's output, or the group's hash.
  pub content: Key,
  /// How the run's key names it: by content for an exact input, by key for an inexact one.
  pub named: Naming,
}

impl InputLine {
  /// What the run's key takes for this input: its content or its key.
  #[must_use]
  pub const fn named_by(&self) -> Key {
    match self.named {
      Naming::Content => self.content,
      Naming::Key => self.key,
    }
  }
}

impl InputsBill {
  /// The lines as the run's `train.inputs` artifact records them.
  #[must_use]
  pub fn lines(&self) -> Vec<the_runs::artifacts::InputLine> {
    self
      .reads
      .iter()
      .map(|line| the_runs::artifacts::InputLine {
        key: line.key,
        named: line.named,
        content: line.content,
      })
      .collect()
  }
}

impl RunSpec {
  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  #[must_use]
  pub fn name(&self) -> String {
    format!(
      "{}/{}/{}/{}/{}/{}",
      self.experiment, self.arm, self.dataset, self.protocol.name, self.held_out, self.seed
    )
  }

  /// The split of the run's fold: the protocol's, seeded by its split seed, for the recipe's unit.
  ///
  /// # Errors
  ///
  /// [`CatalogError`](crate::catalog::CatalogError) if the protocol or the unit is not the view's.
  pub fn split(&self) -> Result<Split, TrainError> {
    Ok(self.protocol.split(&self.recipe)?)
  }

  /// The canonical parameters of the run's key.
  #[must_use]
  pub fn params(&self, bill: &InputsBill) -> Value {
    json!({
      "recipe": self.recipe.keyed(),
      "parts": self.recipe.parts(),
      "feed": feed_version(&self.recipe),
      "run": RUN_VERSION,
      "experiment": self.experiment,
      "arm": self.arm,
      "scratch": self.scratch,
      "dataset": self.dataset,
      "tasks": self.tasks,
      "protocol": self.protocol.name,
      "split_seed": self.protocol.split_seed,
      "held_out": self.held_out,
      "validation": self.validation,
      "seed": self.seed,
      "text": bill.text,
    })
  }

  /// The run's key: its parameters, each input by content or by key in the bill's order, and the numerics epoch.
  ///
  /// # Errors
  ///
  /// [`StoreError::Params`](the_store::StoreError::Params) (as [`TrainError::Store`]) if a parameter is not finite.
  pub fn key(&self, bill: &InputsBill) -> Result<Key, TrainError> {
    let inputs: Vec<Key> = bill.reads.iter().map(InputLine::named_by).collect();
    let recipe = run_recipe(&self.params(bill), &inputs, the_compute::NUMERICS_EPOCH)?;

    Ok(recipe.key())
  }
}
