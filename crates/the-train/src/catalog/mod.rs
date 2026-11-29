//! The experiment catalogue at schema 3: protocols, and experiments that name a recipe, its arms, the datasets and
//! tasks they are scheduled on and the seeds they run with.
//!
//! An arm is the base recipe with its `set` applied through [`Recipe::with`]; `extends` copies another experiment's
//! recipe, arms, seeds and tasks and applies its own `set`. Those are the only ways a recipe varies, so what differs
//! between two runs is the catalogue's own text. An experiment's `requires` equals the union of its recipes' parts'
//! needs; the catalogue reads no dataset registry (a plan asks the built dataset what it lacks).
//!
//! # Examples
//!
//! ```
//! use the_train::catalog::Catalog;
//!
//! let catalog = Catalog::find()?;
//! let berger = catalog.experiment("berger")?;
//! let fixed = catalog.recipe("berger", Some("fixed"))?;
//!
//! assert_eq!(berger.protocols, ["loso"]);
//! assert_eq!(fixed.diff(&catalog.recipe("berger", Some("base"))?).len(), 1, "the arm changes the window alone");
//! # Ok::<(), the_train::error::TrainError>(())
//! ```

mod file;
mod one;
mod resolve;
mod specs;

use std::path::{Path, PathBuf};

pub use file::{
  Arm, Experiment, ExperimentRole, ExperimentStatus, FoldNames, PlanOptions, Protocol, ProtocolName, Scope,
};

use crate::error::TrainError;
use crate::recipe::{Recipe, RecipeError};

/// The catalogue schema this build reads.
pub const CATALOG_SCHEMA: u32 = 3;

/// The catalogue's file name inside its folder.
pub const CATALOG_FILE: &str = "catalog.toml";

/// The catalogue's folder inside a workspace.
pub const CATALOG_DIR: &str = "experiments";

/// The errors of the `catalog` module.
///
/// # Examples
///
/// ```
/// use the_train::catalog::CatalogError;
///
/// let error = CatalogError::Unknown { what: "experiment", name: "nope".into(), known: "a, b".into() };
///
/// assert_eq!(error.to_string(), "the catalogue has no experiment called `nope`; choose one of a, b");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
  /// A file could not be read.
  #[error("cannot read the catalogue file {path}")]
  Io {
    /// The file.
    path: PathBuf,
    /// The cause.
    source: std::io::Error,
  },

  /// A file is not TOML, or does not have the catalogue's shape.
  #[error("the catalogue file {path} does not read: {message}")]
  Toml {
    /// The file.
    path: PathBuf,
    /// What the parser said.
    message: String,
  },

  /// The catalogue is at another schema.
  #[error("the catalogue is at schema {found}, but this build reads only schema {CATALOG_SCHEMA}")]
  Schema {
    /// The schema the file says.
    found: u32,
  },

  /// A name the catalogue does not have.
  #[error("the catalogue has no {what} called `{name}`; choose one of {known}")]
  Unknown {
    /// What was looked for: an experiment, a protocol, an arm.
    what: &'static str,
    /// The name asked for.
    name: String,
    /// The names there are, comma separated.
    known: String,
  },

  /// An entry breaks a rule of the catalogue.
  #[error("{at}: {reason}")]
  Invalid {
    /// Where: the experiment, arm or protocol.
    at: String,
    /// The rule.
    reason: String,
  },

  /// A recipe, or a recipe with an arm's or an extension's changes, does not read.
  #[error("the recipe of {at} does not read")]
  Recipe {
    /// Where: the experiment and arm.
    at: String,
    /// The recipe's error.
    source: RecipeError,
  },

  /// No workspace encloses the working directory, the binary or the registered anchor.
  #[error(
    "no catalogue to read: run inside a thought-embeddings workspace, whose experiments/catalog.toml is the \
     catalogue"
  )]
  NoWorkspace,
}

/// The experiment catalogue: its protocols and its experiments, every recipe parsed and every rule checked.
#[derive(Clone, Debug, PartialEq)]
pub struct Catalog {
  /// The protocols, in file order.
  pub protocols: Vec<Protocol>,
  /// The experiments, in file order, `extends` resolved.
  pub experiments: Vec<Experiment>,
}

impl Catalog {
  /// The catalogue file `dir/catalog.toml`; recipe paths resolve against `dir`.
  ///
  /// # Errors
  ///
  /// [`CatalogError`] (as [`TrainError::Catalog`]) for a file that does not read or an entry that breaks a rule.
  pub fn read(dir: &Path) -> Result<Self, TrainError> {
    Ok(resolve::read(dir)?)
  }

  /// The catalogue of `workspace`: [`Catalog::read`] of its `experiments` folder.
  ///
  /// # Errors
  ///
  /// As [`Catalog::read`].
  pub fn load(workspace: &Path) -> Result<Self, TrainError> {
    Self::read(&workspace.join(CATALOG_DIR))
  }

  /// The catalogue of the workspace enclosing the working directory, the binary or the registered anchor, tried in
  /// that order, as the store's default root is found.
  ///
  /// # Errors
  ///
  /// [`CatalogError::NoWorkspace`] outside every workspace, and the errors of [`Catalog::read`].
  pub fn find() -> Result<Self, TrainError> {
    let res = the_store::workspace_res()?.ok_or(CatalogError::NoWorkspace)?;
    let workspace = res.parent().ok_or(CatalogError::NoWorkspace)?;

    Self::load(workspace)
  }

  /// The experiment called `name`.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] listing the experiments there are.
  pub fn experiment(&self, name: &str) -> Result<&Experiment, TrainError> {
    self
      .experiments
      .iter()
      .find(|experiment| experiment.name == name)
      .ok_or_else(|| unknown("experiment", name, self.experiments.iter().map(|e| e.name.as_str())).into())
  }

  /// The protocol called `name`.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] listing the protocols there are.
  pub fn protocol(&self, name: &str) -> Result<&Protocol, TrainError> {
    self
      .protocols
      .iter()
      .find(|protocol| protocol.name.name() == name)
      .ok_or_else(|| unknown("protocol", name, self.protocols.iter().map(|p| p.name.name())).into())
  }

  /// The recipe of an experiment's arm: the base recipe (its file's, or the extended experiment's, with the
  /// experiment's `set` applied), then the arm's `set`. With no arm, the base recipe.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] for an unknown experiment or arm, [`CatalogError::Invalid`] for an experiment with no
  /// recipe, and [`CatalogError::Recipe`] if the arm's changes do not apply.
  pub fn recipe(&self, experiment: &str, arm: Option<&str>) -> Result<Recipe, TrainError> {
    let entry = self.experiment(experiment)?;

    let base = entry.recipe.as_ref().ok_or_else(|| CatalogError::Invalid {
      at: format!("experiment {experiment}"),
      reason: "names no recipe".to_owned(),
    })?;

    let Some(arm) = arm else {
      return Ok(base.clone());
    };

    let index = entry
      .arms
      .iter()
      .position(|candidate| candidate.name == arm)
      .ok_or_else(|| unknown("arm", arm, entry.arms.iter().map(|a| a.name.as_str())))?;

    // Every arm's recipe was built when the catalogue was read.
    match entry.arm_recipes.get(index) {
      Some(recipe) => Ok(recipe.clone()),
      None => Ok(resolve::apply(
        base,
        &entry.arms[index].set,
        &format!("experiment {experiment}, arm {arm}"),
      )?),
    }
  }
}

/// [`CatalogError::Unknown`] for `name`, listing `known`.
fn unknown<'a>(what: &'static str, name: &str, known: impl Iterator<Item = &'a str>) -> CatalogError {
  CatalogError::Unknown {
    what,
    name: name.to_owned(),
    known: known.collect::<Vec<_>>().join(", "),
  }
}
