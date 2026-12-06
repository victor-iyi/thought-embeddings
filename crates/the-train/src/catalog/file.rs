//! The catalogue's records: [`Protocol`], [`Experiment`] and [`Arm`] as read, and the [`FoldNames`] and
//! [`PlanOptions`] a plan is expanded with.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use the_ir::Requirement;
use the_store::Closed;
use the_view::{Fold, Split};

use super::CatalogError;
use crate::recipe::Recipe;

/// Whether a protocol splits within one dataset or across several.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
  /// Every fold is drawn from one dataset.
  Within,
  /// Train on some datasets, score on another.
  Across,
}

/// A protocol the view splits by, by the name a catalogue gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolName {
  /// Leave one subject out.
  Loso,
  /// Leave one subject out, and a share of the stimuli too.
  LosoStimulus,
  /// Train on some tasks, score on another.
  TransferTask,
  /// The held-out subject's own readings of some stimuli fit a transform before the rest are scored.
  Enrollment,
  /// The subjects are dealt into disjoint groups; one model per group, trained on none of its subjects, scores them.
  HoldOutGroups,
  /// One fold: every subject trains, and one seeded share of the stimuli is held out for every subject at once.
  HoldOutStimuli,
}

/// What an experiment is to the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentRole {
  /// The bare frame the others are built on.
  Skeleton,
  /// The reference the arms are compared with.
  Baseline,
  /// One change to a baseline.
  Arm,
}

/// Whether an experiment has numbers yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentStatus {
  /// Not run yet.
  Unmeasured,
  /// Run, with evidence.
  Measured,
}

/// A way to split and score: a `[[protocol]]` of the catalogue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
  /// Its name, the view's protocol of that name.
  pub name: ProtocolName,
  /// Within one dataset or across several.
  pub scope: Scope,
  /// What it does, in a sentence.
  pub description: String,
  /// The IR capabilities it needs, each `a` or `a|b`, read as the IR's requirements when the file is.
  pub requires: Vec<Requirement>,
  /// The fewest subjects a dataset needs for it.
  pub min_subjects: u32,
  /// How many named training subjects validate.
  pub validation: u32,
  /// The seed of the split's own choices (validators, held-out stimuli): never a training seed.
  pub split_seed: u64,
  /// The share of stimuli held out, in percent, for `loso_stimulus`, `enrollment` and `hold_out_stimuli`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub percent: Option<u8>,
  /// How many disjoint held-out groups, for `hold_out_groups`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub groups: Option<u8>,
  // Written only when set, so a protocol that is not the default keeps the bytes it had.
  /// Whether a run that names no protocol uses this one; at most one protocol of a catalogue is the default.
  #[serde(default, skip_serializing_if = "std::ops::Not::not")]
  pub default: bool,
}

impl Protocol {
  /// The view's protocol this one is.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Invalid`] for a `percent` or `groups` missing where one is needed or given where none is.
  pub fn view_protocol(&self) -> Result<the_view::Protocol, CatalogError> {
    let invalid = |reason: &str| CatalogError::Invalid {
      at: format!("protocol {}", self.name),
      reason: reason.to_owned(),
    };

    let percent = || {
      self
        .percent
        .ok_or_else(|| invalid("needs a `percent` of stimuli held out"))
    };
    let none = || match self.percent {
      Some(_) => Err(invalid("takes no `percent`")),
      None => Ok(()),
    };

    if self.groups.is_some() && self.name != ProtocolName::HoldOutGroups {
      return Err(invalid("takes no `groups`"));
    }

    match self.name {
      ProtocolName::Loso => none().map(|()| the_view::Protocol::Loso),
      ProtocolName::TransferTask => none().map(|()| the_view::Protocol::TransferTask),
      ProtocolName::LosoStimulus => percent().map(|percent| the_view::Protocol::LosoStimulus { percent }),
      ProtocolName::Enrollment => percent().map(|percent| the_view::Protocol::Enrollment { percent }),
      ProtocolName::HoldOutStimuli => percent().map(|percent| the_view::Protocol::HoldOutStimuli { percent }),
      ProtocolName::HoldOutGroups => none().and_then(|()| {
        self
          .groups
          .map(|groups| the_view::Protocol::HoldOutGroups { groups })
          .ok_or_else(|| invalid("needs a number of `groups`"))
      }),
    }
  }

  /// The split of a fold under this protocol, for readings of `recipe`'s unit, seeded by
  /// [`split_seed`](Self::split_seed): every seed and arm of a fold shares it.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Invalid`] as [`Protocol::view_protocol`].
  pub fn split(&self, recipe: &Recipe) -> Result<Split, CatalogError> {
    Ok(Split::new(self.view_protocol()?, recipe.unit_kind()).seed(self.split_seed))
  }
}

/// One arm of an experiment: its base recipe with `set` applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arm {
  /// Its name, unique in the experiment.
  pub name: String,
  /// Recipe fields by dotted path, applied with [`Recipe::with`].
  #[serde(default)]
  pub set: BTreeMap<String, Value>,
  /// What this arm alone needs beyond the experiment's `requires`: a dataset that lacks it plans the arm out
  /// instead of refusing the experiment.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub requires: Vec<Requirement>,
}

impl Arm {
  /// Whether a dataset with `capabilities` runs this arm: it meets every requirement the arm alone adds.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Capability, Requirement};
  /// use the_train::catalog::Arm;
  ///
  /// let arm = Arm { name: "eog_only".into(), set: Default::default(), requires: vec![Requirement::parse("channels.eog")?] };
  /// assert!(!arm.runs_on(&[Capability::NeuralFixation]));
  /// assert!(arm.runs_on(&[Capability::ChannelsEog]));
  /// # Ok::<(), the_ir::IrError>(())
  /// ```
  #[must_use]
  pub fn runs_on(&self, capabilities: &[the_ir::Capability]) -> bool {
    self.requires.iter().all(|requirement| requirement.met_by(capabilities))
  }
}

/// An `[[experiment]]` as the file writes it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ExperimentEntry {
  /// Its name.
  pub name: String,
  /// Whom it is named after.
  pub honours: String,
  /// What it is to the others.
  pub role: ExperimentRole,
  /// Whether it has numbers yet.
  pub status: ExperimentStatus,
  /// What it changes.
  pub change: String,
  /// Its recipe file, relative to the catalogue's folder.
  #[serde(default)]
  pub recipe: Option<String>,
  /// The experiment whose recipe, arms, seeds and tasks it copies.
  #[serde(default)]
  pub extends: Option<String>,
  /// Recipe fields by dotted path, applied to the base recipe.
  #[serde(default)]
  pub set: BTreeMap<String, Value>,
  /// The IR capabilities it needs.
  pub requires: Vec<String>,
  /// The protocols it is scored under.
  pub protocols: Vec<String>,
  /// The datasets it is scheduled on.
  pub datasets: Vec<String>,
  /// The task names it runs on, per dataset.
  #[serde(default)]
  pub tasks: Option<BTreeMap<String, Vec<String>>>,
  /// The training seeds.
  #[serde(default)]
  pub seeds: Option<Vec<u64>>,
  /// Its arms.
  #[serde(default)]
  pub arm: Option<Vec<Arm>>,
  /// Its measured numbers.
  #[serde(default)]
  pub evidence: Vec<Value>,
}

/// An experiment of the catalogue, with `extends` resolved: a recipe, its arms, and where it is scheduled.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Experiment {
  /// Its name.
  pub name: String,
  /// Whom it is named after.
  pub honours: String,
  /// What it is to the others.
  pub role: ExperimentRole,
  /// Whether it has numbers yet.
  pub status: ExperimentStatus,
  /// What it changes.
  pub change: String,
  /// The experiment it extends.
  pub extends: Option<String>,
  /// Its own changes to the base recipe.
  pub set: BTreeMap<String, Value>,
  /// The base recipe: its file's, or the extended experiment's, with `set` applied. `None` for an entry with no
  /// recipe.
  pub recipe: Option<Recipe>,
  /// The IR capabilities it needs, read when the catalogue is.
  pub requires: Vec<Requirement>,
  /// The protocols it is scored under.
  pub protocols: Vec<String>,
  /// The datasets it is scheduled on.
  pub datasets: Vec<String>,
  /// The task names it runs on, per dataset.
  pub tasks: BTreeMap<String, Vec<String>>,
  /// The training seeds.
  pub seeds: Vec<u64>,
  /// Its arms; one arm `base` with no changes when the file lists none.
  pub arms: Vec<Arm>,
  /// Its measured numbers, as the file writes them.
  pub evidence: Vec<Value>,
  /// Each arm's recipe, in arm order, built once when the catalogue is read; empty for an entry with no recipe.
  #[serde(skip)]
  pub(super) arm_recipes: Vec<Recipe>,
}

/// One fold of a protocol on a dataset, by name: who is held out and who validates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldNames {
  /// The held-out subject.
  pub held_out: String,
  /// The named training subjects that validate.
  pub validation: Vec<String>,
}

impl From<&Fold> for FoldNames {
  fn from(fold: &Fold) -> Self {
    Self {
      held_out: fold.held_out.clone(),
      validation: fold.validation.clone(),
    }
  }
}

/// Which part of an experiment's matrix a plan takes; every field `None` takes all of it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanOptions {
  /// The protocol; may be left out when the experiment names one.
  pub protocol: Option<String>,
  /// The arms, by name.
  pub arms: Option<Vec<String>>,
  /// The folds, by held-out subject.
  pub folds: Option<Vec<String>>,
  /// The seeds, among the experiment's.
  pub seeds: Option<Vec<u64>>,
  /// Whether the plan and its bills are pushed to the store's remote tier: read by the planner, not by
  /// [`Catalog::specs`](super::Catalog::specs).
  pub remote: bool,
  /// With `remote`: also upload the inputs the tier lacks, not only list them. Read by the planner.
  pub push_inputs: bool,
}
