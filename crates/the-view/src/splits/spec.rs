//! A split's spec ([`Protocol`], [`Split`]) and what a built split reports: each unit's [`Role`] or the
//! [`Exclusion`] that left it out, each [`Fold`], each [`Skipped`] cell and each transfer [`Overlap`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_ir::EventKind;
use the_store::Closed;

/// What a unit does in a fold; [`ALL`](Self::ALL) is in code order, the order of a fold's per-role counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
#[closed(code)]
pub enum Role {
  /// Trains the model.
  Train = 0,
  /// Selects the model: a named training subject's units, or under [`Protocol::HoldOutStimuli`] every subject's units
  /// of the validation stimuli.
  Validation = 1,
  /// Is scored: the held-out subject's units, or under [`Protocol::HoldOutStimuli`] every subject's units of the
  /// held-out stimuli.
  Test = 2,
  /// Fits a label-free calibration: the held-out subject's units that are never scored.
  Calibration = 3,
}

impl Role {
  /// The role's slot in a fold's per-role counts.
  #[must_use]
  pub const fn index(self) -> usize {
    self as usize
  }

  /// The role's bit in a per-fold mask.
  pub(super) const fn bit(self) -> u8 {
    1 << (self as u8)
  }
}

// The names key `Fold::excluded`, a map of text kept in text order, so a stored split reads and writes unchanged.
/// Why a unit has no role in a fold; a name is the reason as [`Fold::excluded`] names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Closed)]
#[closed(no_from_str)]
pub(super) enum Exclusion {
  /// Its recording is an aggregate, with no subject.
  #[closed(rename = "aggregate recording: no subject")]
  Aggregate,
  /// It has no samples in a neural stream.
  #[closed(rename = "no neural samples")]
  NoNeural,
  /// It has no text, so it cannot be placed by stimulus.
  #[closed(rename = "no text to place by stimulus")]
  NoText,
  /// It is the held-out subject's, on a stimulus not held out.
  #[closed(rename = "held-out subject, stimulus not held out")]
  HeldOutOtherStimulus,
  /// It is the held-out subject's, on a near-duplicate of a calibration stimulus.
  #[closed(rename = "held-out subject, near-duplicate or equal text of a calibration stimulus")]
  NearCalibration,
  /// It is a training subject's, on another task than the training task.
  #[closed(rename = "training subject, another task")]
  OtherTask,
  /// It is a training subject's, on a held-out stimulus.
  #[closed(rename = "training subject, held-out stimulus")]
  HeldOutStimulus,
  /// It is a training subject's, on a near-duplicate of a held-out stimulus.
  #[closed(rename = "training subject, near-duplicate or equal text of a held-out stimulus")]
  NearHeldOut,
  /// It is on a near-duplicate of a validation stimulus, under [`Protocol::HoldOutStimuli`].
  #[closed(rename = "near-duplicate or equal text of a validation stimulus")]
  NearValidation,
}

impl Exclusion {
  /// Whether excluding by this reason counts a stimulus in [`Fold::near_duplicates`].
  pub(super) const fn near(self) -> bool {
    matches!(self, Self::NearCalibration | Self::NearHeldOut | Self::NearValidation)
  }
}

/// A within-dataset protocol: how each fold gives its units a role.
///
/// Every protocol but [`HoldOutGroups`](Self::HoldOutGroups) and [`HoldOutStimuli`](Self::HoldOutStimuli) holds one
/// subject out per fold; the first holds out a whole group of subjects, the second no subject at all. Two named
/// training subjects validate, never a held-out one, except under [`HoldOutStimuli`](Self::HoldOutStimuli), where a
/// set of stimuli validates.
///
/// What each fold promises, checked from the data as it is built:
///
/// - No subject is in two of train, validation and test. A held-out subject is only in test and calibration.
/// - The validators are drawn among subjects that keep units, and both have validation units.
/// - Train, validation and test are not empty, nor is calibration under [`Enrollment`](Self::Enrollment). A fold
///   that cannot keep this promise or the one above is skipped, and the reason kept (see [`Skipped`]).
/// - Under [`LosoStimulus`](Self::LosoStimulus), no test stimulus is in train or validation, nor is a stimulus with
///   an equal canonical text, nor a near-duplicate of one.
/// - Under [`Enrollment`](Self::Enrollment), the same holds between calibration and test.
///
/// - Under [`HoldOutGroups`](Self::HoldOutGroups), the groups are disjoint, every subject with qualifying units is
///   in exactly one, and no subject of a fold's group trains or validates in it.
/// - Under [`HoldOutStimuli`](Self::HoldOutStimuli), no content id is in two roles; no test stimulus, nor a stimulus
///   with an equal canonical text, nor a near-duplicate of one, is in train or validation; and none of a validation
///   stimulus's is in train. The subject promises above do not apply: every subject is in every role.
///
/// Under [`Loso`](Self::Loso), [`TransferTask`](Self::TransferTask), [`Enrollment`](Self::Enrollment) and
/// [`HoldOutGroups`](Self::HoldOutGroups) a test stimulus is also read by training subjects, by design: those
/// protocols hold out subjects, not stimuli.
///
/// # Examples
///
/// ```
/// use the_view::Protocol;
///
/// let json = serde_json::to_string(&Protocol::LosoStimulus { percent: 20 })?;
/// assert_eq!(json, r#"{"loso_stimulus":{"percent":20}}"#);
///
/// let groups = serde_json::to_string(&Protocol::HoldOutGroups { groups: 2 })?;
/// assert_eq!(groups, r#"{"hold_out_groups":{"groups":2}}"#);
///
/// let stimuli = serde_json::to_string(&Protocol::HoldOutStimuli { percent: 10 })?;
/// assert_eq!(stimuli, r#"{"hold_out_stimuli":{"percent":10}}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
  /// Leave one subject out: a fold per subject. It tests on the held-out subject's units and trains on the other
  /// subjects'.
  Loso,
  /// As [`Loso`](Self::Loso), on held-out stimuli. It tests only on a seeded share of the held-out subject's stimuli.
  /// It trains only on the others' units of the other stimuli, and leaves near-duplicates of a held-out stimulus out
  /// of training too.
  LosoStimulus {
    /// The share of the held-out subject's stimuli held out, in percent (1 to 99).
    percent: u8,
  },
  /// One model per task: a fold per (subject, training task). It tests on the held-out subject's units of every task
  /// and trains on the others' units of the training task. Its validators did the training task.
  TransferTask,
  /// As [`Loso`](Self::Loso), with a seeded share of the held-out subject's stimuli set apart to fit a label-free
  /// calibration. Those units are never scored, nor are the held-out subject's near-duplicates of a calibration
  /// stimulus.
  Enrollment {
    /// The share of the held-out subject's stimuli for calibration, in percent (1 to 99).
    percent: u8,
  },
  /// Held-out groups: the subjects with qualifying units are dealt, in an order the split's seed shuffles, into
  /// `groups` disjoint groups whose sizes differ by at most one, and a fold per group tests on every unit of the
  /// group's subjects. Its model trains on none of them, and its two validators are drawn among the other subjects.
  ///
  /// One model then scores several subjects it never saw, which is what a statistic over held-out subjects as
  /// independent clusters needs; under [`Loso`](Self::Loso) each held-out subject has its own model.
  HoldOutGroups {
    /// How many groups, at least 2; a fold needs three subjects outside its group.
    groups: u8,
  },
  /// Held-out stimuli: one fold, in which every subject trains, validates and is tested. A stimulus's role depends
  /// only on the split's seed and its content id, hashed into one of 10,000 buckets: the first `percent` hundredths
  /// test, the next `percent` validate, the rest train. So the same sentence has the same role for every subject, and
  /// in every dataset that shows it.
  ///
  /// Twins of a test stimulus (an equal canonical text, a near-duplicate) are left out of train and validation, and
  /// twins of a validation stimulus out of train. One model then scores sentences no subject trained on, with every
  /// subject's own parameters fitted.
  HoldOutStimuli {
    /// The share of stimuli tested, and again the share validated, in percent (1 to 49).
    percent: u8,
  },
}

impl Protocol {
  /// The capabilities a dataset needs before a split of this protocol is made: several subjects for every protocol
  /// that holds subjects out (held-out stimuli hold none out, so one subject is enough), and several tasks for
  /// transfer.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::Capability;
  /// use the_view::Protocol;
  ///
  /// assert_eq!(Protocol::Loso.needs(), [Capability::SubjectsMulti]);
  /// assert_eq!(Protocol::TransferTask.needs(), [Capability::SubjectsMulti, Capability::TasksMulti]);
  /// assert!(Protocol::HoldOutStimuli { percent: 10 }.needs().is_empty());
  /// ```
  #[must_use]
  pub fn needs(self) -> Vec<the_ir::Capability> {
    match self {
      Self::HoldOutStimuli { .. } => Vec::new(),
      Self::TransferTask => vec![the_ir::Capability::SubjectsMulti, the_ir::Capability::TasksMulti],
      Self::Loso | Self::LosoStimulus { .. } | Self::Enrollment { .. } | Self::HoldOutGroups { .. } => {
        vec![the_ir::Capability::SubjectsMulti]
      }
    }
  }

  /// Whether units are placed by stimulus, so a unit without text has no place.
  pub(super) const fn by_stimulus(self) -> bool {
    matches!(
      self,
      Self::LosoStimulus { .. } | Self::Enrollment { .. } | Self::HoldOutStimuli { .. }
    )
  }
}

/// A split view's spec: a protocol, the kind of unit it places, and a seed.
///
/// The spec is the view's parameters, so equal specs share one artifact.
///
/// # Examples
///
/// ```
/// use the_ir::EventKind;
/// use the_view::{Protocol, Split};
///
/// let split = Split::new(Protocol::Loso, EventKind::Sentence).seed(7);
/// assert_eq!((split.protocol, split.unit, split.seed), (Protocol::Loso, EventKind::Sentence, 7));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Split {
  /// The protocol.
  pub protocol: Protocol,
  /// The reading unit's event kind: what a fold assigns a role to.
  pub unit: EventKind,
  /// The seed of every choice the protocol makes (validation subjects, held-out and calibration stimuli).
  pub seed: u64,
}

impl Split {
  /// A split of `unit` events under `protocol`, seed 0.
  ///
  /// `unit` is the kind of event a fold gives a role to: a sentence, or a trial.
  ///
  /// # Examples
  ///
  /// See [`Split`].
  #[must_use]
  pub fn new(protocol: Protocol, unit: EventKind) -> Self {
    Self {
      protocol,
      unit,
      seed: 0,
    }
  }

  /// The same split with another seed.
  ///
  /// # Examples
  ///
  /// See [`Split`].
  #[must_use]
  pub fn seed(self, seed: u64) -> Self {
    Self { seed, ..self }
  }
}

// Exact matches are by content id (NFC, whitespace collapsed, and the level); canonical texts by NFKC and
// lower-casing, so `ß` stays `ß`; the comparison is the held-out subject's qualifying test stimuli against the
// training and validation subjects'; and near-duplicates, as well as exact and normalised matches, make a cell not
// novel.
/// How one evaluated task's test stimuli relate to what trained and validated, for [`Protocol::TransferTask`]: the
/// held-out subject's qualifying test stimuli against the qualifying stimuli of the training and validation subjects.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Overlap {
  /// Distinct test stimuli, by content id, also among the training and validation stimuli.
  pub exact: u64,
  /// Distinct canonical texts (NFKC, lower-cased) of test stimuli also among the training and validation stimuli'
  /// canonical texts. It counts texts where `exact` counts content ids, so two seen ids with one canonical text count
  /// twice there and once here.
  pub normalized: u64,
  /// Test stimuli whose canonical text is not among those, with a near-duplicate among the training and validation
  /// stimuli.
  pub near: u64,
  /// Whether this cell's test stimuli are never-seen: another task than the training one, and all three counts 0.
  pub novel: bool,
}

/// One fold: who is held out and who validates, what each role holds, and what was left out and why. Counts cover
/// every recording of the dataset.
///
/// # Examples
///
/// ```
/// use the_view::Fold;
///
/// // A fold of held-out groups names the group by its subjects; the others leave `group` empty.
/// let fold = Fold { held_out: "S2+S5".into(), group: vec!["S2".into(), "S5".into()], ..Fold::default() };
/// assert_eq!(fold.held_out_subjects(), ["S2", "S5"]);
///
/// let loso = Fold { held_out: "S1".into(), ..Fold::default() };
/// assert_eq!(loso.held_out_subjects(), ["S1"]);
///
/// // Held-out stimuli hold no subject out.
/// let stimuli = Fold { held_out: the_view::STIMULI_FOLD.into(), every_subject: true, ..Fold::default() };
/// assert!(stimuli.held_out_subjects().is_empty());
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fold {
  /// The held-out subject, for [`Protocol::HoldOutGroups`] the group's subjects joined by [`GROUP_JOIN`], and for
  /// [`Protocol::HoldOutStimuli`] [`STIMULI_FOLD`].
  pub held_out: String,
  /// For [`Protocol::HoldOutGroups`], the group's subjects, sorted; empty for the protocols that hold one out.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub group: Vec<String>,
  /// The training task, for [`Protocol::TransferTask`].
  pub task: Option<String>,
  /// The two named training subjects that validate.
  pub validation: Vec<String>,
  /// The subjects that train.
  pub train: Vec<String>,
  /// Units per role, in [`Role`] order.
  pub units: [u64; 4],
  /// Distinct stimuli per role, in [`Role`] order; units without text are in `units` only.
  pub stimuli: [u64; 4],
  /// Units in no role, by reason.
  pub excluded: BTreeMap<String, u64>,
  /// Distinct stimuli whose units were left out as twins of the fold's chosen stimuli (near-duplicates, or other ids
  /// with an equal canonical text): training stimuli twinned with a held-out one ([`Protocol::LosoStimulus`]), the
  /// held-out subject's stimuli twinned with a calibration one ([`Protocol::Enrollment`]); 0 for the others.
  pub near_duplicates: u64,
  /// For [`Protocol::TransferTask`], per task the test units come from.
  pub overlap: BTreeMap<String, Overlap>,
  /// Whether every subject trains, validates and is tested ([`Protocol::HoldOutStimuli`]): no subject is held out,
  /// and `held_out` names the fold [`STIMULI_FOLD`].
  #[serde(default, skip_serializing_if = "std::ops::Not::not")]
  pub every_subject: bool,
}

impl Fold {
  /// Every subject the fold holds out: the group's, or the one held-out subject.
  ///
  /// # Examples
  ///
  /// See [`Fold`].
  #[must_use]
  pub fn held_out_subjects(&self) -> &[String] {
    if self.every_subject {
      &[]
    } else if self.group.is_empty() {
      std::slice::from_ref(&self.held_out)
    } else {
      &self.group
    }
  }
}

/// What joins a held-out group's subjects into the name [`Fold::held_out`] gives it.
pub const GROUP_JOIN: &str = "+";

/// The name [`Fold::held_out`] gives the one fold of [`Protocol::HoldOutStimuli`], which holds no subject out.
pub const STIMULI_FOLD: &str = "stimuli";

/// A fold the protocol asks for that could not be built, and why: one per (subject, training task) cell, in subject
/// order, as the folds are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skipped {
  /// The held-out subject, or a held-out group's name (see [`Fold::held_out`]).
  pub held_out: String,
  /// The training task, for [`Protocol::TransferTask`].
  pub task: Option<String>,
  /// Why it could not be built.
  pub reason: String,
}
