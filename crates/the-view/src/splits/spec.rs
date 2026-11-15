//! A split's spec ([`Protocol`], [`Split`]) and what a built split reports: each unit's [`Role`] or the
//! [`Exclusion`] that left it out, each [`Fold`], each [`Skipped`] cell and each transfer [`Overlap`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_ir::EventKind;

/// What a unit does in a fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Role {
  /// Trains the model.
  Train = 0,
  /// Selects the model: a named training subject's units.
  Validation = 1,
  /// Is scored: the held-out subject's units.
  Test = 2,
  /// Fits a label-free calibration: the held-out subject's units that are never scored.
  Calibration = 3,
}

impl Role {
  /// Every role, in order.
  pub const ALL: [Self; 4] = [Self::Train, Self::Validation, Self::Test, Self::Calibration];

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

/// Why a unit has no role in a fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Exclusion {
  /// Its recording is an aggregate, with no subject.
  Aggregate,
  /// It has no samples in a neural stream.
  NoNeural,
  /// It has no text, so it cannot be placed by stimulus.
  NoText,
  /// It is the held-out subject's, on a stimulus not held out.
  HeldOutOtherStimulus,
  /// It is the held-out subject's, on a near-duplicate of a calibration stimulus.
  NearCalibration,
  /// It is a training subject's, on another task than the training task.
  OtherTask,
  /// It is a training subject's, on a held-out stimulus.
  HeldOutStimulus,
  /// It is a training subject's, on a near-duplicate of a held-out stimulus.
  NearHeldOut,
}

impl Exclusion {
  /// Every reason, in order.
  pub(super) const ALL: [Self; 8] = [
    Self::Aggregate,
    Self::NoNeural,
    Self::NoText,
    Self::HeldOutOtherStimulus,
    Self::NearCalibration,
    Self::OtherTask,
    Self::HeldOutStimulus,
    Self::NearHeldOut,
  ];

  /// The reason, as [`Fold::excluded`] names it.
  pub(super) const fn name(self) -> &'static str {
    match self {
      Self::Aggregate => "aggregate recording: no subject",
      Self::NoNeural => "no neural samples",
      Self::NoText => "no text to place by stimulus",
      Self::HeldOutOtherStimulus => "held-out subject, stimulus not held out",
      Self::NearCalibration => "held-out subject, near-duplicate or equal text of a calibration stimulus",
      Self::OtherTask => "training subject, another task",
      Self::HeldOutStimulus => "training subject, held-out stimulus",
      Self::NearHeldOut => "training subject, near-duplicate or equal text of a held-out stimulus",
    }
  }

  /// Whether excluding by this reason counts a stimulus in [`Fold::near_duplicates`].
  pub(super) const fn near(self) -> bool {
    matches!(self, Self::NearCalibration | Self::NearHeldOut)
  }
}

/// A within-dataset protocol: how each fold gives its units a role.
///
/// Every protocol holds one subject out per fold. Two named training subjects validate, never the held-out one.
///
/// What each fold promises, checked from the data as it is built:
///
/// - No subject is in two of train, validation and test. The held-out subject is only in test and calibration.
/// - The validators are drawn among subjects that keep units, and both have validation units.
/// - Train, validation and test are not empty, nor is calibration under [`Enrollment`](Self::Enrollment). A fold
///   that cannot keep this promise or the one above is skipped, and the reason kept (see [`Skipped`]).
/// - Under [`LosoStimulus`](Self::LosoStimulus), no test stimulus is in train or validation, nor is a stimulus with
///   an equal canonical text, nor a near-duplicate of one.
/// - Under [`Enrollment`](Self::Enrollment), the same holds between calibration and test.
///
/// Under [`Loso`](Self::Loso), [`TransferTask`](Self::TransferTask) and [`Enrollment`](Self::Enrollment) a test
/// stimulus is also read by training subjects, by design: those protocols hold out a subject, not a stimulus.
///
/// # Examples
///
/// ```
/// use the_view::Protocol;
///
/// let json = serde_json::to_string(&Protocol::LosoStimulus { percent: 20 })?;
/// assert_eq!(json, r#"{"loso_stimulus":{"percent":20}}"#);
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
}

impl Protocol {
  /// Whether units are placed by stimulus, so a unit without text has no place.
  pub(super) const fn by_stimulus(self) -> bool {
    matches!(self, Self::LosoStimulus { .. } | Self::Enrollment { .. })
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

// Python's parallax reported the same cell differently: exact matches by raw text (here by content id: NFC,
// whitespace collapsed, and the level); canonical texts by NFKC and full case folding (here NFKC and lower-casing, so
// `ß` stays `ß`); every subject's evaluated-task texts against every training-task text (here the held-out subject's
// qualifying test stimuli against the training and validation subjects'); and novelty from the exact and normalised
// counts alone (here near-duplicates also make a cell not novel).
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
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fold {
  /// The held-out subject.
  pub held_out: String,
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
}

/// A fold the protocol asks for that could not be built, and why: one per (subject, training task) cell, in subject
/// order, as the folds are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skipped {
  /// The held-out subject.
  pub held_out: String,
  /// The training task, for [`Protocol::TransferTask`].
  pub task: Option<String>,
  /// Why it could not be built.
  pub reason: String,
}
