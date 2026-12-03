//! The closed sets an action is named by: its kind, the group the page files it under, the feed a training run
//! takes, and the rows and projection a lens run reads.

use serde::{Deserialize, Serialize};
use the_store::Closed;

/// What a job does: one `the` command.
///
/// # Examples
///
/// ```
/// use the_dash::ops::{Group, Kind};
///
/// assert_eq!(Kind::TrainRun.to_string(), "train_run");
/// assert_eq!(Kind::from_name("store_push").map(Kind::group), Some(Group::Sync));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
  /// `the train run`: one run.
  TrainRun,
  /// `the train matrix`: an experiment's plan, one worker per device.
  TrainMatrix,
  /// `the train resume`: a stopped run again.
  TrainResume,
  /// `the runs verify`: a run's or a plan's lineage and held-out guard.
  RunsVerify,
  /// `the runs summary`: a plan's held-out scores.
  RunsSummary,
  /// `the verdict floors`: the brain-free floors of a dataset.
  VerdictFloors,
  /// `the devices warm`: one epoch's shapes compiled and tuned on a device.
  DevicesWarm,
  /// `the store push`: every local artifact the remote tier lacks, uploaded.
  StorePush,
  /// `the store status`: the store's counts, and the tier's.
  StoreStatus,
  /// `the models fetch`: models downloaded.
  ModelsFetch,
  /// `the models verify`: a model's stored files hashed again.
  ModelsVerify,
  /// `the models pin`: a model's revision resolved and its files measured.
  ModelsPin,
  /// `the models targets`: a dataset's text targets under a model.
  ModelsTargets,
  /// `the ingest build`: a dataset parsed, lowered and pinned.
  IngestBuild,
  /// `the ingest verify`: a dataset's parse checked against an independent reader.
  IngestVerify,
  /// `the lens`: a run's embedding space projected and read out (properties, probes).
  LensRun,
  /// `the lens compare`: linear CKA of two runs' spaces on the readings both hold, with its chance level.
  LensCompare,
}

impl Kind {
  /// The group the page files a job of this kind under.
  ///
  /// # Examples
  ///
  /// Shown on [`Kind`].
  #[must_use]
  pub const fn group(self) -> Group {
    match self {
      Self::TrainRun | Self::TrainMatrix | Self::TrainResume | Self::DevicesWarm => Group::Train,
      Self::RunsVerify => Group::Validate,
      Self::RunsSummary | Self::LensRun | Self::LensCompare => Group::Evaluate,
      Self::VerdictFloors => Group::Test,
      Self::StorePush | Self::StoreStatus => Group::Sync,
      Self::ModelsFetch | Self::ModelsVerify | Self::ModelsPin | Self::ModelsTargets => Group::Models,
      Self::IngestBuild | Self::IngestVerify => Group::Data,
    }
  }

  /// Whether a job of this kind trains one run, which it then controls through the run's own control.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_dash::ops::Kind;
  ///
  /// assert!(Kind::TrainResume.trains_one_run());
  /// assert!(!Kind::TrainMatrix.trains_one_run(), "a matrix trains many, in workers of its own");
  /// ```
  #[must_use]
  pub const fn trains_one_run(self) -> bool {
    matches!(self, Self::TrainRun | Self::TrainResume)
  }

  /// Whether an action of this kind names an experiment, a dataset or a subject, checked against the catalogue.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_dash::ops::Kind;
  ///
  /// assert!(Kind::VerdictFloors.names_the_catalogue());
  /// assert!(!Kind::StorePush.names_the_catalogue(), "a push names a folder");
  /// ```
  #[must_use]
  pub const fn names_the_catalogue(self) -> bool {
    matches!(
      self,
      Self::TrainRun
        | Self::TrainMatrix
        | Self::VerdictFloors
        | Self::DevicesWarm
        | Self::ModelsTargets
        | Self::IngestBuild
        | Self::IngestVerify
    )
  }

  /// Whether an action of this kind names a text model, checked against the registry.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_dash::ops::Kind;
  ///
  /// assert!(Kind::ModelsPin.names_a_model());
  /// assert!(!Kind::TrainRun.names_a_model());
  /// ```
  #[must_use]
  pub const fn names_a_model(self) -> bool {
    matches!(self.group(), Group::Models)
  }
}

/// The groups of jobs, as the page files them.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Group;
///
/// assert_eq!(Group::NAMES, ["train", "validate", "evaluate", "test", "sync", "models", "data"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Group {
  /// Training, and warming a device for it.
  Train,
  /// Checking a run's lineage.
  Validate,
  /// Summarising held-out scores.
  Evaluate,
  /// The brain-free floors.
  Test,
  /// The store and its remote tier.
  Sync,
  /// The text models.
  Models,
  /// The datasets.
  Data,
}

/// How batches reach the device, as `the train run --feed` takes it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Feed;
///
/// assert_eq!(Feed::NAMES, ["auto", "resident", "stream"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Feed {
  /// Resident when the samples fit the device's memory rule, else streamed.
  Auto,
  /// Every sample on the device once.
  Resident,
  /// Batches packed on the host and uploaded one by one.
  Stream,
}

/// The rows of a run's embeddings a lens run reads, as `the lens --role` takes it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::LensRole;
///
/// assert_eq!(LensRole::default(), LensRole::Test);
/// assert_eq!(LensRole::NAMES, ["train", "validation", "test", "calibration"]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum LensRole {
  /// The units the model trained on.
  Train,
  /// The units that selected the model.
  Validation,
  /// The scored units, never seen while fitting: what every read-out takes unless asked otherwise.
  #[default]
  Test,
  /// The units of a label-free calibration.
  Calibration,
}

/// How a lens run projects a space to three dimensions, as `the lens --method` takes it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::LensMethod;
///
/// assert_eq!(LensMethod::default(), LensMethod::Pca);
/// assert_eq!(LensMethod::NAMES, ["pca", "umap"]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum LensMethod {
  /// Principal components: exact and deterministic.
  #[default]
  Pca,
  /// A neighbour-graph layout with a fixed seed: a picture, not evidence.
  Umap,
}
