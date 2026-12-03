//! Fitted transforms: a [`Transform`] fitted on some roles of a [`Frame`](crate::Frame) ([`Fit`]), stored once, and
//! applied by [`Frame::pack`](crate::Frame::pack) only in the frame it was fitted in.
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`FIT_GROUPS`] | `(groups,)` u32 | each group's subject, or [`UNSET`](crate::UNSET) for the pooled group |
//! | [`FIT_SHIFT`] | `(groups, channels)` f64 | z-score: each channel's mean; zeros for an alignment |
//! | [`FIT_SCALE`] | `(groups, channels)` f64 | z-score: one over each channel's standard deviation, 0 where it is 0 |
//! | [`FIT_MATRIX`] | `(groups, channels, channels)` f64 | alignment: `R^(-1/2)`, row-major |
//! | [`FIT_REPORT`] | JSON | the [`FitReport`]: spec, basis, frame, channels, and what each group saw |

mod build;
mod clamp;
mod eigen;
mod gram;
mod moments;
mod partial;

use std::path::Path;

use serde::{Deserialize, Serialize};
use the_ir::IrError;
use the_store::{Closed, Key, Npy, Outcome};

use crate::error::ViewError;
use crate::frame::UNSET;
use crate::json::read_json;
use crate::splits::Role;

pub use clamp::Z_CLAMP;
pub use eigen::symmetric_eigen;

/// The fit groups' file name.
pub const FIT_GROUPS: &str = "groups.npy";

/// The z-score means' file name.
pub const FIT_SHIFT: &str = "shift.npy";

/// The z-score scales' file name.
pub const FIT_SCALE: &str = "scale.npy";

/// The alignment matrices' file name.
pub const FIT_MATRIX: &str = "matrix.npy";

/// The fit report's file name.
pub const FIT_REPORT: &str = "fit.json";

// Closures hash no source code, so a change to what a fit computes for the same frame and spec must bump the version
// of the fits it moves, and only theirs: a bump re-keys every stored fit it covers. The tests pin each transform
// against an f64 reference, and one stored key of each version against the code that first wrote it.
/// The fit producer's version for every fit but a pooled alignment: z-scores, and every fit per subject.
///
/// # Examples
///
/// ```
/// use the_view::{FIT_VERSION, Fit};
///
/// assert_eq!(FIT_VERSION, 3);
/// assert_eq!((Fit::zscore().version(), Fit::euclidean(0.1).version()), (FIT_VERSION, FIT_VERSION));
/// ```
pub const FIT_VERSION: u32 = 3;

// 4: a pooled alignment merges its subjects' stored partials instead of summing the pool's epochs again, which moves
// its last bits within a pinned tolerance. Its own number, so the fits whose bytes did not move keep their keys.
/// The fit producer's version for a pooled alignment ([`Per::Pool`] with [`Transform::Euclidean`]).
///
/// # Examples
///
/// ```
/// use the_view::{Fit, POOLED_ALIGNMENT_VERSION, Per};
///
/// assert_eq!(POOLED_ALIGNMENT_VERSION, 4);
/// assert_eq!(Fit::euclidean(0.1).per_of(Per::Pool).version(), POOLED_ALIGNMENT_VERSION);
/// ```
pub const POOLED_ALIGNMENT_VERSION: u32 = 4;

/// What a fit computes from the samples it sees.
///
/// # Examples
///
/// ```
/// use the_view::Transform;
///
/// let json = serde_json::to_string(&Transform::Euclidean { shrinkage: 0.1 })?;
/// assert_eq!(json, r#"{"euclidean":{"shrinkage":0.1}}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transform {
  /// Per channel: subtract the mean, divide by the (population) standard deviation; a channel without variance
  /// reads zero.
  ZScore,
  /// Euclidean alignment: each row multiplied by `R^(-1/2)`, `R` the mean over epochs of each epoch's covariance
  /// (its rows' outer products over their count), first shrunk toward its mean eigenvalue by `shrinkage` (0 to 1).
  /// A group's aligned epochs then have identity mean covariance. A channel no epoch of the group has data on keeps a
  /// zero row and column: it enters neither the mean eigenvalue nor the shrinkage, and reads zero once aligned.
  Euclidean {
    /// How far `R` is pulled toward `trace(R) / channels` times the identity on the channels with data, from 0 (not
    /// at all) to 1.
    shrinkage: f64,
  },
}

/// Whether a fit pools every subject or fits each subject on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Per {
  /// One set of parameters for every subject.
  Pool,
  /// One set per subject; an epoch whose subject was not fitted cannot be packed with it.
  Subject,
}

/// What a fit saw, as Verdict names it: the basis a metric computed through the fit is reported on.
///
/// Verdict reports a held-out score on [`TrainSplit`](Self::TrainSplit) or [`Enrollment`](Self::Enrollment) and
/// refuses [`Unsplit`](Self::Unsplit). `Enrollment` covers both a fit on the held-out subject's calibration epochs and
/// one on the very epochs being scored (transductive, as [`Fit::euclidean`] does by default); the fit's roles in its
/// [`FitReport`] tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
  /// Training and validation epochs only: nothing of the held-out subject.
  TrainSplit,
  /// The held-out subject's own epochs too (test or calibration), without their labels.
  Enrollment,
  /// A frame outside any fold: every epoch it holds, so no held-out score may use it.
  Unsplit,
}

/// A fit's spec: the transform, the roles whose epochs it sees, and whether it pools subjects.
///
/// # Examples
///
/// ```
/// use the_view::{Fit, Per, Role, Transform};
///
/// let zscore = Fit::zscore();
/// assert_eq!((zscore.transform(), zscore.roles(), zscore.per()), (Transform::ZScore, &[Role::Train][..], Per::Pool));
///
/// // Alignment per subject needs each subject's own epochs, the held-out one's included.
/// let aligned = Fit::euclidean(0.0);
/// assert_eq!((aligned.roles().len(), aligned.per()), (4, Per::Subject));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fit {
  /// The transform.
  transform: Transform,
  /// The roles whose epochs it sees, sorted, without repeats.
  roles: Vec<Role>,
  /// Pooled or per subject.
  per: Per,
}

impl Fit {
  /// A fit of `transform` on `roles`, pooled or `per` subject.
  #[must_use]
  pub fn new(transform: Transform, roles: &[Role], per: Per) -> Self {
    let mut roles = roles.to_vec();
    roles.sort_unstable();
    roles.dedup();

    Self { transform, roles, per }
  }

  /// A z-score pooled over the training epochs: the [`Basis::TrainSplit`] default.
  #[must_use]
  pub fn zscore() -> Self {
    Self::new(Transform::ZScore, &[Role::Train], Per::Pool)
  }

  /// Euclidean alignment per subject over every role, so the held-out subject is aligned on its own epochs: the
  /// [`Basis::Enrollment`] default. `shrinkage` is as in [`Transform::Euclidean`].
  #[must_use]
  pub fn euclidean(shrinkage: f64) -> Self {
    Self::new(Transform::Euclidean { shrinkage }, &Role::ALL, Per::Subject)
  }

  /// The same fit on `roles`.
  #[must_use]
  pub fn roles_of(self, roles: &[Role]) -> Self {
    Self::new(self.transform, roles, self.per)
  }

  /// The same fit, pooled or per subject.
  #[must_use]
  pub fn per_of(self, per: Per) -> Self {
    Self::new(self.transform, &self.roles, per)
  }

  /// The transform.
  #[must_use]
  pub fn transform(&self) -> Transform {
    self.transform
  }

  /// The roles whose epochs the fit sees, sorted.
  #[must_use]
  pub fn roles(&self) -> &[Role] {
    &self.roles
  }

  /// Pooled or per subject.
  #[must_use]
  pub fn per(&self) -> Per {
    self.per
  }

  /// The producer version the fit's key carries: [`POOLED_ALIGNMENT_VERSION`] for a pooled alignment, which merges
  /// its subjects' stored partials, and [`FIT_VERSION`] for every other fit.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_view::{FIT_VERSION, Fit, POOLED_ALIGNMENT_VERSION, Per};
  ///
  /// assert_eq!(Fit::zscore().per_of(Per::Subject).version(), FIT_VERSION);
  /// assert_eq!(Fit::euclidean(0.0).per_of(Per::Pool).version(), POOLED_ALIGNMENT_VERSION);
  /// ```
  #[must_use]
  pub fn version(&self) -> u32 {
    match self.per {
      Per::Pool if build::merges_partials(self.transform) => POOLED_ALIGNMENT_VERSION,
      Per::Pool | Per::Subject => FIT_VERSION,
    }
  }
}

/// What one group of a fit saw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupReport {
  /// The subject, or `None` for the pooled group.
  pub subject: Option<String>,
  /// Epochs that gave at least one valid row.
  pub epochs: u64,
  /// Valid rows seen.
  pub rows: u64,
  /// Rows skipped as invalid (a non-finite value in a good channel).
  pub skipped: u64,
}

/// What a fit is and saw: written beside its parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitReport {
  /// The spec.
  pub fit: Fit,
  /// What the fit saw, for Verdict.
  pub basis: Basis,
  /// The id of the frame it was fitted in, without its fold: a fit seeing the same epochs in two folds is one fit.
  pub frame: Key,
  /// The channels, in order.
  pub channels: Vec<String>,
  /// The rate of the rows it saw, in Hz.
  pub rate_hz: f64,
  /// Each group, in order.
  pub groups: Vec<GroupReport>,
}

/// A fitted transform, read from its artifact: applied by [`Frame::pack`](crate::Frame::pack) in its own frame only.
#[derive(Debug, Clone)]
pub struct Fitted {
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The frame it was fitted in.
  frame: Key,
  /// What it is and saw.
  report: FitReport,
  /// Each group's subject, or [`UNSET`] for the pooled group.
  groups: Vec<u32>,
  /// Values per row.
  channels: usize,
  /// Each group's shift, `groups x channels`.
  shift: Vec<f32>,
  /// Each group's scale (`groups x channels`) or matrix (`groups x channels x channels`).
  matrix: Vec<f32>,
  /// The bound every output value is held within, when set ([`Fitted::with_clamp`]).
  clamp: Option<f32>,
}

impl Fitted {
  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// The id of the frame it was fitted in, fold included: the only frame it is applied in.
  #[must_use]
  pub fn frame(&self) -> Key {
    self.frame
  }

  /// What it is and saw.
  #[must_use]
  pub fn report(&self) -> &FitReport {
    &self.report
  }

  /// The basis a metric computed through it is reported on.
  #[must_use]
  pub fn basis(&self) -> Basis {
    self.report.basis
  }

  /// Each group's subject (a row of [`Frame::subjects`](crate::Frame::subjects)), or [`UNSET`] for the pooled group.
  #[must_use]
  pub fn groups(&self) -> &[u32] {
    &self.groups
  }

  /// Group `group`'s shift, one value per channel: the means a z-score subtracts; zeros for an alignment.
  #[must_use]
  pub fn shift(&self, group: usize) -> &[f32] {
    &self.shift[group * self.channels..(group + 1) * self.channels]
  }

  /// Group `group`'s scales (`channels`) or row-major matrix (`channels x channels`).
  #[must_use]
  pub fn matrix(&self, group: usize) -> &[f32] {
    let width = self.width();

    &self.matrix[group * width..(group + 1) * width]
  }

  /// Values per group in [`matrix`](Self::matrix).
  fn width(&self) -> usize {
    match self.report.fit.transform {
      Transform::ZScore => self.channels,
      Transform::Euclidean { .. } => self.channels * self.channels,
    }
  }

  /// The group that applies to an epoch of `subject`: the pooled group, or the subject's; `None` if the subject was
  /// not fitted, or its group saw no valid row.
  pub(crate) fn group_of(&self, subject: u32) -> Option<usize> {
    let group = match self.report.fit.per {
      Per::Pool => Some(0),
      Per::Subject => self.groups.binary_search(&subject).ok(),
    }?;

    // A group that saw no valid row has no parameters: its zeros would erase every sample packed through it.
    self
      .report
      .groups
      .get(group)
      .filter(|seen| seen.rows > 0)
      .map(|_| group)
  }

  /// Applies group `group` to one valid row, in place; `scratch` holds a row.
  #[inline]
  pub(crate) fn apply(&self, group: usize, row: &mut [f32], scratch: &mut [f32]) {
    match self.report.fit.transform {
      Transform::ZScore => {
        for ((value, &shift), &scale) in row.iter_mut().zip(self.shift(group)).zip(self.matrix(group)) {
          *value = (*value - shift) * scale;
        }
      }
      Transform::Euclidean { .. } => {
        // `R^(-1/2)` is symmetric, so row j is column j: the product is a sum of rows scaled by the input, whose lanes
        // are independent and vectorise, where a dot product per output is a sequential reduction.
        scratch.copy_from_slice(row);
        row.fill(0.0);

        for (&x, coefficients) in scratch.iter().zip(self.matrix(group).chunks_exact(self.channels)) {
          for (value, &c) in row.iter_mut().zip(coefficients) {
            *value += c * x;
          }
        }
      }
    }

    self.clamp_row(row);
  }

  /// Reads a built fit.
  fn open(dir: &Path, key: Key, outcome: Outcome, frame: Key) -> Result<Self, ViewError> {
    let report: FitReport = read_json(dir, FIT_REPORT)?;
    let channels = report.channels.len();
    let invalid = |what: String| ViewError::Ir(IrError::invalid(dir, what));

    let groups = Npy::open(dir.join(FIT_GROUPS))?.as_slice::<u32>()?.to_vec();

    if groups.len() != report.groups.len() || (report.fit.per == Per::Pool && groups != [UNSET]) {
      return Err(invalid(format!(
        "{FIT_GROUPS} does not match the report's {} groups",
        report.groups.len()
      )));
    }

    let read = |name: &str, width: usize| -> Result<Vec<f32>, ViewError> {
      let values = Npy::open(dir.join(name))?;
      let values = values.as_slice::<f64>()?;

      if values.len() != groups.len() * width {
        return Err(invalid(format!(
          "{name} holds {} values, not {} groups of {width}",
          values.len(),
          groups.len()
        )));
      }

      // Parameters of f32 samples, stored in f64 so the fit loses nothing; applied in f32.
      #[expect(clippy::cast_possible_truncation, reason = "parameters of f32 data, applied in f32")]
      Ok(values.iter().map(|&v| v as f32).collect())
    };

    let shift = read(FIT_SHIFT, channels)?;

    let matrix = match report.fit.transform {
      Transform::ZScore => read(FIT_SCALE, channels)?,
      Transform::Euclidean { .. } => read(FIT_MATRIX, channels * channels)?,
    };

    Ok(Self {
      key,
      outcome,
      frame,
      report,
      groups,
      channels,
      shift,
      matrix,
      clamp: None,
    })
  }
}

#[cfg(test)]
mod tests;
