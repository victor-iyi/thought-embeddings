//! [`shared_mean_test`]: the whole-subject sign flip of a held-out group's embeddings, paired with the same test of a
//! brain-free floor through the same pipeline, and the reading or refusal that says what it may mean.

use std::fmt;

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Closed};

use super::residual::orthonormal;
use super::{FLIP_CLAIM, FlipOptions, Residual, SubjectBlocks, SubjectFlip, checked, flip_with};
use crate::{ModelFit, VerdictError};

// A floor that does not reject says little unless it could have: with `2^(S-1)` patterns its smallest p is
// `2^-(S-1)`, and a floor whose smallest p sits just under alpha rejects only when no flip but the identity reaches
// its sum. A tenth of alpha means it rejects at alpha with at least ten patterns reaching, a moderate effect: at
// alpha 0.05 it takes S >= 9 subjects exactly, or 199 draws or more.
/// The share of alpha a floor's smallest attainable p must reach before its silence is read: at most
/// `alpha * FLOOR_RESOLUTION`.
pub const FLOOR_RESOLUTION: f64 = 0.1;

/// What a sign-flip result may be read as, once the brain-free floor has run through the same pipeline.
///
/// No reading says the shared mean is about brain responses: a floor that does not reject is necessary for that,
/// never sufficient, since it rules out only the structure that floor carries.
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum FlipReading {
  /// The embeddings reject, and the floor, fine enough to reject ([`FLOOR_RESOLUTION`]), does not: the shared mean is
  /// not explained by what that floor carries.
  NotFromFloor,
  /// The embeddings reject and the floor does not, but the floor's smallest attainable p is above
  /// `alpha * FLOOR_RESOLUTION`: its silence is too coarse to read.
  FloorTooCoarse,
  /// Both reject: the rejection may come from structure the design shares across subjects, not from brains.
  DesignShared,
  /// The embeddings do not reject.
  NoRejection,
}

impl FlipReading {
  /// The reading, in a sentence.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::FlipReading;
  ///
  /// assert!(FlipReading::DesignShared.sentence().contains("design-shared"));
  /// assert!(FlipReading::NotFromFloor.sentence().contains("necessary, not sufficient"));
  /// ```
  #[must_use]
  pub const fn sentence(self) -> &'static str {
    match self {
      Self::NotFromFloor => {
        "not from this floor: the embeddings share a mean that the brain-free floor, run through the same pipeline \
         and fine enough to reject, does not show; necessary, not sufficient, for it to be about brain responses"
      }
      Self::FloorTooCoarse => {
        "unread: the brain-free floor does not reject, but its smallest attainable p is above a tenth of alpha, so \
         its silence rules out little"
      }
      Self::DesignShared => {
        "not about brains: the brain-free floor rejects too, so the rejection may come from design-shared structure \
         (epoch lengths, positions) rather than brain responses"
      }
      Self::NoRejection => "no rejection: nothing shows a shared mean of the embeddings",
    }
  }

  /// The reading of the embeddings' test `brain` beside the floor's test `floor`, at `alpha`.
  fn of(brain: &SubjectFlip, floor: &SubjectFlip, alpha: f64) -> Self {
    match (brain.p <= alpha, floor.p <= alpha) {
      (false, _) => Self::NoRejection,
      (true, true) => Self::DesignShared,
      (true, false) if floor.min_p <= alpha * FLOOR_RESOLUTION => Self::NotFromFloor,
      (true, false) => Self::FloorTooCoarse,
    }
  }
}

/// Why no sign-flip claim is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum FlipRefusalKind {
  /// Nothing declares what the encoder was trained on.
  EncoderUndeclared,
  /// The subjects were embedded by different encoders.
  EncodersDiffer,
  /// The encoder was trained on a subject of the group.
  EncoderSawGroup,
  /// The floor's blocks are not the embeddings' subjects and stimuli.
  FloorMismatch,
}

impl FlipRefusalKind {
  /// The reason, in a sentence.
  ///
  /// # Examples
  ///
  /// ```
  /// assert!(the_verdict::FlipRefusalKind::EncodersDiffer.reason().contains("leave-one-subject-out"));
  /// ```
  #[must_use]
  pub const fn reason(self) -> &'static str {
    match self {
      Self::EncoderUndeclared => "nothing declares an encoder that saw none of the group",
      Self::EncodersDiffer => {
        "the subjects were embedded by different encoders (as leave-one-subject-out folds are), so their blocks are \
         not independent under one L"
      }
      Self::EncoderSawGroup => "the encoder was trained on a subject of the group",
      Self::FloorMismatch => "the brain-free floor's blocks are not the same subjects and stimuli",
    }
  }
}

/// A typed refusal of [`shared_mean_test`].
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{} ({detail})", kind.reason())]
pub struct FlipRefusal {
  /// Why.
  pub kind: FlipRefusalKind,
  /// What was found.
  pub detail: String,
}

/// A sign-flip test of embeddings paired with the same test of a brain-free floor through the same pipeline.
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedMeanReport {
  /// The embeddings' test.
  pub brain: SubjectFlip,
  /// The floor's test, on the same subjects, stimuli and `L`.
  pub floor: SubjectFlip,
  /// What the floor is (a noise arm, a shuffled input, a floor's features).
  pub floor_name: String,
  /// The encoder that embedded every subject.
  pub encoder: String,
  /// The level both are read at.
  pub alpha: f64,
  /// What the pair may be read as.
  pub reading: FlipReading,
  /// The claim, [`FLIP_CLAIM`].
  pub claim: String,
}

/// A shared-mean test, or why none is claimed.
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SharedMean {
  /// The paired tests.
  Tested(Box<SharedMeanReport>),
  /// The refusal.
  Refused(FlipRefusal),
}

impl fmt::Display for SharedMean {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Refused(refusal) => write!(f, "shared mean: refused, {refusal}"),
      Self::Tested(report) => write!(
        f,
        "shared mean of the embeddings: {}\n  brain-free floor ({}): {}\n  reading at alpha {}: {}\n  encoder: {}\n  \
         claim: {}",
        report.brain,
        report.floor_name,
        report.floor,
        report.alpha,
        report.reading.sentence(),
        report.encoder,
        report.claim
      ),
    }
  }
}

/// What [`shared_mean_test`] tests.
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Copy, Debug)]
pub struct SharedMeanRequest<'a> {
  /// The embeddings of the held-out group.
  pub brain: SubjectBlocks<'a>,
  /// The brain-free floor's embeddings of the same subjects and stimuli, made by the same pipeline.
  pub floor: SubjectBlocks<'a>,
  /// What the floor is.
  pub floor_name: &'a str,
  /// Each subject's encoder, in `brain.subjects` order.
  pub encoders: &'a [&'a str],
  /// What the encoder was trained on.
  pub trained_on: &'a ModelFit,
  /// The design-only map.
  pub residual: &'a Residual,
  /// The level and the draws.
  pub options: FlipOptions,
}

/// The whole-subject sign flip of a held-out group's embeddings, paired with the same test of a brain-free floor
/// through the same pipeline, read only as far as [`FLIP_CLAIM`] allows.
///
/// It is refused unless one declared encoder, trained on none of the group, embedded every subject, and the floor
/// holds the same subjects and stimuli. A rejection the floor does not share reads [`FlipReading::NotFromFloor`]
/// only when the floor's smallest attainable p is at most `alpha * FLOOR_RESOLUTION`, and even then it is necessary,
/// not sufficient, for the shared mean to be about brain responses. The two tests share one design basis.
///
/// # Errors
///
/// As [`subject_sign_flip`](super::subject_sign_flip), for either test.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{
///   FlipOptions, FlipReading, ModelFit, Residual, SharedMean, SharedMeanRequest, SubjectBlocks, shared_mean_test,
/// };
///
/// // Ten subjects share a pattern over four stimuli; the floor shows it reversed in half of them, so shares no mean.
/// let subjects: Vec<String> = (1..=10).map(|s| format!("S{s}")).collect();
/// let pattern = [1.0, -1.0, 2.0, -2.0];
/// let brain: Vec<f64> = (0..10).flat_map(|s| pattern.map(|v| v + 0.01 * f64::from(s))).collect();
/// let floor: Vec<f64> = (0..10).flat_map(|s| pattern.map(|v| if s % 2 == 0 { v } else { -v })).collect();
///
/// let request = SharedMeanRequest {
///   brain: SubjectBlocks { subjects: &subjects, stimuli: 4, dim: 1, values: &brain },
///   floor: SubjectBlocks { subjects: &subjects, stimuli: 4, dim: 1, values: &floor },
///   floor_name: "reversed in half",
///   encoders: &["group-1 encoder"; 10],
///   trained_on: &ModelFit::declared(["T1", "T2", "T3"]),
///   residual: &Residual::Mean,
///   options: FlipOptions::default(),
/// };
///
/// let SharedMean::Tested(report) = shared_mean_test(&request, &Cancel::new())? else { panic!("one encoder") };
/// assert_eq!(report.brain.p, 1.0 / 512.0);
/// assert_eq!(report.reading, FlipReading::NotFromFloor, "the floor shares no mean: {}", report.floor);
///
/// // Six subjects: the floor's smallest p, 1/32, is above a tenth of alpha, so its silence is not read.
/// let small = SharedMeanRequest {
///   brain: SubjectBlocks { subjects: &subjects[..6], stimuli: 4, dim: 1, values: &brain[..24] },
///   floor: SubjectBlocks { subjects: &subjects[..6], stimuli: 4, dim: 1, values: &floor[..24] },
///   encoders: &["group-1 encoder"; 6],
///   ..request
/// };
/// let SharedMean::Tested(report) = shared_mean_test(&small, &Cancel::new())? else { panic!("one encoder") };
/// assert_eq!(report.reading, FlipReading::FloorTooCoarse);
///
/// // One encoder per subject, as leave-one-subject-out folds give: refused.
/// let folds = SharedMeanRequest { encoders: &["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10"], ..request };
/// assert!(matches!(shared_mean_test(&folds, &Cancel::new())?, SharedMean::Refused(_)));
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn shared_mean_test(request: &SharedMeanRequest<'_>, cancel: &Cancel) -> Result<SharedMean, VerdictError> {
  let refused = |kind: FlipRefusalKind, detail: String| Ok(SharedMean::Refused(FlipRefusal { kind, detail }));
  let subjects = request.brain.subjects;

  let ModelFit::Declared { trained_on } = request.trained_on else {
    return refused(FlipRefusalKind::EncoderUndeclared, "model fit undeclared".into());
  };

  let mut encoders = request.encoders.to_vec();
  encoders.sort_unstable();
  encoders.dedup();

  if request.encoders.len() != subjects.len() || encoders.len() != 1 {
    return refused(
      FlipRefusalKind::EncodersDiffer,
      format!("{} encoders for {} subjects", encoders.len(), subjects.len()),
    );
  }

  if let Some(seen) = subjects
    .iter()
    .find(|subject| trained_on.binary_search(*subject).is_ok())
  {
    return refused(FlipRefusalKind::EncoderSawGroup, format!("trained on {seen}"));
  }

  let floor = &request.floor;

  if floor.subjects != subjects || floor.stimuli != request.brain.stimuli {
    return refused(
      FlipRefusalKind::FloorMismatch,
      format!(
        "{} subjects x {} stimuli against {} x {}",
        floor.subjects.len(),
        floor.stimuli,
        subjects.len(),
        request.brain.stimuli
      ),
    );
  }

  let options = &request.options;

  // Both blocks are checked before the basis is built, so a misshapen block is refused as it is alone; the basis
  // depends on the design alone and is built once for both tests.
  checked(&request.brain)?;
  checked(floor)?;
  cancel.check()?;

  let basis = orthonormal(request.residual, floor.stimuli)?;
  let (brain, floor) = rayon::join(
    || flip_with(&request.brain, request.residual, &basis, options, cancel),
    || flip_with(floor, request.residual, &basis, options, cancel),
  );
  let (brain, floor) = (brain?, floor?);
  let reading = FlipReading::of(&brain, &floor, options.alpha);

  Ok(SharedMean::Tested(Box::new(SharedMeanReport {
    brain,
    floor,
    floor_name: request.floor_name.to_owned(),
    encoder: encoders[0].to_owned(),
    alpha: options.alpha,
    reading,
    claim: FLIP_CLAIM.to_owned(),
  })))
}
