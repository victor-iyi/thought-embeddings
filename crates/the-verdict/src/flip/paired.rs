//! [`shared_mean_test`]: the whole-subject sign flip of a held-out group's embeddings, paired with the same test of a
//! brain-free floor through the same pipeline, and the reading or refusal that says what it may mean.

use std::fmt;

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Closed};

use super::{FLIP_CLAIM, FlipOptions, Residual, SubjectBlocks, SubjectFlip, subject_sign_flip};
use crate::{ModelFit, VerdictError};

/// What a sign-flip result may be read as, once the brain-free floor has run through the same pipeline.
///
/// # Examples
///
/// See [`shared_mean_test`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum FlipReading {
  /// The embeddings reject and the floor does not: the shared mean is about brain responses (within the claim).
  AboutBrains,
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
  /// assert!(the_verdict::FlipReading::DesignShared.sentence().contains("design-shared"));
  /// ```
  #[must_use]
  pub const fn sentence(self) -> &'static str {
    match self {
      Self::AboutBrains => {
        "about brains: the embeddings share a mean that the brain-free floor, run through the same pipeline, does \
         not show"
      }
      Self::DesignShared => {
        "not about brains: the brain-free floor rejects too, so the rejection may come from design-shared structure \
         (epoch lengths, positions) rather than brain responses"
      }
      Self::NoRejection => "no rejection: nothing shows a shared mean of the embeddings",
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
/// holds the same subjects and stimuli. A rejection reads as about brains only when the floor does not reject.
///
/// # Errors
///
/// As [`subject_sign_flip`], for either test.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{
///   FlipOptions, FlipReading, ModelFit, Residual, SharedMean, SharedMeanRequest, SubjectBlocks, shared_mean_test,
/// };
///
/// // Six subjects share a pattern over four stimuli; the floor shows it reversed in half of them, so shares no mean.
/// let subjects: Vec<String> = (1..=6).map(|s| format!("S{s}")).collect();
/// let pattern = [1.0, -1.0, 2.0, -2.0];
/// let brain: Vec<f64> = (0..6).flat_map(|s| pattern.map(|v| v + 0.01 * f64::from(s))).collect();
/// let floor: Vec<f64> = (0..6).flat_map(|s| pattern.map(|v| if s % 2 == 0 { v } else { -v })).collect();
///
/// let request = SharedMeanRequest {
///   brain: SubjectBlocks { subjects: &subjects, stimuli: 4, dim: 1, values: &brain },
///   floor: SubjectBlocks { subjects: &subjects, stimuli: 4, dim: 1, values: &floor },
///   floor_name: "reversed in half",
///   encoders: &["group-1 encoder"; 6],
///   trained_on: &ModelFit::declared(["S7", "S8", "S9"]),
///   residual: &Residual::Mean,
///   options: FlipOptions::default(),
/// };
///
/// let SharedMean::Tested(report) = shared_mean_test(&request, &Cancel::new())? else { panic!("one encoder") };
/// assert_eq!(report.brain.p, 1.0 / 32.0);
/// assert_eq!(report.reading, FlipReading::AboutBrains, "the floor shares no mean: {}", report.floor);
///
/// // One encoder per subject, as leave-one-subject-out folds give: refused.
/// let folds = SharedMeanRequest { encoders: &["f1", "f2", "f3", "f4", "f5", "f6"], ..request };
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
  let (brain, floor) = rayon::join(
    || subject_sign_flip(&request.brain, request.residual, options, cancel),
    || subject_sign_flip(floor, request.residual, options, cancel),
  );
  let (brain, floor) = (brain?, floor?);

  let reading = match (brain.p <= options.alpha, floor.p <= options.alpha) {
    (false, _) => FlipReading::NoRejection,
    (true, false) => FlipReading::AboutBrains,
    (true, true) => FlipReading::DesignShared,
  };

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
