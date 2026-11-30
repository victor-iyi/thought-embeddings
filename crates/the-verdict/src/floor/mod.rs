//! Brain-free floors: retrievers that know only a length, a sub-word signature, a brain-free feature or the
//! presentation position, ranked on the same gallery, positives and queries as the score they bound.

mod over;
mod pieces;
mod ridge;
mod sources;

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::AtomicUsize;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

pub use over::{FloorSweep, FloorsOver, FoldFloors, floors_over};
pub use pieces::{PieceCounts, SignatureKind};
pub use ridge::ridge_map;
pub(crate) use ridge::{ridge_solve, transposed};
pub(crate) use sources::Standard;

use crate::rank::{RANKED, Ranking, SCORE_BUDGET_BYTES, rank_counted};
use crate::{Embeddings, Fit, Gallery, GallerySpec, Readings, ScoreSource, TextVectors, VerdictError};

// Thousandths, so a spec stays `Eq` and `Hash`: 1000 is a ridge of 1 on standardised features.
/// The ridge [`FloorSpec::defaults`] gives a features-to-text floor, in thousandths.
pub const DEFAULT_RIDGE: u32 = 1000;

/// A floor: a brain-free score function fed through the same kernel and exclusion rules as the score.
///
/// # Examples
///
/// ```
/// use the_verdict::{FloorInputs, FloorSpec, SignatureKind};
///
/// let defaults = FloorSpec::defaults(&FloorInputs::default());
///
/// assert_eq!(defaults, vec![
///   FloorSpec::Length { tol: 0 },
///   FloorSpec::Length { tol: 1 },
///   FloorSpec::Length { tol: 2 },
///   FloorSpec::Position,
/// ]);
/// assert_eq!(FloorSpec::Signature { kind: SignatureKind::Total }.to_string(), "piece signature (total)");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "floor", rename_all = "snake_case")]
pub enum FloorSpec {
  /// Scores 1 when the candidate's word count is within `tol` of the query's (gallery lengths on a text gallery),
  /// else 0; an unknown length scores 0.
  Length {
    /// The word-count tolerance.
    tol: u32,
  },
  /// Scores 1 when the candidate was presented at the query's own place (its task and position in the recording,
  /// [`Readings::place`]), else 0; an unknown place scores 0, and so does every text.
  ///
  /// When every subject saw the stimuli in one order it finds every positive, which no gallery can stratify away:
  /// a score that does not clear it may be position-locked rather than stimulus-locked.
  Position,
  /// Scores 1 when the candidate's stimulus has the query's sub-word piece signature, else 0.
  Signature {
    /// Which signature.
    kind: SignatureKind,
  },
  /// Cosine on a brain-free per-reading vector, standardised with a mean and deviation fitted on the train split.
  Features {
    /// The feature set's name in [`FloorInputs::features`].
    name: String,
  },
  /// A ridge map from a brain-free per-reading vector to the text vectors, fitted on the train split, then scored
  /// against a text gallery exactly as the model is.
  ///
  /// The features are standardised as [`FloorSpec::Features`] does; the map
  /// `W = (F^T F + ridge I)^-1 F^T T` takes the train readings' features `F` to their texts' vectors `T`, and each
  /// query's `F W` is ranked by cosine against the gallery's texts.
  FeaturesToText {
    /// The feature set's name in [`FloorInputs::features`].
    name: String,
    /// The ridge, in thousandths.
    ridge: u32,
  },
}

impl FloorSpec {
  /// The floors every scorecard lists: length at tolerance 0, 1 and 2, the presentation position, each piece
  /// signature when piece counts are given, and for each named feature set its features floor and, when it carries
  /// text targets, its features-to-text floor (ridge [`DEFAULT_RIDGE`]); [`defaults_for`](Self::defaults_for) keeps
  /// the ones that run on a gallery.
  ///
  /// A feature set without targets cannot be mapped to texts, so its features-to-text floor is left out rather than
  /// listed and refused, which would fail the whole card; a report names it among its missing floors.
  #[must_use]
  pub fn defaults(inputs: &FloorInputs<'_>) -> Vec<Self> {
    let mut floors: Vec<Self> = [0, 1, 2].into_iter().map(|tol| Self::Length { tol }).collect();

    floors.push(Self::Position);

    if inputs.pieces.is_some() {
      floors.extend(SignatureKind::ALL.into_iter().map(|kind| Self::Signature { kind }));
    }

    for features in &inputs.features {
      floors.push(Self::Features {
        name: features.name.clone(),
      });

      if features.targets.is_some() {
        floors.push(Self::FeaturesToText {
          name: features.name.clone(),
          ridge: DEFAULT_RIDGE,
        });
      }
    }

    floors
  }
}

impl FloorSpec {
  /// [`FloorSpec::defaults`] without the floors that are vacuous on `gallery`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{FloorInputs, FloorSpec, GallerySpec};
  ///
  /// // Bins of 3 words: a length floor of tolerance 2 or more matches every candidate of a bin.
  /// let floors = FloorSpec::defaults_for(GallerySpec::CrossReaderLengthBand { tol: 1 }, &FloorInputs::default());
  /// assert_eq!(floors, vec![FloorSpec::Length { tol: 0 }, FloorSpec::Length { tol: 1 }, FloorSpec::Position]);
  ///
  /// // Texts were never presented in an order of their own.
  /// assert!(!FloorSpec::defaults_for(GallerySpec::Text, &FloorInputs::default()).contains(&FloorSpec::Position));
  /// ```
  #[must_use]
  pub fn defaults_for(gallery: GallerySpec, inputs: &FloorInputs<'_>) -> Vec<Self> {
    let mut floors = Self::defaults(inputs);

    floors.retain(|floor| !floor.is_vacuous_on(gallery));

    floors
  }

  /// Whether this floor cannot tell candidates apart on `gallery`: a length floor whose tolerance spans the
  /// gallery's length bin (`2 band` words) scores every candidate of the bin 1, so it ties them all and equals
  /// chance. A features or position floor on a text gallery (its candidates are texts, not readings) and a
  /// features-to-text floor on a reader gallery (its candidates are readings, not texts) have no candidate to score.
  #[must_use]
  pub fn is_vacuous_on(&self, gallery: GallerySpec) -> bool {
    match (self, gallery.band()) {
      (Self::Length { tol }, Some(band)) => *tol >= 2 * band,
      (Self::Features { .. } | Self::Position, _) => gallery.is_text(),
      (Self::FeaturesToText { .. }, _) => !gallery.is_text(),
      _ => false,
    }
  }
}

/// The floors [`FloorSpec`]'s [`FromStr`] reads; a tolerance or a signature kind follows the colon.
pub const FLOOR_FORMS: &str = "length:TOL, position or signature:total|multiset|profile";

impl FloorSpec {
  /// The floor's name: `length:TOL`, `position`, `signature:KIND`, `features:NAME` or
  /// `features_to_text:NAME:RIDGE`.
  ///
  /// [`FromStr`] reads back the length, position and signature forms, the floors a caller can ask for by name.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{FloorSpec, SignatureKind};
  ///
  /// let floor = FloorSpec::Signature { kind: SignatureKind::Multiset };
  ///
  /// assert_eq!(floor.name(), "signature:multiset");
  /// assert_eq!(floor.name().parse(), Ok(floor));
  /// assert_eq!("length:2".parse(), Ok(FloorSpec::Length { tol: 2 }));
  /// assert_eq!("position".parse(), Ok(FloorSpec::Position));
  /// ```
  #[must_use]
  pub fn name(&self) -> String {
    match self {
      Self::Length { tol } => format!("length:{tol}"),
      Self::Position => "position".to_owned(),
      Self::Signature { kind } => format!("signature:{kind}"),
      Self::Features { name } => format!("features:{name}"),
      Self::FeaturesToText { name, ridge } => format!("features_to_text:{name}:{ridge}"),
    }
  }
}

/// A floor name [`FloorSpec`]'s [`FromStr`] cannot read.
///
/// # Examples
///
/// ```
/// use the_verdict::FloorSpec;
///
/// let error = "signature:bag".parse::<FloorSpec>().unwrap_err();
/// assert_eq!(
///   error.to_string(),
///   r#"floor "signature:bag" has an unknown signature "bag"; choose one of total, multiset, profile"#
/// );
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FloorNameError {
  /// Not one of [`FLOOR_FORMS`].
  #[error("unknown floor {0:?}; use {FLOOR_FORMS}")]
  Unknown(String),
  /// A length floor whose tolerance is not a whole number.
  #[error("floor {text:?} needs a whole number of words as its tolerance, not {tol:?}")]
  Tolerance {
    /// The floor's name.
    text: String,
    /// What stood for the tolerance.
    tol: String,
  },
  /// A signature floor of an unknown kind.
  #[error("floor {text:?} has an unknown signature {kind:?}; choose one of total, multiset, profile")]
  Signature {
    /// The floor's name.
    text: String,
    /// What stood for the kind.
    kind: String,
  },
}

impl FromStr for FloorSpec {
  type Err = FloorNameError;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    if text == "position" {
      return Ok(Self::Position);
    }

    match text.split_once(':') {
      Some(("length", tol)) => tol
        .parse()
        .map(|tol| Self::Length { tol })
        .map_err(|_| FloorNameError::Tolerance {
          text: text.to_owned(),
          tol: tol.to_owned(),
        }),
      Some(("signature", kind)) => SignatureKind::from_name(kind)
        .map(|kind| Self::Signature { kind })
        .ok_or_else(|| FloorNameError::Signature {
          text: text.to_owned(),
          kind: kind.to_owned(),
        }),
      _ => Err(FloorNameError::Unknown(text.to_owned())),
    }
  }
}

impl fmt::Display for FloorSpec {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Length { tol } => write!(f, "length +-{tol}"),
      Self::Position => f.write_str("presentation position"),
      Self::Signature { kind } => write!(f, "piece signature ({kind})"),
      Self::Features { name } => write!(f, "features `{name}`"),
      Self::FeaturesToText { name, ridge } => {
        write!(
          f,
          "features `{name}` mapped to text (ridge {}.{:03})",
          ridge / 1000,
          ridge % 1000
        )
      }
    }
  }
}

/// A brain-free per-reading feature set: one row per reading of the [`Readings`] the gallery was built from, NaN
/// where a value is missing.
#[derive(Clone, Debug)]
pub struct NamedFeatures<'a> {
  /// The name a [`FloorSpec::Features`] or [`FloorSpec::FeaturesToText`] refers to.
  pub name: String,
  /// The values, one row per reading.
  pub values: &'a Embeddings,
  /// The texts a features-to-text floor maps the values to; `None` refuses that floor.
  pub targets: Option<TextTargets<'a>>,
}

/// The text side of a features-to-text floor: which text each reading read, and every text's vector.
#[derive(Clone, Copy, Debug)]
pub struct TextTargets<'a> {
  /// The readings the features' rows are: a train reading's target is its stimulus's vector.
  pub readings: &'a Readings,
  /// One vector per text, found by content id: the train readings' texts and the gallery's.
  pub texts: &'a TextVectors,
}

/// Too few train readings read a text for a features-to-text map to fit its features.
///
/// # Examples
///
/// ```
/// let error = the_verdict::TooFewTexts { fitted: 3, dim: 136 };
/// assert_eq!(
///   error.to_string(),
///   "3 train readings with a text cannot fit 136 features; a map needs more readings than features"
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{fitted} train readings with a text cannot fit {dim} features; a map needs more readings than features")]
pub struct TooFewTexts {
  /// The train readings that read a text.
  pub fitted: usize,
  /// The features the map would fit.
  pub dim: usize,
}

/// The train readings a features-to-text floor fits its map on: those of `train` that read a text.
///
/// A caller that lists the floor can ask this first, so a fold too small for the map leaves it out instead of
/// failing every card.
///
/// # Errors
///
/// [`TooFewTexts`] when fewer of them read a text than there are features (`dim`).
pub fn features_to_text_rows(readings: &Readings, train: &[usize], dim: usize) -> Result<Vec<usize>, TooFewTexts> {
  // A train reading without a stimulus has no target.
  let fitted: Vec<usize> = train
    .iter()
    .copied()
    .filter(|&row| readings.stimulus(row) != 0)
    .collect();

  if fitted.len() < dim {
    return Err(TooFewTexts {
      fitted: fitted.len(),
      dim,
    });
  }

  Ok(fitted)
}

/// What the floors beyond length need.
#[derive(Clone, Debug, Default)]
pub struct FloorInputs<'a> {
  /// Sub-word piece counts per stimulus, for the signature floors.
  pub pieces: Option<&'a PieceCounts>,
  /// Feature sets, for the feature floors.
  pub features: Vec<NamedFeatures<'a>>,
}

/// Ranks `gallery` by the floor `spec`, at the scorecard's cut-offs.
///
/// # Errors
///
/// [`VerdictError::Floor`] when the floor cannot run here: a signature floor without piece counts, a feature floor
/// whose features are missing, misshapen, on a text gallery, or without a train-split fit, a features-to-text floor
/// on a reader gallery, without a train-split fit or text targets, with fewer train readings than features or a text
/// without a vector; [`VerdictError::FitSawQueries`] when a feature floor's train split holds a query or a gallery
/// reading of a query subject. Otherwise the errors of [`rank`](crate::rank).
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, ReadingColumns, Readings, floor_ranking};
///
/// // Three texts of lengths 5, 5 and 9: the length floor cannot tell the first two apart.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0; 3],
///   task: vec![0; 3],
///   stimulus: vec![1, 2, 3],
///   length: vec![5, 5, 9],
///   recording: None,
/// })?;
/// let texts = [1, 2, 3];
/// let lengths = Gallery::text_lengths(&readings, &texts);
/// let gallery = Gallery::text(GallerySpec::Text, &readings, &readings.all_rows(), &texts, &lengths)?;
///
/// let floor = floor_ranking(&FloorSpec::Length { tol: 0 }, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new())?;
///
/// assert_eq!(floor.rank, vec![1.5, 1.5, 1.0]);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn floor_ranking(
  spec: &FloorSpec,
  gallery: &Gallery,
  inputs: &FloorInputs<'_>,
  fit: &Fit,
  cancel: &Cancel,
) -> Result<Ranking, VerdictError> {
  floor_ranking_counted(spec, gallery, inputs, fit, cancel, &AtomicUsize::new(0))
}

/// [`floor_ranking`], adding one to `passes` for each query whose candidates it lists.
pub(crate) fn floor_ranking_counted(
  spec: &FloorSpec,
  gallery: &Gallery,
  inputs: &FloorInputs<'_>,
  fit: &Fit,
  cancel: &Cancel,
  passes: &AtomicUsize,
) -> Result<Ranking, VerdictError> {
  rank_counted(
    gallery,
    &*source(spec, gallery, inputs, fit)?,
    &RANKED,
    cancel,
    SCORE_BUDGET_BYTES,
    passes,
  )
}

/// The score source of floor `spec` on `gallery`: what [`floor_ranking`] ranks, built without ranking it.
///
/// # Errors
///
/// The refusals of [`floor_ranking`] ([`VerdictError::Floor`], [`VerdictError::FitSawQueries`]), in the same order
/// with the same messages.
pub(crate) fn source(
  spec: &FloorSpec,
  gallery: &Gallery,
  inputs: &FloorInputs<'_>,
  fit: &Fit,
) -> Result<Box<dyn ScoreSource>, VerdictError> {
  let refuse = |reason: &str| VerdictError::Floor {
    floor: spec.to_string(),
    reason: reason.to_owned(),
  };

  match spec {
    FloorSpec::Length { tol } => Ok(Box::new(sources::Length::new(gallery, *tol))),
    FloorSpec::Position => Ok(Box::new(sources::Position::new(gallery))),
    FloorSpec::Signature { kind } => {
      let pieces = inputs.pieces.ok_or_else(|| refuse("no piece counts were given"))?;

      Ok(Box::new(sources::Signature::new(gallery, pieces, *kind)))
    }
    FloorSpec::Features { name } => {
      if gallery.spec().is_text() {
        return Err(refuse(
          "features are per reading, and the candidates of a text gallery are texts",
        ));
      }

      let Fit::TrainSplit { rows } = fit else {
        return Err(refuse(
          "features are standardised on a train split, and the fit is not one",
        ));
      };

      // The standardisation must not have seen what it ranks.
      fit.check_gallery(gallery)?;

      let features = inputs
        .features
        .iter()
        .find(|features| &features.name == name)
        .ok_or_else(|| refuse("no feature set of that name was given"))?;
      let source = sources::features(gallery, features.values, rows).map_err(|error| refuse(&error.to_string()))?;

      Ok(Box::new(source))
    }
    FloorSpec::FeaturesToText { name, ridge } => {
      if !gallery.spec().is_text() {
        return Err(refuse(
          "the map's candidates are texts, and the candidates of a reader gallery are readings",
        ));
      }

      let Fit::TrainSplit { rows } = fit else {
        return Err(refuse(
          "features are standardised on a train split, and the fit is not one",
        ));
      };

      // Neither the standardisation nor the map may have seen what it ranks.
      fit.check_gallery(gallery)?;

      let features = inputs
        .features
        .iter()
        .find(|features| &features.name == name)
        .ok_or_else(|| refuse("no feature set of that name was given"))?;
      let targets = features
        .targets
        .ok_or_else(|| refuse("no text targets were given with the features"))?;
      let ridge = f64::from(*ridge) / 1000.0;
      let source = sources::features_to_text(gallery, features.values, &targets, rows, ridge)
        .map_err(|error| refuse(&error.to_string()))?;

      Ok(Box::new(source))
    }
  }
}
