//! A floor's name: [`FloorSpec::name`], the [`FromStr`] that reads back the forms a caller asks for by name, and its
//! printed form.

use std::fmt;
use std::str::FromStr;

use super::{FloorSpec, SignatureKind};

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
