//! Closed sets of names and typed identifiers: the runtime half of `#[derive(Closed)]` and `#[derive(Id)]`.

use std::fmt;

/// A fieldless enum whose variants are a closed set of names; implemented by `#[derive(Closed)]`, never by hand.
///
/// The constants let generic code (a command-line parser, a Python type hint, an error message) list the choices
/// without an instance, and every one is built at compile time.
///
/// # Examples
///
/// ```
/// use the_store::{Closed, Verification};
///
/// /// Every choice of a closed set, as a help line would list them.
/// fn choices<T: Closed>() -> String {
///   format!("{}: {}", T::KIND, T::NAMES.join(", "))
/// }
///
/// assert_eq!(choices::<Verification>(), "verification: hashed, stamped");
/// assert_eq!(Verification::HELP.len(), Verification::NAMES.len());
/// assert_eq!(<Verification as Closed>::from_name("stamped"), Some(Verification::Stamped));
/// ```
pub trait Closed: Copy + Eq + 'static {
  /// Every variant, in declaration order.
  const ALL: &'static [Self];
  /// Every variant's name, in the order of [`Closed::ALL`].
  const NAMES: &'static [&'static str];
  /// What an error calls the type: its name in lowercase words (`split role`), unless the derive was told otherwise.
  const KIND: &'static str;
  /// Every variant's doc summary (the first paragraph of its doc comment, on one line, empty when it has none), in
  /// the order of [`Closed::ALL`]: what a help screen prints beside each name.
  const HELP: &'static [&'static str];

  /// The variant's name.
  fn name(self) -> &'static str;

  /// The variant with this name or one of its aliases, or `None`.
  fn from_name(name: &str) -> Option<Self>;
}

/// A name that is not one of a closed set's: what a derived `FromStr` returns.
///
/// # Examples
///
/// ```
/// use the_store::{UnknownName, Verification};
///
/// let error = "fast".parse::<Verification>().unwrap_err();
/// assert_eq!(error, UnknownName::new::<Verification>("fast"));
/// assert_eq!(error.to_string(), "unknown verification 'fast'; choose one of hashed, stamped");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownName {
  /// The type's [`Closed::KIND`].
  pub kind: &'static str,
  /// The text that named nothing.
  pub found: String,
  /// The names it could have been: [`Closed::NAMES`].
  pub expected: &'static [&'static str],
}

impl UnknownName {
  /// The error for `found`, which names no `T`.
  #[must_use]
  pub fn new<T: Closed>(found: &str) -> Self {
    Self {
      kind: T::KIND,
      found: found.to_owned(),
      expected: T::NAMES,
    }
  }
}

impl fmt::Display for UnknownName {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "unknown {} '{}'; choose one of ", self.kind, self.found)?;

    for (at, name) in self.expected.iter().enumerate() {
      if at > 0 {
        f.write_str(", ")?;
      }

      f.write_str(name)?;
    }

    Ok(())
  }
}

impl std::error::Error for UnknownName {}

/// Text an identifier's validator refused: what a derived `FromStr` or `TryFrom` of an `#[derive(Id)]` returns.
///
/// # Examples
///
/// ```
/// let error = the_store::InvalidId::new("dataset id", "Zu Co", "no spaces");
/// assert_eq!(error.to_string(), "invalid dataset id 'Zu Co': no spaces");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid {kind} '{found}': {reason}")]
pub struct InvalidId {
  /// What the identifier is, in lowercase words (`dataset id`).
  pub kind: &'static str,
  /// The text refused.
  pub found: String,
  /// Why, from the validator.
  pub reason: &'static str,
}

impl InvalidId {
  /// The error for `found`, refused as a `kind` for `reason`.
  #[must_use]
  pub fn new(kind: &'static str, found: &str, reason: &'static str) -> Self {
    Self {
      kind,
      found: found.to_owned(),
      reason,
    }
  }
}

/// What the generated code reaches through `::the_store`, so it needs no dependency of its own.
#[doc(hidden)]
pub mod __private {
  pub use std::borrow::{Cow, ToOwned};
  pub use std::string::String;
}
