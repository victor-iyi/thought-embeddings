//! The licence each registry entry carries, and the allow-list it is checked against.
//!
//! A model with a permissive licence is used freely. A share-alike one is allowed and flagged. One whose licence is
//! non-commercial or unknown is refused unless its name is on the list of models the owner accepted.

use crate::HubError;
use crate::source::{LicenseClass, ModelEntry};

/// SPDX identifiers (lowercase) of licences that ask for nothing beyond attribution.
const PERMISSIVE: &[&str] = &[
  "mit",
  "apache-2.0",
  "bsd-2-clause",
  "bsd-3-clause",
  "isc",
  "unlicense",
  "cc0-1.0",
  "cc-by-4.0",
  "cc-by-3.0",
  "zlib",
  "bsl-1.0",
];

/// What the gate decided for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
  /// The licence is permissive.
  Open,
  /// The licence is share-alike: allowed, and every card that lists the model says so.
  Flagged,
  /// The licence needs acceptance, and the owner accepted it.
  Accepted,
}

/// The class of an SPDX licence identifier; an identifier this list does not know is [`LicenseClass::Unknown`].
///
/// # Examples
///
/// ```
/// use the_hub::licence::classify;
/// use the_hub::source::LicenseClass;
///
/// assert_eq!(classify("MIT"), LicenseClass::Permissive);
/// assert_eq!(classify("cc-by-sa-4.0"), LicenseClass::ShareAlike);
/// assert_eq!(classify("cc-by-nc-4.0"), LicenseClass::NonCommercial);
/// assert_eq!(classify("other"), LicenseClass::Unknown);
/// ```
#[must_use]
pub fn classify(spdx: &str) -> LicenseClass {
  let id = spdx.trim().to_ascii_lowercase();

  if id.contains("-nc") || id.contains("non-commercial") || id.contains("noncommercial") {
    LicenseClass::NonCommercial
  } else if id.contains("-sa") || id.contains("gpl") || id == "mpl-2.0" || id == "eupl-1.2" {
    LicenseClass::ShareAlike
  } else if PERMISSIVE.contains(&id.as_str()) {
    LicenseClass::Permissive
  } else {
    LicenseClass::Unknown
  }
}

/// The strictest of several classes; permissive when there are none.
///
/// # Examples
///
/// ```
/// use the_hub::licence::strictest;
/// use the_hub::source::LicenseClass::{NonCommercial, Permissive, ShareAlike};
///
/// assert_eq!(strictest([Permissive, NonCommercial, ShareAlike]), NonCommercial);
/// assert_eq!(strictest([]), Permissive);
/// ```
#[must_use]
pub fn strictest(classes: impl IntoIterator<Item = LicenseClass>) -> LicenseClass {
  classes.into_iter().max().unwrap_or(LicenseClass::Permissive)
}

/// Whether `entry` may be used, given the names of the models whose licence the owner accepted.
///
/// # Errors
///
/// [`HubError::LicenceNotAccepted`] if the licence is non-commercial or unknown and `accepted` does not name the
/// model.
///
/// # Examples
///
/// ```
/// use the_hub::licence::{Gate, check};
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// assert_eq!(check(entry, &[])?, Gate::Open);
/// # Ok::<(), the_hub::HubError>(())
/// ```
pub fn check(entry: &ModelEntry, accepted: &[String]) -> Result<Gate, HubError> {
  match entry.card.license_class {
    LicenseClass::Permissive => Ok(Gate::Open),
    LicenseClass::ShareAlike => Ok(Gate::Flagged),
    class @ (LicenseClass::NonCommercial | LicenseClass::Unknown) => {
      if accepted.iter().any(|name| name == &entry.name) {
        Ok(Gate::Accepted)
      } else {
        Err(HubError::LicenceNotAccepted {
          name: entry.name.clone(),
          license: entry.card.license.clone(),
          class: class.name(),
        })
      }
    }
  }
}
