//! The dataset registry (`datasets/registry.toml`), compiled in: every dataset the project knows, with the
//! capabilities each is expected to give once lowered.
//!
//! The file is parsed once per process, on first use.
//!
//! - [`entries`] lists every dataset, in the file's order.
//! - [`entry`] finds one by id.
//! - [`unmet`] compares what the registry expects of a dataset with the capabilities its lowered data really has. So
//!   the file cannot drift from the data silently.
//!
//! # Examples
//!
//! ```
//! use the_data::registry::{self, Status};
//! use the_ir::Capability;
//!
//! let zuco = registry::entry("zuco1")?.ok_or("ZuCo 1.0 is in the registry")?;
//! assert_eq!(zuco.status, Status::Implemented);
//! assert!(registry::entries()?.len() > 1);
//!
//! // Data that has every capability meets every expectation.
//! assert!(registry::unmet("zuco1", &Capability::ALL)?.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(test)]
mod tests;

use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use the_adapter::IngestError;
use the_ir::Capability;

/// The registry as it was when this binary was built.
const REGISTRY: &str = include_str!("../../../../datasets/registry.toml");

/// How far a dataset has come.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
  /// It has an adapter in [`crate::ADAPTERS`].
  Implemented,
  /// It is next: tier 1, with its adapter planned.
  Planned,
  /// Researched and kept for later.
  Candidate,
}

impl Status {
  /// Every status, from the furthest along to the least.
  pub const ALL: [Self; 3] = [Self::Implemented, Self::Planned, Self::Candidate];

  /// The name the registry file uses for this status (its `status` value).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::registry::Status;
  ///
  /// assert_eq!(Status::Implemented.name(), "implemented");
  /// assert_eq!(Status::Candidate.name(), "candidate");
  /// ```
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Implemented => "implemented",
      Self::Planned => "planned",
      Self::Candidate => "candidate",
    }
  }
}

/// One dataset of the registry: the fields a command or a check needs; the file holds the rest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
  /// The id every command, pin and catalogue entry uses (`zuco1`).
  pub id: String,
  /// The full name.
  pub name: String,
  /// How far it has come.
  pub status: Status,
  /// The integration priority: 1 next, 2 secondary, 3 auxiliary.
  pub tier: u8,
  /// The recording technique, as the source states it.
  pub modality: String,
  /// The paradigm, as the source states it; empty when the file gives none.
  #[serde(default)]
  pub paradigm: String,
  /// The stimulus language.
  pub language: String,
  /// Subjects with usable neural data.
  pub subjects: u64,
  /// The capabilities it is expected to give once lowered, by [`Capability::name`]; empty when the file gives none.
  #[serde(default)]
  pub capabilities: Vec<String>,
  /// The design properties it can test (1 to 5); empty when the file gives none.
  #[serde(default)]
  pub properties: Vec<u8>,
  /// Licence and access terms, as the source states them; empty when the file gives none.
  #[serde(default)]
  pub license_and_access: String,
  /// Where it is obtained.
  pub access_url: String,
  /// The adapter that implements it, as its card names it (`the_data::zuco1`); `None` until it is implemented.
  #[serde(default)]
  pub adapter: Option<String>,
}

/// The part of the registry file this crate reads: its `[[dataset]]` tables.
#[derive(Deserialize)]
struct File {
  /// Every `[[dataset]]` table, in file order.
  dataset: Vec<Entry>,
}

/// Parses registry text into its entries, in file order; the parser's message when it does not parse.
fn parse(text: &str) -> Result<Vec<Entry>, String> {
  toml::from_str::<File>(text)
    .map(|file| file.dataset)
    .map_err(|error| error.to_string())
}

/// The compiled-in registry, parsed once per process on first use.
static PARSED: LazyLock<Result<Vec<Entry>, String>> = LazyLock::new(|| parse(REGISTRY));

/// The parsed registry, borrowed for the life of the process.
fn parsed() -> Result<&'static [Entry], IngestError> {
  PARSED.as_deref().map_err(|reason| IngestError::Vendored {
    what: "datasets/registry.toml",
    reason: reason.clone(),
  })
}

/// Every dataset of the registry, in the file's order (tier, then integration order).
///
/// # Errors
///
/// [`IngestError::Vendored`] if the compiled-in registry does not parse, which the registry's own tests rule out.
///
/// # Examples
///
/// ```
/// let entries = the_data::registry::entries()?;
/// assert_eq!(entries[0].tier, 1, "tier 1 comes first");
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn entries() -> Result<Vec<Entry>, IngestError> {
  Ok(parsed()?.to_vec())
}

/// The registry entry of `dataset`, if it has one.
///
/// `dataset` is a dataset id, compared exactly (`zuco1`, not `ZuCo`).
///
/// # Errors
///
/// As [`entries`].
///
/// # Examples
///
/// ```
/// use the_data::registry;
///
/// assert_eq!(registry::entry("zuco1")?.map(|e| e.id), Some("zuco1".to_owned()));
/// assert_eq!(registry::entry("no-such-dataset")?, None);
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn entry(dataset: &str) -> Result<Option<Entry>, IngestError> {
  Ok(parsed()?.iter().find(|entry| entry.id == dataset).cloned())
}

/// The capabilities the registry expects of `dataset` that `computed` lacks, by name, in the registry's order. Empty
/// when it meets them all.
///
/// `computed` is what the dataset's lowered data really has, as the IR computed it. A name the registry lists that is
/// not a [`Capability`] at all is always unmet, so a typo in the file is reported rather than ignored.
///
/// # Errors
///
/// As [`entries`], and [`IngestError::UnknownDataset`] when the registry does not list `dataset`: it expects
/// nothing of it, so an empty list would claim a check that never ran.
///
/// # Examples
///
/// ```
/// use the_adapter::IngestError;
/// use the_data::registry;
/// use the_ir::Capability;
///
/// let unmet = registry::unmet("zuco1", &[Capability::TextSentence])?;
/// assert!(unmet.contains(&"neural.fixation".to_owned()));
/// assert!(!unmet.contains(&"text.sentence".to_owned()));
/// assert!(matches!(registry::unmet("no-such-set", &[]), Err(IngestError::UnknownDataset { .. })));
/// # Ok::<(), IngestError>(())
/// ```
pub fn unmet(dataset: &str, computed: &[Capability]) -> Result<Vec<String>, IngestError> {
  let entry = parsed()?
    .iter()
    .find(|entry| entry.id == dataset)
    .ok_or_else(|| IngestError::UnknownDataset {
      dataset: dataset.to_owned(),
      implemented: crate::IMPLEMENTED,
    })?;

  Ok(missing(&entry.capabilities, computed))
}

/// The names of `expected` that are not capabilities in `computed`, in order; an unknown name counts as missing.
fn missing(expected: &[String], computed: &[Capability]) -> Vec<String> {
  expected
    .iter()
    .filter(|name| Capability::from_name(name).is_none_or(|capability| !computed.contains(&capability)))
    .cloned()
    .collect()
}
