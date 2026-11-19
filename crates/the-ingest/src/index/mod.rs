//! The source index of a dataset, pinned as `source.<dataset>`.
//!
//! It holds one record per unit: the unit's source files by content, its native artifact, and its parity against an
//! independent reader.
//!
//! Later phases read a dataset's source only through [`verified_source`]. That gate refuses a source unless every
//! unit passed its parity check. The Python package applies the same gate through [`require_verified`].
//!
//! # Examples
//!
//! ```
//! use the_ingest::{IngestError, ParityState, require_verified, source_pin};
//!
//! assert_eq!(source_pin("demo"), "source.demo");
//!
//! // One unit never checked: the source is not verified, and the error names it.
//! let units = [("a.mat", ParityState::Pass), ("b.mat", ParityState::Unchecked)];
//! let error = require_verified(true, units).unwrap_err();
//! assert!(matches!(error, IngestError::Unverified { unchecked, .. } if unchecked == ["b.mat"]));
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_store::{Key, Store};

use crate::util::read_json;
use the_adapter::IngestError;

/// Artifact kind of a source index (`ingest.source`).
pub(crate) const SOURCE_KIND: &str = "ingest.source";

/// The source index artifact's one file, the [`SourceIndex`] as pretty JSON.
pub(crate) const SOURCE_FILE: &str = "source.json";

/// The pin naming dataset `dataset`'s current source index: `source.<dataset>`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ingest::source_pin("alice-eeg"), "source.alice-eeg");
/// ```
#[must_use]
pub fn source_pin(dataset: &str) -> String {
  format!("source.{dataset}")
}

// Defined beside `Dataset::pinned` in the IR, so readers that must not reach the engine find datasets by the same
// name; re-exported here for the engine's callers.
pub use the_ir::dataset_pin;

/// How a unit's parity stands, with the evidence: stored in the source index as `{"state": "pass", ...}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ParityStatus {
  /// No reference digest was compared yet.
  Unchecked,
  /// Every pattern matched the reference.
  Pass {
    /// The parity artifact holding the comparison's report.
    key: Key,
    /// Patterns compared (every one matched).
    patterns: u64,
  },
  /// Some pattern did not match.
  Fail {
    /// The parity artifact holding the comparison's report.
    key: Key,
    /// Patterns compared, matched or not.
    patterns: u64,
    /// Patterns that did not match (at least one).
    mismatched: u64,
  },
}

/// A unit's parity outcome without its evidence: all the gate decides on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityState {
  /// No reference digest was compared yet.
  Unchecked,
  /// Every pattern matched the reference.
  Pass,
  /// Some pattern did not match.
  Fail,
}

impl std::str::FromStr for ParityState {
  type Err = IngestError;

  /// Reads `unchecked`, `pass` or `fail`, the state names the source index stores (case-sensitive).
  ///
  /// # Errors
  ///
  /// [`IngestError::UnknownParityState`] for any other text.
  fn from_str(text: &str) -> Result<Self, Self::Err> {
    match text {
      "unchecked" => Ok(Self::Unchecked),
      "pass" => Ok(Self::Pass),
      "fail" => Ok(Self::Fail),
      other => Err(IngestError::UnknownParityState(other.to_owned())),
    }
  }
}

impl ParityStatus {
  /// The outcome alone, as the gate reads it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::{ParityState, ParityStatus};
  ///
  /// assert_eq!(ParityStatus::Unchecked.state(), ParityState::Unchecked);
  /// ```
  #[must_use]
  pub fn state(&self) -> ParityState {
    match self {
      Self::Unchecked => ParityState::Unchecked,
      Self::Pass { .. } => ParityState::Pass,
      Self::Fail { .. } => ParityState::Fail,
    }
  }

  /// The parity artifact, if a check ran (`None` while unchecked).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::ParityStatus;
  /// use the_store::Key;
  ///
  /// let report = Key::from_bytes([7; 32]);
  /// let passed = ParityStatus::Pass { key: report, patterns: 12 };
  ///
  /// assert_eq!(passed.key(), Some(report));
  /// assert_eq!(ParityStatus::Unchecked.key(), None);
  /// ```
  #[must_use]
  pub fn key(&self) -> Option<Key> {
    match self {
      Self::Unchecked => None,
      Self::Pass { key, .. } | Self::Fail { key, .. } => Some(*key),
    }
  }
}

/// One source file of a unit, by content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
  /// Its path relative to the source folder, `/`-separated.
  pub path: String,
  /// BLAKE3 of its bytes: what the native artifact's recipe is keyed by.
  pub blake3: Key,
  /// Its size in bytes.
  pub bytes: u64,
}

/// One unit of the source index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRecord {
  /// The unit's name, unique within the dataset; the reference digest of a unit `<stem>.<ext>` is `<stem>.json`.
  pub name: String,
  /// The subject the unit records, as the dataset codes it.
  pub subject: String,
  /// The session, if the dataset has several.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub session: Option<String>,
  /// The task, if the dataset has several.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub task: Option<String>,
  /// Its source files, in the order the adapter lists them.
  pub sources: Vec<SourceRecord>,
  /// The native artifact, if the adapter parses natively.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub native: Option<Key>,
  /// Group hash of each column group of the native artifact: what the lowering takes as input.
  #[serde(default)]
  pub groups: BTreeMap<String, Key>,
  /// Bytes per column group of the native artifact: the sizes of the files under the group's prefix.
  #[serde(default)]
  pub bytes: BTreeMap<String, u64>,
  /// The adapter's summary of the native artifact (counts), `null` if it gives none.
  #[serde(default)]
  pub summary: serde_json::Value,
  /// The digest of the native artifact, once one was computed for a parity check.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub digest: Option<Key>,
  /// The parity check against the reference digest.
  pub parity: ParityStatus,
}

impl UnitRecord {
  /// The total size of its source files in bytes.
  ///
  /// # Examples
  ///
  /// See the [`SourceIndex`] example.
  #[must_use]
  pub fn source_bytes(&self) -> u64 {
    self.sources.iter().map(|s| s.bytes).sum()
  }
}

/// A dataset's source index: one record per unit, sorted by name.
///
/// # Examples
///
/// An index as [`build`](crate::build) writes it for two units, one of them checked since:
///
/// ```
/// use the_ingest::{IngestError, ParityStatus, SourceIndex};
///
/// let index: SourceIndex = serde_json::from_value(serde_json::json!({
///   "dataset": "demo",
///   "verified": false,
///   "units": [
///     {
///       "name": "S1.csv", "subject": "S1",
///       "sources": [{ "path": "S1.csv", "blake3": "11".repeat(32), "bytes": 38 }],
///       "parity": { "state": "pass", "key": "22".repeat(32), "patterns": 4 },
///     },
///     {
///       "name": "S2.csv", "subject": "S2",
///       "sources": [{ "path": "S2.csv", "blake3": "33".repeat(32), "bytes": 21 }],
///       "parity": { "state": "unchecked" },
///     },
///   ],
/// }))?;
///
/// // Units are found by name; a unit's size is the sum of its source files.
/// let first = index.unit("S1.csv").ok_or("S1 is indexed")?;
/// assert_eq!(first.source_bytes(), 38);
/// assert!(matches!(first.parity, ParityStatus::Pass { patterns: 4, .. }));
/// assert!(index.unit("S9.csv").is_none());
///
/// // One unit was never checked, so the index is not verified, and the gate names it.
/// assert!(!index.all_pass());
/// let refused = index.require_verified().unwrap_err();
/// assert!(matches!(refused, IngestError::Unverified { unchecked, .. } if unchecked == ["S2.csv"]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceIndex {
  /// The dataset id.
  pub dataset: String,
  /// The native artifact kind, if the adapter parses natively.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub native: Option<String>,
  /// Whether every unit passed its parity check when the index was published: the gate later phases require.
  pub verified: bool,
  /// The units, sorted by name ([`SourceIndex::unit`] relies on it).
  pub units: Vec<UnitRecord>,
}

impl SourceIndex {
  /// Whether every unit passed its parity check (true of an index with no units).
  ///
  /// # Examples
  ///
  /// See the [`SourceIndex`] example.
  #[must_use]
  pub fn all_pass(&self) -> bool {
    self.units.iter().all(|u| matches!(u.parity, ParityStatus::Pass { .. }))
  }

  /// The unit named `name`, found by binary search over the name-sorted units.
  ///
  /// # Examples
  ///
  /// See the [`SourceIndex`] example.
  #[must_use]
  pub fn unit(&self, name: &str) -> Option<&UnitRecord> {
    self
      .units
      .binary_search_by(|u| u.name.as_str().cmp(name))
      .ok()
      .map(|i| &self.units[i])
  }

  /// The gate every consumer of the source calls: an error unless every unit passed its parity check.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unverified`] if the index is not marked verified or a unit's parity is unchecked or failed.
  ///
  /// # Examples
  ///
  /// See the [`SourceIndex`] example.
  pub fn require_verified(&self) -> Result<(), IngestError> {
    require_verified(
      self.verified,
      self.units.iter().map(|u| (u.name.as_str(), u.parity.state())),
    )
  }
}

// One definition for every host: the Python package calls this too, so its gate never drifts from Rust's.
/// The gate over each unit's name and parity state: an error unless `verified` and every unit passed.
///
/// # Arguments
///
/// * `verified` - the index's own `verified` flag.
/// * `units` - each unit's name and parity state, in the order the error should list them.
///
/// # Errors
///
/// [`IngestError::Unverified`], listing the unchecked and failed units, unless `verified` is set and every unit
/// passed. A verified index with no units passes.
///
/// # Examples
///
/// ```
/// use the_ingest::{ParityState, require_verified};
///
/// assert!(require_verified(true, [("a.mat", ParityState::Pass)]).is_ok());
/// assert!(require_verified(false, [("a.mat", ParityState::Pass)]).is_err());
/// ```
pub fn require_verified<'a>(
  verified: bool,
  units: impl IntoIterator<Item = (&'a str, ParityState)>,
) -> Result<(), IngestError> {
  let mut unchecked = Vec::new();
  let mut failed = Vec::new();

  for (name, state) in units {
    match state {
      ParityState::Unchecked => unchecked.push(name.to_owned()),
      ParityState::Fail => failed.push(name.to_owned()),
      ParityState::Pass => {}
    }
  }

  if verified && unchecked.is_empty() && failed.is_empty() {
    return Ok(());
  }

  Err(IngestError::Unverified { unchecked, failed })
}

/// The pinned source index of `dataset` and its key, if one is pinned, verified or not.
///
/// A pin whose artifact is gone, or failed verification and was quarantined, is [`IngestError::LostIndex`], not
/// `None`: "never built" and "built but lost" call for different answers.
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pinned artifact is gone or quarantined, [`IngestError::Store`] if the store
/// fails, and [`IngestError::Io`] or [`IngestError::Json`] if the index cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::pinned_source;
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path())?;
///
/// // Nothing was built into this store: no source index is pinned, which is not an error.
/// assert!(pinned_source(&store, "demo")?.is_none());
/// # Ok(())
/// # }
/// ```
pub fn pinned_source(store: &Store, dataset: &str) -> Result<Option<(Key, SourceIndex)>, IngestError> {
  let Some(key) = store.pinned(&source_pin(dataset))? else {
    return Ok(None);
  };

  let Some(artifact) = store.get(&key)? else {
    return Err(IngestError::LostIndex(key));
  };

  Ok(Some((key, read_json(&artifact.path(SOURCE_FILE)?)?)))
}

/// The pinned source index of `dataset`, only if every unit passed its parity check: what later phases read.
///
/// [`verify`](crate::verify)'s example shows the gate refusing a source that was only built, and passing it once it
/// was checked.
///
/// # Errors
///
/// [`IngestError::NotBuilt`] if no index is pinned and [`IngestError::Unverified`] if it is not verified; else as
/// [`pinned_source`].
///
/// # Examples
///
/// ```
/// use the_ingest::{IngestError, verified_source};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path())?;
///
/// // A later phase asks for a dataset nobody built: the error says which, and what to run.
/// let error = verified_source(&store, "demo").unwrap_err();
/// assert!(matches!(&error, IngestError::NotBuilt(dataset) if dataset == "demo"));
/// assert!(error.to_string().contains("the ingest build --dataset demo"));
/// # Ok(())
/// # }
/// ```
pub fn verified_source(store: &Store, dataset: &str) -> Result<(Key, SourceIndex), IngestError> {
  let Some((key, index)) = pinned_source(store, dataset)? else {
    return Err(IngestError::NotBuilt(dataset.to_owned()));
  };

  index.require_verified()?;

  Ok((key, index))
}

#[cfg(test)]
mod tests;
