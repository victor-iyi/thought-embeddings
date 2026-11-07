//! The source index of a dataset: one record per unit (its source files by content, its native artifact, its parity
//! against an independent reader), pinned as `source.<dataset>`.
//!
//! Later phases read a dataset's source only through [`verified_source`], the gate that refuses a source whose every
//! unit has not passed its parity check. The Python package applies the same gate through [`require_verified`].
//!
//! # Examples
//!
//! ```
//! use the_ingest::{IngestError, ParityState, require_verified, source_pin};
//!
//! assert_eq!(source_pin("zuco1"), "source.zuco1");
//!
//! // One unit never checked: the source is not verified, and the error names it.
//! let units = [("a.mat", ParityState::Pass), ("b.mat", ParityState::Unchecked)];
//! let error = require_verified(true, units).unwrap_err();
//! assert!(matches!(error, IngestError::Unverified { unchecked, .. } if unchecked == ["b.mat"]));
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_store::{Key, Store};

use crate::jobs::read_json;
use the_adapter::IngestError;

/// Artifact kind of a source index (`ingest.source`).
pub const SOURCE_KIND: &str = "ingest.source";

/// The source index artifact's one file, the [`SourceIndex`] as pretty JSON.
pub const SOURCE_FILE: &str = "source.json";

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

/// The pin naming dataset `dataset`'s current THE-IR index: `dataset.<dataset>`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ingest::dataset_pin("alice-eeg"), "dataset.alice-eeg");
/// ```
#[must_use]
pub fn dataset_pin(dataset: &str) -> String {
  format!("dataset.{dataset}")
}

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
  #[must_use]
  pub fn source_bytes(&self) -> u64 {
    self.sources.iter().map(|s| s.bytes).sum()
  }
}

/// A dataset's source index: one record per unit, sorted by name.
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
  #[must_use]
  pub fn all_pass(&self) -> bool {
    self.units.iter().all(|u| matches!(u.parity, ParityStatus::Pass { .. }))
  }

  /// The unit named `name`, found by binary search over the name-sorted units.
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

/// The key `pin` names in `store`, if it is pinned.
///
/// # Errors
///
/// [`IngestError::Store`] if the pins cannot be read.
pub(crate) fn pinned_key(store: &Store, pin: &str) -> Result<Option<Key>, IngestError> {
  Ok(
    store
      .pins()?
      .into_iter()
      .find(|(name, _)| name == pin)
      .map(|(_, key)| key),
  )
}

/// The pinned source index of `dataset` and its key, if one is pinned, verified or not.
///
/// A pin whose artifact is gone or failed verification (and was quarantined) is `LostIndex`, not `None`: "never
/// built" and "built but lost" call for different answers.
///
/// # Arguments
///
/// * `store` - the store holding the pin.
/// * `dataset` - the dataset id.
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pinned artifact is gone or quarantined, [`IngestError::Store`] if the store
/// fails, and [`IngestError::Io`] or [`IngestError::Json`] if the index cannot be read.
pub fn pinned_source(store: &Store, dataset: &str) -> Result<Option<(Key, SourceIndex)>, IngestError> {
  let Some(key) = pinned_key(store, &source_pin(dataset))? else {
    return Ok(None);
  };
  let Some(artifact) = store.get(&key)? else {
    return Err(IngestError::LostIndex(key));
  };

  Ok(Some((key, read_json(&artifact.path(SOURCE_FILE)?)?)))
}

/// The pinned source index of `dataset`, only if every unit passed its parity check: what later phases read.
///
/// # Arguments
///
/// * `store` - the store holding the pin.
/// * `dataset` - the dataset id.
///
/// # Errors
///
/// [`IngestError::NotBuilt`] if no index is pinned and [`IngestError::Unverified`] if it is not verified; else as
/// [`pinned_source`].
pub fn verified_source(store: &Store, dataset: &str) -> Result<(Key, SourceIndex), IngestError> {
  let Some((key, index)) = pinned_source(store, dataset)? else {
    return Err(IngestError::NotBuilt(dataset.to_owned()));
  };
  index.require_verified()?;

  Ok((key, index))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_gate_passes_only_a_verified_index_whose_every_unit_passed() {
    let units = [
      ("a", ParityState::Pass),
      ("b", ParityState::Unchecked),
      ("c", ParityState::Fail),
    ];
    assert!(require_verified(true, units[..1].iter().copied()).is_ok());
    assert!(require_verified(false, units[..1].iter().copied()).is_err());
    match require_verified(true, units) {
      Err(IngestError::Unverified { unchecked, failed }) => {
        assert_eq!(unchecked, ["b"]);
        assert_eq!(failed, ["c"]);
      }
      other => panic!("expected Unverified, got {other:?}"),
    }
    assert_eq!("fail".parse::<ParityState>().ok(), Some(ParityState::Fail));
    assert!("passed".parse::<ParityState>().is_err());
  }

  /// A unit named `name` with one source of `bytes` bytes and parity `parity`.
  fn unit(name: &str, bytes: u64, parity: ParityStatus) -> UnitRecord {
    UnitRecord {
      name: name.to_owned(),
      subject: name.to_owned(),
      session: None,
      task: None,
      sources: vec![SourceRecord {
        path: format!("{name}.mat"),
        blake3: Key::from(blake3::hash(name.as_bytes())),
        bytes,
      }],
      native: None,
      groups: BTreeMap::new(),
      bytes: BTreeMap::new(),
      summary: serde_json::Value::Null,
      digest: None,
      parity,
    }
  }

  #[test]
  fn a_status_reduces_to_its_state_and_names_its_evidence() {
    let key = Key::from(blake3::hash(b"parity"));
    let statuses = [
      (ParityStatus::Unchecked, ParityState::Unchecked, None),
      (ParityStatus::Pass { key, patterns: 3 }, ParityState::Pass, Some(key)),
      (
        ParityStatus::Fail {
          key,
          patterns: 3,
          mismatched: 1,
        },
        ParityState::Fail,
        Some(key),
      ),
    ];
    for (status, state, evidence) in statuses {
      assert_eq!((status.state(), status.key()), (state, evidence), "{status:?}");
    }
    for (text, state) in [
      ("unchecked", ParityState::Unchecked),
      ("pass", ParityState::Pass),
      ("fail", ParityState::Fail),
    ] {
      assert_eq!(text.parse::<ParityState>().ok(), Some(state));
    }
    assert!(matches!("Pass".parse::<ParityState>(), Err(IngestError::UnknownParityState(text)) if text == "Pass"));
  }

  // The source index is an artifact readers outside Rust (the Python package) parse: its JSON shape is a format.
  #[test]
  fn a_status_is_stored_as_a_tagged_object_and_reads_back_unchanged() -> Result<(), serde_json::Error> {
    let key = Key::from(blake3::hash(b"parity"));
    let fail = ParityStatus::Fail {
      key,
      patterns: 7,
      mismatched: 2,
    };
    let json = serde_json::to_value(&fail)?;
    assert_eq!(json["state"], "fail");
    assert_eq!(
      (json["patterns"].as_u64(), json["mismatched"].as_u64()),
      (Some(7), Some(2))
    );
    assert_eq!(serde_json::from_value::<ParityStatus>(json)?, fail);
    assert_eq!(
      serde_json::to_value(ParityStatus::Unchecked)?,
      serde_json::json!({ "state": "unchecked" })
    );
    Ok(())
  }

  #[test]
  fn optional_unit_fields_are_omitted_when_absent_and_default_when_missing() -> Result<(), serde_json::Error> {
    let record = unit("a", 10, ParityStatus::Unchecked);
    let json = serde_json::to_value(&record)?;
    for absent in ["session", "task", "native", "digest"] {
      assert!(json.get(absent).is_none(), "{absent} is written although absent");
    }

    let mut minimal = json;
    if let Some(object) = minimal.as_object_mut() {
      object.remove("groups");
      object.remove("bytes");
      object.remove("summary");
    }
    assert_eq!(serde_json::from_value::<UnitRecord>(minimal)?, record);
    Ok(())
  }

  #[test]
  fn an_index_finds_a_unit_by_name_and_sums_its_sources() {
    let key = Key::from(blake3::hash(b"parity"));
    let mut index = SourceIndex {
      dataset: "d".to_owned(),
      native: None,
      verified: true,
      units: vec![
        unit("a", 10, ParityStatus::Pass { key, patterns: 1 }),
        unit("b", 20, ParityStatus::Pass { key, patterns: 1 }),
        unit("c", 30, ParityStatus::Pass { key, patterns: 1 }),
      ],
    };
    index.units[1].sources.push(SourceRecord {
      path: "b2.mat".to_owned(),
      blake3: key,
      bytes: 5,
    });

    assert_eq!(index.unit("b").map(UnitRecord::source_bytes), Some(25));
    assert_eq!(index.unit("c").map(|u| u.name.as_str()), Some("c"));
    assert!(index.unit("bb").is_none() && index.unit("").is_none());
    assert!(index.all_pass() && index.require_verified().is_ok());

    index.verified = false;
    assert!(index.all_pass(), "every unit still passed");
    assert!(
      matches!(index.require_verified(), Err(IngestError::Unverified { unchecked, failed }) if unchecked.is_empty() && failed.is_empty())
    );

    index.verified = true;
    index.units[2].parity = ParityStatus::Unchecked;
    assert!(!index.all_pass());
    assert!(matches!(index.require_verified(), Err(IngestError::Unverified { unchecked, .. }) if unchecked == ["c"]));
  }

  #[test]
  fn an_empty_verified_index_passes_the_gate() {
    assert!(require_verified(true, []).is_ok());
    assert!(require_verified(false, []).is_err());
  }

  #[test]
  fn pins_are_named_by_kind_and_dataset() {
    assert_eq!(source_pin("zuco1"), "source.zuco1");
    assert_eq!(dataset_pin("zuco1"), "dataset.zuco1");
  }

  #[test]
  fn a_store_with_nothing_pinned_has_no_source_and_the_gate_says_not_built() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let store = Store::open(dir.path())?;

    assert!(pinned_source(&store, "d")?.is_none());
    assert!(matches!(verified_source(&store, "d"), Err(IngestError::NotBuilt(dataset)) if dataset == "d"));
    Ok(())
  }
}
