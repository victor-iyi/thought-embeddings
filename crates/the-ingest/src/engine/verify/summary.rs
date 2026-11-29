//! What a parity check reports: each unit's result, and the summary that refuses a check vouching for too little.
//!
//! # Examples
//!
//! Shown in use by the examples of [`UnitParity`] and [`VerifySummary`].

use the_adapter::IngestError;
use the_store::{Key, Outcome};

use crate::index::{ParityStatus, SourceIndex};

/// One unit's result in [`verify`](super::verify).
///
/// # Examples
///
/// A unit the reference folder has nothing for: no comparison ran, so it carries the status it had.
///
/// ```
/// use the_ingest::{ParityStatus, UnitParity};
///
/// let unit = UnitParity { name: "S1".to_owned(), reference: None, status: ParityStatus::Unchecked, outcome: None };
///
/// assert!(unit.reference.is_none() && unit.outcome.is_none());
/// ```
#[derive(Debug, Clone)]
pub struct UnitParity {
  /// The unit's name.
  pub name: String,
  /// The reference digest compared, or `None` if the folder has none for this unit (its status is carried).
  pub reference: Option<std::path::PathBuf>,
  /// The unit's parity now: this run's comparison, or the carried status when no reference was found.
  pub status: ParityStatus,
  /// How the parity artifact was obtained, if a comparison ran.
  ///
  /// It is a hit when the same digest met the same reference before.
  pub outcome: Option<Outcome>,
}

/// What [`verify`](super::verify) did.
///
/// # Examples
///
/// A summary as a check of three units leaves it: one matched its reference, one did not, one has no reference.
///
/// ```
/// use the_ingest::{ParityStatus, SourceIndex, UnitParity, VerifySummary};
/// use the_store::{Key, Outcome};
///
/// let report = Key::from_bytes([1; 32]);
///
/// let unit = |name: &str, compared: bool, status: ParityStatus| UnitParity {
///   name: name.to_owned(),
///   reference: compared.then(|| format!("references/{name}.json").into()),
///   status,
///   outcome: compared.then_some(Outcome::Created),
/// };
///
/// let summary = VerifySummary {
///   source_key: Key::from_bytes([2; 32]),
///   source: SourceIndex { dataset: "demo".to_owned(), native: None, verified: false, units: Vec::new() },
///   units: vec![
///     unit("S1", true, ParityStatus::Pass { key: report, patterns: 4 }),
///     unit("S2", true, ParityStatus::Fail { key: report, patterns: 4, mismatched: 1 }),
///     unit("S3", false, ParityStatus::Unchecked),
///   ],
///   dataset: None,
/// };
///
/// // Two units were compared and one of them failed; the third keeps the status it had.
/// assert_eq!((summary.checked(), summary.failed()), (2, 1));
/// assert_eq!(summary.missing(), ["S3"]);
/// ```
#[derive(Debug, Clone)]
pub struct VerifySummary {
  /// The republished source index artifact, now pinned as [`source_pin`](crate::index::source_pin).
  ///
  /// # Examples
  ///
  /// Shown in use by [`VerifySummary`]'s example.
  pub source_key: Key,
  /// The source index.
  pub source: SourceIndex,
  /// Per unit, sorted by name.
  pub units: Vec<UnitParity>,
  /// The dataset index, republished with the new verification and pinned.
  ///
  /// `None` if no dataset index is pinned, or if the pinned one does not hold exactly the recordings this source's
  /// units lower to (it was lowered from other source bytes or by another lowering: build again to republish it).
  pub dataset: Option<Key>,
}

impl VerifySummary {
  /// Units compared in this run.
  #[must_use]
  pub fn checked(&self) -> usize {
    self.units.iter().filter(|u| u.reference.is_some()).count()
  }

  /// Units compared in this run that did not match their reference; units with no reference are not counted.
  #[must_use]
  pub fn failed(&self) -> usize {
    self
      .units
      .iter()
      .filter(|u| u.reference.is_some() && matches!(u.status, ParityStatus::Fail { .. }))
      .count()
  }

  /// Units the reference folder holds no digest for.
  #[must_use]
  pub fn missing(&self) -> Vec<&str> {
    self
      .units
      .iter()
      .filter(|u| u.reference.is_none())
      .map(|u| u.name.as_str())
      .collect()
  }

  // One rule for every host: the command line and the Python package both refuse through this, so neither can pass a
  // check the other fails.
  /// Refuses a check that vouches for less than the whole source.
  ///
  /// A check is refused when a unit has no reference digest, unless `allow_missing`, or when a unit's parity failed.
  /// A failure counts whether this run found it or an earlier run did and this one had no reference to repeat it
  /// with. The error names every unit of both kinds.
  ///
  /// With `allow_missing`, a check that compared only some units passes here. Its source still stays unverified
  /// ([`SourceIndex::verified`]) until every unit has passed.
  ///
  /// # Errors
  ///
  /// [`IngestError::ParityIncomplete`], listing the units without a reference (unless `allow_missing`) and the units
  /// whose parity failed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::{IngestError, ParityStatus, SourceIndex, UnitParity, VerifySummary};
  /// use the_store::{Key, Outcome};
  ///
  /// let report = Key::from_bytes([1; 32]);
  ///
  /// let unit = |name: &str, compared: bool, status: ParityStatus| UnitParity {
  ///   name: name.to_owned(),
  ///   reference: compared.then(|| format!("references/{name}.json").into()),
  ///   status,
  ///   outcome: compared.then_some(Outcome::Created),
  /// };
  ///
  /// let mut summary = VerifySummary {
  ///   source_key: Key::from_bytes([2; 32]),
  ///   source: SourceIndex { dataset: "demo".to_owned(), native: None, verified: false, units: Vec::new() },
  ///   units: vec![
  ///     unit("S1", true, ParityStatus::Pass { key: report, patterns: 4 }),
  ///     unit("S2", false, ParityStatus::Unchecked),
  ///   ],
  ///   dataset: None,
  /// };
  ///
  /// // S2 has no reference: refused, unless the caller accepts a partial check.
  /// let refused = summary.require(false).unwrap_err();
  /// assert_eq!(refused.to_string(), "1 of 2 units have no reference digest: S2");
  /// assert!(summary.require(true).is_ok());
  ///
  /// // A failed unit is refused either way.
  /// summary.units.push(unit("S3", true, ParityStatus::Fail { key: report, patterns: 4, mismatched: 1 }));
  /// assert!(matches!(summary.require(true), Err(IngestError::ParityIncomplete { failed, .. }) if failed == ["S3"]));
  /// ```
  pub fn require(&self, allow_missing: bool) -> Result<(), IngestError> {
    let names = |units: &mut dyn Iterator<Item = &UnitParity>| units.map(|unit| unit.name.clone()).collect::<Vec<_>>();

    let missing = if allow_missing {
      Vec::new()
    } else {
      names(&mut self.units.iter().filter(|unit| unit.reference.is_none()))
    };

    let failed = names(
      &mut self
        .units
        .iter()
        .filter(|unit| matches!(unit.status, ParityStatus::Fail { .. })),
    );

    if missing.is_empty() && failed.is_empty() {
      return Ok(());
    }

    Err(IngestError::ParityIncomplete {
      total: self.units.len(),
      missing,
      failed,
    })
  }
}
