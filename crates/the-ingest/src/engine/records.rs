//! A unit's record in the source index: bare before its parse, then with its native artifact and any carried parity.

use std::collections::BTreeMap;

use the_adapter::{IngestError, Native, Unit};
use the_store::{Artifact, Store};

use super::recipes::digest_recipe;
use crate::index::{ParityStatus, SourceRecord, UnitRecord};

/// The record of a unit with no native artifact, no sources recorded yet, and unchecked parity.
pub(super) fn bare_record(unit: &Unit) -> UnitRecord {
  UnitRecord {
    name: unit.name.clone(),
    subject: unit.subject.clone(),
    session: unit.session.clone(),
    task: unit.task.clone(),
    sources: Vec::new(),
    native: None,
    groups: BTreeMap::new(),
    bytes: BTreeMap::new(),
    summary: serde_json::Value::Null,
    digest: None,
    parity: ParityStatus::Unchecked,
  }
}

/// A unit's record once parsed; the parity of an earlier check is carried while the artifact it checked is unchanged.
///
/// `previous` is the unit's record in the last pinned source index. Its parity is carried only if it checked this
/// native artifact, under the digest specification the adapter has now, and the store still holds the digest and
/// the parity report.
///
/// # Errors
///
/// The adapter's [`Native::summary`] error.
pub(super) fn native_record(
  store: &Store,
  native: &dyn Native,
  unit: &Unit,
  sources: Vec<SourceRecord>,
  artifact: &Artifact,
  previous: Option<&UnitRecord>,
) -> Result<UnitRecord, IngestError> {
  let manifest = &artifact.manifest;
  let groups = native.groups();

  // A digest made by another producer (a spec bump) vouches for nothing: its parity is dropped, not carried.
  let current = native
    .parity()
    .map(|parity| digest_recipe(parity, artifact.key()).key());

  let carried = previous.filter(|p| {
    p.native == Some(artifact.key())
      && current.is_some()
      && p.digest == current
      && p.digest.is_some_and(|d| store.contains(&d))
      && p.parity.key().is_none_or(|k| store.contains(&k))
  });

  Ok(UnitRecord {
    sources,
    native: Some(artifact.key()),
    groups: groups
      .iter()
      .map(|g| ((*g).to_owned(), manifest.group_hash(g)))
      .collect(),
    bytes: groups
      .iter()
      .map(|g| {
        let size = manifest
          .files
          .iter()
          .filter(|f| f.path.starts_with(g))
          .map(|f| f.bytes)
          .sum();

        ((*g).to_owned(), size)
      })
      .collect(),
    summary: native.summary(artifact)?,
    digest: carried.and_then(|p| p.digest),
    parity: carried.map_or(ParityStatus::Unchecked, |p| p.parity.clone()),
    ..bare_record(unit)
  })
}
