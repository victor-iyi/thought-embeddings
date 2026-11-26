//! The parity check: each unit's native digest compared with an independent reader's, and both indexes republished
//! with the outcome.

use std::fs;
use std::io::Read as _;
use std::path::Path;

use serde::Deserialize;
use the_adapter::{Adapter, IngestError, Native, Parity};
use the_store::{Cancel, Determinism, Key, Outcome, Recipe, Store, StoreError};
use tracing::{info, warn};

use super::publish::{Basis, pinned_index_artifact, publish_dataset, publish_source};
use super::recipes::{digest_recipe, lowered_from};
use super::references::{Reference, check_references};
use super::{DIGEST_FILE, PARITY_FILE, PARITY_KIND, TARGET};
use crate::index::{ParityStatus, SourceIndex, UnitRecord, dataset_pin, pinned_source, source_pin};
use crate::jobs::{Options, run, settle};
use crate::util::{box_error, read_json};

/// One unit's result in [`verify`].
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

/// What [`verify`] did.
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
  /// The republished source index artifact, now pinned as [`source_pin`].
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

/// The pass/fail summary every parity report carries.
#[derive(Debug, Clone, Deserialize)]
struct ParityCounts {
  /// Whether every pattern matched.
  pass: bool,
  /// Patterns that matched.
  matched: u64,
  /// Patterns that did not.
  mismatched: u64,
}

/// Checks a built dataset against an independent reader: compares each unit's native digest with its reference digest.
///
/// The reference of a unit `<stem>.<ext>` is the file `<stem>.json` in `references`. An optional
/// `<stem>.source.json` beside it names the source file the reference was computed from. At most `options.jobs`
/// units are compared at once. The parity of each is recorded, and both indexes are republished, `verified` only if
/// every unit passed.
///
/// Digests are computed here, once per native artifact, never by [`build`]: a dataset nobody checks never pays for
/// them. A second run finds every digest and comparison in the store. It opens no native artifact, and reads no
/// reference whose file is unchanged.
///
/// What is refused, and what is left alone:
///
/// - A missing folder, or one that holds no reference for any unit, is an error. A mistyped path must not read as
///   success.
/// - A reference whose `<stem>.source.json` names another source than the indexed one is an error.
/// - A unit with no reference keeps the status it had.
/// - The pinned dataset index is republished and pinned only if it holds exactly the recordings the checked units
///   lower to. Otherwise its pin is left alone and [`VerifySummary::dataset`] is `None`.
///
/// A check reads native artifacts and references, never a recording. The dataset index is stated again from its own
/// files when its key shows that the current index producer wrote it, so a recording that is lost or damaged is
/// not noticed here. An index anything else wrote is built again from the recordings, as [`build`] does.
///
/// A cancelled run pins nothing. A run that fails on the dataset index (it is lost, or another IR version wrote it)
/// has still pinned the source index with the parity it found; only the dataset's pin is left alone.
///
/// # Errors
///
/// - [`IngestError::NoParity`] if the adapter has no independent reader to compare with ([`Native::parity`]).
/// - [`IngestError::NotBuilt`] if the dataset has no source index (else as [`pinned_source`]).
/// - [`IngestError::NoReferences`] if `references` is missing or holds no reference for any unit.
/// - [`IngestError::StaleReference`] if a reference was computed from another source file.
/// - [`IngestError::Io`] or [`IngestError::Json`] if a reference cannot be read; [`IngestError::Files`] if some
///   unit's check failed to run.
/// - [`IngestError::MissingArtifact`] if a native artifact whose digest must be computed is gone;
///   [`IngestError::LostIndex`] if the pinned dataset index is; [`IngestError::Ir`] if that index cannot be read or
///   stated again.
/// - [`IngestError::Store`] if the store fails; [`IngestError::Cancelled`] if `options.cancel` fires.
///
/// # Examples
///
/// A file of the checked demo dataset (`testing::CheckedDemo`, behind the `testing` feature) is built, then checked
/// against the digest an independent reader wrote for it:
///
/// ```
/// use the_ingest::testing::CheckedDemo;
/// use the_ingest::{Adapter, IngestError, Options, build, verified_source, verify};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let text = "The cat sat.;1 2 3 4\n";
/// let work = tempfile::tempdir()?;
/// let (root, references) = (work.path().join("demo"), work.path().join("references"));
/// std::fs::create_dir_all(&root)?;
/// std::fs::create_dir_all(&references)?;
/// std::fs::write(root.join("S1.csv"), text)?;
///
/// let store = Store::open(work.path().join("store"))?;
/// let demo = CheckedDemo::default();
///
/// // A build verifies nothing: the gate later phases read through refuses the source.
/// let built = build(&store, &demo, &root, &Options::default())?;
/// assert!(!built.index.verified);
/// assert!(matches!(verified_source(&store, demo.id()), Err(IngestError::Unverified { .. })));
///
/// // The independent reader's digest of unit `S1.csv` is `S1.json`.
/// std::fs::write(references.join("S1.json"), CheckedDemo::reference(text))?;
///
/// let checked = verify(&store, &demo, &references, &Options::default())?;
/// assert_eq!((checked.checked(), checked.failed()), (1, 0));
/// assert!(checked.source.verified && checked.dataset.is_some());
/// assert!(verified_source(&store, demo.id()).is_ok());
/// # Ok(())
/// # }
/// ```
///
/// [`build`]: crate::build
pub fn verify(
  store: &Store,
  adapter: &dyn Adapter,
  references: &Path,
  options: &Options,
) -> Result<VerifySummary, IngestError> {
  let dataset = adapter.id().as_str();

  let Some(parity) = adapter.native().and_then(Native::parity) else {
    return Err(IngestError::NoParity(dataset.to_owned()));
  };

  let Some((_, previous)) = pinned_source(store, dataset)? else {
    return Err(IngestError::NotBuilt(dataset.to_owned()));
  };

  let found = check_references(&previous, references)?;

  // Largest first, as in `build`, so the longest digest does not start last; the index keeps name order.
  let mut order: Vec<(&UnitRecord, &Reference)> = previous.units.iter().zip(&found).collect();

  order.sort_by(|(a, _), (b, _)| {
    b.source_bytes()
      .cmp(&a.source_bytes())
      .then_with(|| a.name.cmp(&b.name))
  });

  let results = run(&order, options.jobs, &options.cancel, |(unit, reference)| {
    check_unit(store, parity, unit, reference, &options.cancel)
  });

  let mut checked = settle(&order, results, &options.cancel, |(unit, _)| unit.name.clone())?;
  checked.sort_by(|a, b| a.0.name.cmp(&b.0.name));

  let (records, units): (Vec<UnitRecord>, Vec<UnitParity>) = checked.into_iter().unzip();
  let (source_key, source) = publish_source(store, adapter, records)?;

  let restated = restate(store, adapter, &source);

  // The parity found is true whatever became of the dataset index, so the source's pin moves even when that index
  // cannot be read or stated again. The error is returned after it.
  store.pin(&source_pin(dataset), &source_key)?;

  let dataset_key = restated?;

  if let Some(key) = dataset_key {
    store.pin(&dataset_pin(adapter.id()), &key)?;
  }

  Ok(VerifySummary {
    source_key,
    source,
    units,
    dataset: dataset_key,
  })
}

// The index is stated again from its own files where it can be: no recording is opened for it.
/// Publishes the pinned dataset index again with `source`'s verification, and returns its key.
///
/// `None` if no dataset index is pinned, or if the pinned one does not hold exactly the recordings `source`'s units
/// lower to. The caller pins the key.
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pinned index is gone, [`IngestError::Ir`] if it cannot be read or stated
/// again, [`IngestError::MissingArtifact`] if the index must be built from recordings and one is gone,
/// [`IngestError::Store`] if the store fails.
fn restate(store: &Store, adapter: &dyn Adapter, source: &SourceIndex) -> Result<Option<Key>, IngestError> {
  let dataset = adapter.id().as_str();

  let Some((published, built)) = pinned_index_artifact(store, dataset)? else {
    return Ok(None);
  };

  let Some(recordings) = lowered_from(adapter, &built, source)? else {
    warn!(
      target: TARGET,
      dataset,
      "the pinned dataset index was not lowered from this source; build again to republish it"
    );

    return Ok(None);
  };

  let (restated, ..) = publish_dataset(store, adapter, source, &recordings, &Basis::Restated(&published))?;

  Ok(Some(restated.key()))
}

/// One unit's digest (computed once per native artifact) compared with its reference, if the folder has one.
///
/// Returns the unit's record with its digest and parity set, and its result for the summary. A unit whose reference
/// is not there comes back as it was.
///
/// # Errors
///
/// [`IngestError::NotBuilt`] if the unit has no native artifact, [`IngestError::MissingArtifact`] if it is gone and
/// its digest must be computed, [`IngestError::Io`] or [`IngestError::Json`] if the reference or the report cannot
/// be read, [`IngestError::Store`] if the reference changes while it is compared, the parity's own error,
/// [`IngestError::Cancelled`].
fn check_unit(
  store: &Store,
  parity: &dyn Parity,
  unit: &UnitRecord,
  reference: &Reference,
  cancel: &Cancel,
) -> Result<(UnitRecord, UnitParity), IngestError> {
  // `run` checks the flag before handing out a unit; this closes the gap between that check and the work.
  cancel.check()?;

  let Reference {
    path: reference,
    present,
  } = reference;

  if !present {
    warn!(target: TARGET, unit = %unit.name, reference = %reference.display(), "no reference digest; parity unchanged");

    let result = UnitParity {
      name: unit.name.clone(),
      reference: None,
      status: unit.parity.clone(),
      outcome: None,
    };

    return Ok((unit.clone(), result));
  }

  let key = unit.native.ok_or_else(|| IngestError::NotBuilt(unit.name.clone()))?;
  let recipe = digest_recipe(parity, key);

  // Getting an artifact verifies it (and fetches it, if only a remote tier has it): only a digest that must be
  // computed pays for that. One the store already holds is taken as it is, and the artifact stays unopened.
  let open = || store.get(&key)?.ok_or(IngestError::MissingArtifact(key));

  let held = if store.contains(&recipe.key()) {
    None
  } else {
    Some(open()?)
  };

  let (digest, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    // A digest the store held and then could not serve is computed after all.
    let native = match held {
      Some(native) => native,
      None => open().map_err(box_error)?,
    };

    let bytes = parity.digest(&native, cancel).map_err(box_error)?;
    fs::write(dir.join(DIGEST_FILE), bytes)?;

    Ok(())
  })?;

  // The comparison is keyed by the reference's content. The store caches that fingerprint under the file's stamp, so
  // an unchanged reference is neither read nor hashed again, and its bytes are read only if the comparison must run.
  // A reference the store does not know is read once: hashed as it is read, its bytes kept for the comparison.
  let (theirs, read) = if let Some(theirs) = store.cached_fingerprint(reference)? {
    (theirs, None)
  } else {
    let mut source = store.open_source(reference)?;
    let mut bytes = Vec::with_capacity(usize::try_from(source.len()).unwrap_or(0));

    source
      .read_to_end(&mut bytes)
      .map_err(|error| IngestError::io(reference, error))?;

    (source.finish()?, Some(bytes))
  };

  let recipe = Recipe::new(PARITY_KIND, parity.producer())
    .input(digest.key())
    .params(&serde_json::json!({ "reference_blake3": theirs }))?;

  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let ours = fs::read(digest.path(DIGEST_FILE)?)?;

    let bytes = if let Some(bytes) = read {
      bytes
    } else {
      let bytes = fs::read(reference).map_err(|source| box_error(IngestError::io(reference, source)))?;

      // Compared under the key of other bytes, a report would vouch for a reference it never read. The fingerprint is
      // cached under the file's stamp, so a rewrite since the lookup shows as one no longer cached.
      if store.cached_fingerprint(reference)? != Some(theirs) {
        return Err(StoreError::SourceChanged(reference.clone()).into());
      }

      bytes
    };

    let compared = parity.compare(&ours, &bytes).map_err(box_error)?;
    fs::write(dir.join(PARITY_FILE), compared.report)?;

    Ok(())
  })?;

  let counts: ParityCounts = read_json(&artifact.path(PARITY_FILE)?)?;
  let patterns = counts.matched + counts.mismatched;

  let status = if counts.pass {
    info!(target: TARGET, unit = %unit.name, patterns, "parity: every pattern matches");

    ParityStatus::Pass {
      key: artifact.key(),
      patterns,
    }
  } else {
    warn!(target: TARGET, unit = %unit.name, mismatched = counts.mismatched, "parity: patterns differ");

    ParityStatus::Fail {
      key: artifact.key(),
      patterns,
      mismatched: counts.mismatched,
    }
  };

  let record = UnitRecord {
    digest: Some(digest.key()),
    parity: status.clone(),
    ..unit.clone()
  };

  let result = UnitParity {
    name: unit.name.clone(),
    reference: Some(reference.clone()),
    status,
    outcome: Some(outcome),
  };

  Ok((record, result))
}
