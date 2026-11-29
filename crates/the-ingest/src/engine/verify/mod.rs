//! The parity check: each unit's native digest compared with an independent reader's, and both indexes republished
//! with the outcome.

mod summary;
mod unit;

use std::path::Path;

use the_adapter::{Adapter, IngestError, Native};
use the_store::{Key, Store};
use tracing::warn;

pub use summary::{UnitParity, VerifySummary};
use unit::check_unit;

use super::TARGET;
use super::publish::{Basis, pinned_index_artifact, publish_dataset, publish_source};
use super::recipes::lowered_from;
use super::references::{Reference, check_references};
use crate::index::{SourceIndex, UnitRecord, dataset_pin, pinned_source, source_pin};
use crate::jobs::{Options, run, settle};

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
