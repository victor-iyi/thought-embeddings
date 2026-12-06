//! Publishing the two indexes of a dataset (its source index and its THE-IR dataset index), and reading the pinned
//! dataset index back.

use std::fs;
use std::path::Path;

use rayon::prelude::*;
use the_adapter::{Adapter, IngestError, Native};
use the_ir::{Dataset, DatasetBuilder, DatasetId, DatasetIndex, IR_VERSION, IrError, Recording, RecordingScan};
use the_store::{Artifact, Determinism, FileEntry, Key, Outcome, Recipe, Store, producer};

use super::DATASET_KIND;
use crate::index::{SOURCE_FILE, SOURCE_KIND, SourceIndex, UnitRecord};
use crate::util::box_error;

/// Publishes the source index over `units` (sorted by name).
///
/// The caller pins it once everything it goes with is published. The index is `verified` only if the adapter has an
/// independent reader and every unit passed.
///
/// # Errors
///
/// [`IngestError::Store`] if the store fails.
pub(super) fn publish_source(
  store: &Store,
  adapter: &dyn Adapter,
  units: Vec<UnitRecord>,
) -> Result<(Key, SourceIndex), IngestError> {
  let mut index = SourceIndex {
    dataset: adapter.id().to_string(),
    native: adapter.native().map(|n| n.kind().to_owned()),
    verified: false,
    units,
  };

  // Redundant today (without a reader no unit can carry a pass, so `all_pass` is false), kept so that "verified" can
  // never be claimed for a dataset nothing independent reads.
  index.verified = adapter.native().and_then(Native::parity).is_some() && index.all_pass();

  let recipe = Recipe::new(SOURCE_KIND, producer!("the-ingest/source", 1)).params(&serde_json::json!({
    "dataset": index.dataset,
    "native": index.native,
    "units": index.units.iter().map(|u| serde_json::json!({
      "name": u.name, "subject": u.subject, "session": u.session, "task": u.task,
      "sources": u.sources, "summary": u.summary,
    })).collect::<Vec<_>>(),
  }))?;

  let recipe = recipe.inputs(
    index
      .units
      .iter()
      .flat_map(|unit| unit.native.iter().chain(&unit.digest).copied().chain(unit.parity.key())),
  );

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let mut text = serde_json::to_vec_pretty(&index)?;
    text.push(b'\n');
    fs::write(dir.join(SOURCE_FILE), text)?;

    Ok(())
  })?;

  Ok((artifact.key(), index))
}

/// Whether the dataset index is verified, and the sentence that says why or why not.
fn verification(adapter: &dyn Adapter, source: &SourceIndex) -> (bool, String) {
  if adapter.native().and_then(Native::parity).is_none() {
    return (
      false,
      format!(
        "no independent reader of {}'s source exists to check the parse against",
        source.dataset
      ),
    );
  }

  match source.require_verified() {
    Ok(()) => (
      true,
      format!(
        "every unit's native digest matched an independent reader's digest ({} units)",
        source.units.len()
      ),
    ),
    Err(error) => (false, error.to_string()),
  }
}

/// Where a dataset index that the store lacks is written from.
pub(super) enum Basis<'a> {
  /// The recordings themselves, each opened and scanned.
  ///
  /// The slice holds the recordings as artifacts the caller just got from the store, in `recordings` order, or is
  /// empty. A recording that is held is opened where it is; any other is asked of the store (and verified) first.
  Recordings(&'a [Artifact]),
  /// A published index over exactly these recordings, which differs at most in what it says about verification.
  ///
  /// Its recordings are not opened: the index and its texts are written again with the new verification. That
  /// holds only for an index this producer wrote, which [`publish_dataset`] proves by its key. Any other index is
  /// not trusted, and the new one is built from the recordings.
  Restated(&'a Artifact),
}

// The index's bytes depend on the card, the recordings and the verification alone. So an index this producer wrote
// over the same recordings under the same card can be stated again without opening one of them. Whether it did is
// read off the published index's key: the recipe is formed again with that index's own verification, and its key
// must be the key the index is stored under. One comparison covers the producer's name, version and code, the card,
// the IR version and the order of the recordings. An index that fails it (another version of this producer wrote
// it, the card changed, or someone pinned an index of their own) is not relabelled: the new index is then built
// from the recordings, as a build does.
/// Builds (or finds) the dataset index over `recordings`; the caller pins it.
///
/// Returns the index's artifact, how it was obtained, and the index.
///
/// # Arguments
///
/// * `source` - the source index, for the verification the dataset index states.
/// * `recordings` - the recording artifacts, in the source units' order. The order is part of the index's key.
/// * `basis` - what a missing index is written from. A [`Basis::Restated`] index is used only if its key shows
///   that this producer wrote it over `recordings`, in that order.
///
/// # Errors
///
/// [`IngestError::MissingArtifact`] if a recording is gone, [`IngestError::Ir`] if one does not open, the index
/// cannot be built or a published index cannot be read back, [`IngestError::Store`] if the store fails.
pub(super) fn publish_dataset(
  store: &Store,
  adapter: &dyn Adapter,
  source: &SourceIndex,
  recordings: &[Key],
  basis: &Basis<'_>,
) -> Result<(Artifact, Outcome, DatasetIndex), IngestError> {
  let card = adapter.card();
  let (verified, verification) = verification(adapter, source);

  let recipe_for = |verified: bool, verification: &str| -> Result<Recipe, IngestError> {
    let recipe = Recipe::new(DATASET_KIND, producer!("the-ingest/dataset", 2))
      .params(&serde_json::json!({
        "card": card,
        "verified": verified,
        "verification": verification,
        "ir_version": IR_VERSION,
      }))?
      .inputs(recordings.iter().copied());

    Ok(recipe)
  };

  let recipe = recipe_for(verified, &verification)?;

  let produce = |dir: &Path| -> Result<(DatasetIndex, Vec<FileEntry>), IngestError> {
    let held = match *basis {
      Basis::Recordings(held) => held,
      Basis::Restated(published) => {
        let dataset = Dataset::open(&published.dir)?;
        let stated = dataset.index();

        if recipe_for(stated.verified, &stated.verification)?.key() == published.key() {
          return Ok(dataset.restate(dir, verified, &verification)?);
        }

        &[]
      }
    };

    // Each recording is opened, checked and scanned on its own core, and dropped there: only what the index needs
    // of it (its entry, its capabilities and its mapped text table) waits for the fold.
    let scans: Vec<Result<RecordingScan, IngestError>> = recordings
      .par_iter()
      .enumerate()
      .map(|(at, key)| {
        let recording = match held.get(at) {
          Some(artifact) => Recording::open(&artifact.dir)?,
          None => Recording::open(store.get(key)?.ok_or(IngestError::MissingArtifact(*key))?.dir)?,
        };

        Ok(DatasetBuilder::scan(*key, &recording)?)
      })
      .collect();

    let mut builder = DatasetBuilder::new(card.clone());

    // Sequential and in order: the builder merges each recording's texts into one table, in the order added.
    for scan in scans {
      builder.add_scan(scan?)?;
    }

    Ok(builder.finish(dir, verified, &verification)?)
  };

  let mut built = None;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let (index, entries) = produce(dir).map_err(box_error)?;
    built = Some(index);

    Ok(entries)
  })?;

  // The index just written is the one published; one found in the store is read back, its `dataset.json` alone.
  let index = match built {
    Some(index) if outcome == Outcome::Created => index,
    _ => DatasetIndex::read(&artifact.dir)?,
  };

  Ok((artifact, outcome, index))
}

// Only `dataset.json` is read: a listing, a status line or a parity check wants the index, not the text tables an
// opened dataset maps and checks with it.
/// The pinned THE-IR index of `dataset` (a dataset id) with its key, read alone, or `None` if it was never built.
///
/// [`pinned_dataset`] also opens the dataset's texts, for a reader that wants them. A pin whose artifact is gone, or
/// failed verification and was quarantined, is [`IngestError::LostIndex`], as for
/// [`pinned_source`](crate::pinned_source).
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pin names an artifact the store no longer holds, [`IngestError::Ir`] if the
/// index cannot be read or was written by another IR version, and [`IngestError::Store`] if the store fails.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::Demo;
/// use the_ingest::{Options, build, pinned_index};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let root = work.path().join("demo");
/// std::fs::create_dir_all(&root)?;
/// std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
///
/// let store = Store::open(work.path().join("store"))?;
/// assert!(pinned_index(&store, Demo::ID)?.is_none(), "never built");
///
/// let built = build(&store, &Demo::default(), &root, &Options::default())?;
/// let (key, index) = pinned_index(&store, Demo::ID)?.ok_or("the build pinned it")?;
/// assert_eq!((key, &index), (built.key, &built.index));
/// # Ok(())
/// # }
/// ```
pub fn pinned_index(store: &Store, dataset: &str) -> Result<Option<(Key, DatasetIndex)>, IngestError> {
  Ok(pinned_index_artifact(store, dataset)?.map(|(artifact, index)| (artifact.key(), index)))
}

/// As [`pinned_index`], with the index's artifact in place of its key, for a caller that reads more of it.
///
/// # Errors
///
/// As [`pinned_index`].
pub(super) fn pinned_index_artifact(
  store: &Store,
  dataset: &str,
) -> Result<Option<(Artifact, DatasetIndex)>, IngestError> {
  let dataset = DatasetId::try_from(dataset).map_err(IrError::from)?;

  let Some(key) = store.pinned(&dataset.pin())? else {
    return Ok(None);
  };

  let artifact = store.get(&key)?.ok_or(IngestError::LostIndex(key))?;
  let index = DatasetIndex::read(&artifact.dir)?;

  Ok(Some((artifact, index)))
}

/// The pinned THE-IR dataset `dataset` (a dataset id), opened with its texts, and its key; `None` if it was never
/// built.
///
/// A caller that wants only the index reads it with [`pinned_index`], which maps and checks no text.
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pin names an artifact the store no longer holds, [`IngestError::Ir`] if the
/// index or its texts do not read, and [`IngestError::Store`] if the store fails.
///
/// # Examples
///
/// ```
/// use the_ingest::pinned_dataset;
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path())?;
///
/// // Nothing was built into this store: no index is pinned, which is not an error.
/// assert!(pinned_dataset(&store, "demo")?.is_none());
/// # Ok(())
/// # }
/// ```
pub fn pinned_dataset(store: &Store, dataset: &str) -> Result<Option<(Key, Dataset)>, IngestError> {
  let dataset = DatasetId::try_from(dataset).map_err(IrError::from)?;

  Dataset::pinned(store, &dataset).map_err(|error| match error {
    the_ir::IrError::Lost { key, .. } => IngestError::LostIndex(key),
    the_ir::IrError::Store(error) => IngestError::Store(error),
    error => error.into(),
  })
}
