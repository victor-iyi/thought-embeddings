//! The recipes that key the engine's artifacts (native artifact, recording, digest), and the recording keys a source
//! index's units lower to.

use the_adapter::{Adapter, IngestError, Native, Parity, Unit};
use the_ir::{DatasetIndex, IR_VERSION};
use the_store::{Artifact, Key, Recipe};

use super::{DIGEST_KIND, RECORDING_KIND};
use crate::index::{SourceIndex, SourceRecord, UnitRecord};

/// The recipe of a native artifact: its sources' content and the parse's parameters, nothing about where they are.
///
/// # Errors
///
/// [`IngestError::Store`] if the parameters do not serialise.
pub(super) fn native_recipe(native: &dyn Native, sources: &[SourceRecord]) -> Result<Recipe, IngestError> {
  let recipe = Recipe::new(native.kind(), native.producer()).params(&serde_json::json!({
    "sources": sources.iter().map(|s| s.blake3).collect::<Vec<_>>(),
    "params": native.params(),
  }))?;

  Ok(recipe.inputs(sources.iter().map(|source| source.blake3)))
}

/// What a recording is lowered from: the native artifact's column groups (early cutoff), or the whole artifact.
pub(super) fn lowering_inputs(adapter: &dyn Adapter, native: &Artifact) -> Vec<Key> {
  let groups = adapter.native().map_or(&[][..], Native::groups);

  if groups.is_empty() {
    return vec![native.key()];
  }

  groups.iter().map(|group| native.manifest.group_hash(group)).collect()
}

// The identity comes from the unit's name and coding, not its bytes: two units with equal contents are two recordings.
/// The recipe of one unit's recording over `inputs` (the native artifact's group hashes, or the sources' BLAKE3).
///
/// # Errors
///
/// [`IngestError::Store`] if the parameters do not serialise.
pub(super) fn lowering_recipe(adapter: &dyn Adapter, unit: &Unit, inputs: &[Key]) -> Result<Recipe, IngestError> {
  let recipe = Recipe::new(RECORDING_KIND, adapter.lowering()).params(&serde_json::json!({
    "ir_version": IR_VERSION,
    "dataset": adapter.id(),
    "unit": unit.name,
    "subject": unit.subject,
    "session": unit.session,
    "task": unit.task,
    "params": adapter.lowering_params(),
  }))?;

  Ok(recipe.inputs(inputs.iter().copied()))
}

/// The recipe of a native artifact's digest: the parity producer over the artifact.
pub(super) fn digest_recipe(parity: &dyn Parity, native: Key) -> Recipe {
  Recipe::new(DIGEST_KIND, parity.producer()).input(native)
}

// Identity alone is not provenance: an index built from other bytes of the same files names the same subjects and
// tasks. A recording's key is its lowering recipe's key, so recomputing it from the source index's records names
// exactly the recordings these sources lower to (with early cutoff, other native bytes may lower to the same ones).
// The keys come back in the units' order, the order a build lists them in: an index's key covers the order of its
// recordings, so a parity check that republishes the index must list them as the build did, or the next build would
// not find it.
/// The recordings `source`'s units lower to, in the units' order, if `index` holds exactly those.
///
/// `None` if the index holds any other set. A lowering whose producer or parameters changed since the index was built
/// lowers to other keys, so an index of the old lowering reads as not lowered from `source`: it is rebuilt, not
/// relabelled.
///
/// # Errors
///
/// [`IngestError::Store`] if a lowering recipe's parameters do not serialise.
pub(super) fn lowered_from(
  adapter: &dyn Adapter,
  index: &DatasetIndex,
  source: &SourceIndex,
) -> Result<Option<Vec<Key>>, IngestError> {
  let mut expected = Vec::with_capacity(source.units.len());

  for unit in &source.units {
    let Some(key) = recording_key(adapter, unit)? else {
      return Ok(None);
    };

    expected.push(key);
  }

  let mut ours = expected.clone();
  let mut theirs: Vec<Key> = index.recordings.iter().map(|r| r.key).collect();
  ours.sort_unstable();
  theirs.sort_unstable();

  Ok((ours == theirs).then_some(expected))
}

/// The key of the recording `unit` lowers to, worked out from its record alone.
///
/// `None` if the record lacks an input the lowering takes (a native artifact, or the hash of one of its column
/// groups).
///
/// # Errors
///
/// [`IngestError::Store`] if the lowering recipe's parameters do not serialise.
fn recording_key(adapter: &dyn Adapter, unit: &UnitRecord) -> Result<Option<Key>, IngestError> {
  let inputs = match (adapter.native(), unit.native) {
    (Some(native), Some(artifact)) if native.groups().is_empty() => vec![artifact],
    (Some(native), Some(_)) => {
      let Some(groups) = native
        .groups()
        .iter()
        .map(|group| unit.groups.get(*group).copied())
        .collect::<Option<Vec<Key>>>()
      else {
        return Ok(None);
      };

      groups
    }
    (None, None) => unit.sources.iter().map(|s| s.blake3).collect(),
    _ => return Ok(None),
  };

  let identity = Unit {
    name: unit.name.clone(),
    subject: unit.subject.clone(),
    session: unit.session.clone(),
    task: unit.task.clone(),
    files: Vec::new(),
    bytes: 0,
  };

  Ok(Some(lowering_recipe(adapter, &identity, &inputs)?.key()))
}
