//! The three cheap sources a listing reads, and what it takes from each: pins named `run.*` and `plan.*`, folders under
//! the live area, and (through [`crate::claims`]) claims on a tier. No manifest of the tier is read here.

use std::collections::BTreeMap;
use std::fs;

use serde::Deserialize;
use serde_json::value::RawValue;
use the_store::{Artifact, Key, Store};

use crate::RunId;
use crate::artifacts::{CARD, RUN_KIND, read_json};
use crate::error::{RunsError, io};
use crate::event::{Fold, Open};
use crate::live::AREA;
use crate::pins::{PLAN_PREFIX, Pin, RUN_PREFIX};
use crate::plan::{self, PLAN_KIND, PlanFile};

/// A run this machine knows, and where from.
#[derive(Debug)]
pub(super) struct Known {
  /// The run's key.
  pub(super) key: Key,
  /// Its pins, by name.
  pub(super) pins: BTreeMap<String, Key>,
  /// Whether it has a live folder.
  pub(super) folder: bool,
}

/// Every run this store's pins and live folders name, by key. Reads pins, lists the live area, and reads one local
/// manifest for a run known by a state or segment pin alone.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] when the live area cannot be listed.
pub(super) fn known(store: &Store) -> Result<BTreeMap<Key, Known>, RunsError> {
  let local = store.without_tier();
  let mut by_id: BTreeMap<RunId, BTreeMap<String, Key>> = BTreeMap::new();

  for (name, key) in store.pins_with_prefix(RUN_PREFIX)? {
    if let Some(id) = id_of(&name) {
      by_id.entry(id).or_default().insert(name, key);
    }
  }

  let mut runs = BTreeMap::new();
  let area = store.local(AREA)?;

  for entry in fs::read_dir(&area).map_err(io(&area))? {
    let entry = entry.map_err(io(&area))?;
    let Some(key) = entry.file_name().to_str().and_then(|name| name.parse::<Key>().ok()) else {
      continue;
    };

    let pins = by_id.remove(&crate::pins::id(&key)).unwrap_or_default();
    runs.insert(
      key,
      Known {
        key,
        pins,
        folder: true,
      },
    );
  }

  for (id, pins) in by_id {
    let Some(key) = run_of(&local, id, &pins)? else {
      tracing::debug!(%id, "pins that name no run this store can tell; not listed");
      continue;
    };

    runs.entry(key).or_insert(Known {
      key,
      pins: BTreeMap::new(),
      folder: false,
    });

    if let Some(known) = runs.get_mut(&key) {
      known.pins.extend(pins);
    }
  }

  Ok(runs)
}

/// `run` as [`known`] would find it, reading only its own pins and its own live folder; `None` when neither names it.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] when the live folder cannot be looked at.
pub(super) fn known_one(store: &Store, run: &Key) -> Result<Option<Known>, RunsError> {
  let local = store.without_tier();
  let id = crate::pins::id(run);
  let pins: BTreeMap<String, Key> = store
    .pins_with_prefix(&format!("{RUN_PREFIX}{id}"))?
    .into_iter()
    .filter(|(name, _)| id_of(name) == Some(id))
    .collect();

  let dir = store.local(AREA)?.join(run.to_hex());
  let folder = fs::exists(&dir).map_err(io(&dir))?;

  // Pins alone name a run by its short id: they are this run's only when they say so, as a listing decides.
  if !folder && (pins.is_empty() || run_of(&local, id, &pins)? != Some(*run)) {
    return Ok(None);
  }

  Ok(Some(Known {
    key: *run,
    pins,
    folder,
  }))
}

/// The run id a run's pin `name` starts with (`run.<id>`, `run.<id>.head`), when it names one.
fn id_of(name: &str) -> Option<RunId> {
  name.strip_prefix(RUN_PREFIX)?.split('.').next()?.parse().ok()
}

/// The run a family of pins belongs to: the record pin's key, else the run its head or a state names.
///
/// # Errors
///
/// The store's errors when a manifest cannot be read.
fn run_of(local: &Store, id: RunId, pins: &BTreeMap<String, Key>) -> Result<Option<Key>, RunsError> {
  if let Some(record) = pins.get(&format!("{RUN_PREFIX}{id}")) {
    return Ok(Some(*record));
  }

  // A segment's and a state's parameters name the run; the bill's do not.
  for (name, key) in pins {
    if name.ends_with(".inputs") || name.ends_with(".report") {
      continue;
    }

    let named = local
      .manifest(key)?
      .and_then(|manifest| manifest.recipe.params.get("run").cloned())
      .and_then(|run| serde_json::from_value::<Key>(run).ok());

    if named.is_some() {
      return Ok(named);
    }
  }

  Ok(None)
}

/// The plans this store pins, read from the local store.
///
/// # Errors
///
/// The store's errors, and those of a plan file that does not read.
pub(super) fn plans(local: &Store) -> Result<Vec<PlanFile>, RunsError> {
  let mut plans = Vec::new();

  for (_, key) in local.pins_with_prefix(PLAN_PREFIX)? {
    if local
      .manifest(&key)?
      .is_some_and(|manifest| manifest.recipe.kind == PLAN_KIND)
    {
      plans.push(plan::read(local, &key)?);
    }
  }

  Ok(plans)
}

/// The part of a record's `card.json` a listing reads; every field may be missing.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct CardHead {
  /// The run's name.
  pub(crate) name: String,
  /// The experiment.
  pub(crate) experiment: String,
  /// The arm.
  pub(crate) arm: String,
  /// The dataset.
  pub(crate) dataset: String,
  /// A recipe outside the catalogue.
  pub(crate) scratch: bool,
  /// The seed.
  pub(crate) seed: u64,
  /// The subjects of each role.
  pub(crate) fold: Fold,
  /// The newest attempt.
  pub(crate) attempt: Numbered,
  /// The host.
  pub(crate) host: Named,
  /// The device.
  pub(crate) device: Identified,
  /// The units.
  pub(crate) units: Units,
  /// When the first attempt started.
  pub(crate) started_unix_ms: u64,
  /// The bill's key.
  pub(crate) inputs: Option<Key>,
  /// The selected evaluation's selection metric: one whole Verdict metric.
  pub(crate) selection: Option<Box<RawValue>>,
}

/// An object with a number.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Numbered {
  /// The number.
  pub(crate) number: u32,
}

/// An object with a name.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Named {
  /// The name.
  pub(crate) name: String,
}

/// An object with an id.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Identified {
  /// The id.
  pub(crate) id: String,
}

/// What one unit is, how many were done and how many are planned.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Units {
  /// What one unit is.
  pub(crate) unit: String,
  /// Units done.
  pub(crate) done: u64,
  /// Units planned.
  pub(crate) total: Option<u64>,
}

/// `run`'s record in `local` when it holds one, and its card.
///
/// # Errors
///
/// The store's errors, and those of a card that does not read.
pub(crate) fn record(local: &Store, run: &Key) -> Result<Option<(Artifact, CardHead)>, RunsError> {
  let Some(artifact) = local.get(run)? else {
    return Ok(None);
  };

  if artifact.manifest.recipe.kind != RUN_KIND {
    return Ok(None);
  }

  let card = read_json(&artifact, CARD)?;

  Ok(Some((artifact, card)))
}

/// The numerics epoch `run` was keyed by: its record's, else its head segment's, else what `open` states.
///
/// # Errors
///
/// The store's errors.
pub(crate) fn epoch_of(store: &Store, run: &Key, open: Option<&Open>) -> Result<Option<String>, RunsError> {
  if let Some(manifest) = store.manifest(run)?
    && manifest.recipe.kind == RUN_KIND
  {
    return Ok(Some(manifest.recipe.producer.closure));
  }

  if let Some(head) = store.pinned(&Pin::Head.name(run))?
    && let Some(manifest) = store.manifest(&head)?
  {
    return Ok(Some(manifest.recipe.producer.closure));
  }

  Ok(
    open
      .and_then(|open| open.build.get("numerics"))
      .and_then(serde_json::Value::as_str)
      .map(str::to_owned),
  )
}
