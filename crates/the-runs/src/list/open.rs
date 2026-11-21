//! Finding one run by what a person types, and opening it with the one reader.

use the_store::Key;
use the_store::Store;

use super::sources;
use crate::error::RunsError;
use crate::live;
use crate::pins::PLAN_PREFIX;
use crate::plan;
use crate::reader::{ReadOptions, RunReader};

/// The run `id` names: a whole run key, `PLAN#index` (a plan by its pin name, its key or a unique prefix of it, and
/// a run's place in it, from 0), a run's name, or a unique prefix of a run key this machine knows.
///
/// # Errors
///
/// [`RunsError::UnknownRun`] when nothing answers, [`RunsError::AmbiguousRun`] when several runs do, and the errors
/// of [`list`](super::list) and of reading a plan.
pub fn resolve(store: &Store, id: &str) -> Result<Key, RunsError> {
  let unknown = || RunsError::UnknownRun { id: id.to_owned() };

  if let Ok(key) = id.parse::<Key>() {
    return Ok(key);
  }

  if let Some((plan, index)) = id.split_once('#') {
    let index: usize = index.parse().map_err(|_| unknown())?;
    let file = plan::read(store, &plan_named(store, plan, id)?)?;

    return file.runs.get(index).map(|run| run.key).ok_or_else(unknown);
  }

  let summaries = super::list(store)?;
  let by_name: Vec<Key> = summaries
    .iter()
    .filter(|summary| summary.name == id)
    .map(|summary| summary.key)
    .collect();

  let matches = if by_name.is_empty() {
    summaries
      .iter()
      .filter(|summary| summary.key.to_hex().starts_with(id))
      .map(|summary| summary.key)
      .collect()
  } else {
    by_name
  };

  match matches.as_slice() {
    [] => Err(unknown()),
    [key] => Ok(*key),
    _ => Err(RunsError::AmbiguousRun {
      id: id.to_owned(),
      matches,
    }),
  }
}

/// The plan `plan` names: a pin name (with or without its `plan.` prefix), a key, or a unique prefix of a pinned
/// plan's key. A pin name wins over a key prefix.
///
/// # Errors
///
/// [`RunsError::UnknownRun`] (naming `plan`) when nothing answers, [`RunsError::AmbiguousRun`] when several plans do,
/// and the store's errors.
///
/// # Examples
///
/// ```
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let key = "ab".repeat(32);
///
/// assert_eq!(the_runs::list::plan_key(&store, &key)?.to_hex(), key, "a whole key names itself");
/// assert!(the_runs::list::plan_key(&store, "plan.demo").is_err(), "no plan is pinned");
///
/// store.pin("plan.demo", &key.parse()?)?;
/// assert_eq!(the_runs::list::plan_key(&store, "demo")?.to_hex(), key, "a pin name without its prefix");
/// # Ok(())
/// # }
/// ```
pub fn plan_key(store: &Store, plan: &str) -> Result<Key, RunsError> {
  plan_named(store, plan, plan)
}

/// [`plan_key`], its errors naming `id`: what the person typed, of which `plan` is a part.
///
/// # Errors
///
/// As [`plan_key`].
fn plan_named(store: &Store, plan: &str, id: &str) -> Result<Key, RunsError> {
  if let Ok(key) = plan.parse::<Key>() {
    return Ok(key);
  }

  let pinned = store.pins_with_prefix(PLAN_PREFIX)?;
  let named = format!("{PLAN_PREFIX}{plan}");

  if let Some((_, key)) = pinned.iter().find(|(name, _)| name == plan || *name == named) {
    return Ok(*key);
  }

  // One plan pinned under several names is one match.
  let mut matches: Vec<Key> = pinned
    .into_iter()
    .map(|(_, key)| key)
    .filter(|key| key.to_hex().starts_with(plan))
    .collect();
  matches.sort_unstable();
  matches.dedup();

  match matches.as_slice() {
    [] => Err(RunsError::UnknownRun { id: id.to_owned() }),
    [key] => Ok(*key),
    _ => Err(RunsError::AmbiguousRun {
      id: id.to_owned(),
      matches,
    }),
  }
}

/// One run, by key, unique prefix, name or `PLAN#index`. Walks its chain once, with
/// [`chain::read`](crate::segment::chain::read), and moves nothing.
///
/// # Errors
///
/// The errors of [`resolve`], [`RunsError::NoEpoch`] when nothing here says under which numerics epoch the run was
/// keyed, and those of [`RunReader::open`].
pub fn open(store: &Store, id: &str) -> Result<RunReader, RunsError> {
  open_with(store, id, ReadOptions::default())
}

/// [`open`], reading what `options` asks beyond the events ([`RunReader::open_with`]).
///
/// # Errors
///
/// As [`open`].
pub fn open_with(store: &Store, id: &str, options: ReadOptions) -> Result<RunReader, RunsError> {
  let run = resolve(store, id)?;
  let epoch = epoch(store, &run)?;

  RunReader::open_with(store, &run, &epoch, options)
}

/// The numerics epoch of `run`, from the record, the head segment or `open.json`, local or on the tier.
///
/// # Errors
///
/// [`RunsError::NoEpoch`] when none of them says, and the store's errors.
pub(crate) fn epoch(store: &Store, run: &Key) -> Result<String, RunsError> {
  let open = live::read_open(&live::folder(store, run)?)?;

  sources::epoch_of(store, run, open.as_ref())?.ok_or(RunsError::NoEpoch { run: *run })
}
