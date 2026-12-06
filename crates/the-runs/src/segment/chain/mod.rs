//! How an attempt finds where a run stopped: walk the chain by key ([`read`], pure), let the tier win ([`reconcile`],
//! for the holder of the run's lock), pick the state ([`restorable`]) and join after the head ([`join`]).
//!
//! Segment keys are pure: `K_0 = key(run, 0, none)` and `K_{i+1} = key(run, i + 1, K_i)`. The walk asks for each
//! key's manifest locally and on the tier and stops at the first key neither holds. It trusts no pin and no claim.
//! The tier is asked a window of keys at a time, computed ahead from the keys alone.

mod join;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Cancel, Key, Manifest, Store};

pub use join::{Joined, Restore, join, restorable};

use super::{SEGMENT_JSON, SegmentFile, StateRef};
use crate::AttemptId;
use crate::artifacts::{read_json, segment_recipe};
use crate::error::RunsError;
use crate::event::Parent;
use crate::live::Live;

// A run's chain is walked from its start: a window this size asks the tier once for most runs, and a probe past the
// chain's end costs one key's manifest.
/// How many keys a walk, or a plan, asks the tier for in one call.
pub(crate) const PROBE_WINDOW: usize = 16;

/// An attempt: its number, its id, and what it restored (`None`: the beginning).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
  /// One more than the largest number before it.
  pub number: u32,
  /// Its id.
  pub id: AttemptId,
  /// The segment, state and unit it restored.
  pub restored: Option<Parent>,
}

/// A run's chain as a walk by key found it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chain {
  /// The segments of the chain, in order.
  pub links: Vec<Link>,
  /// Links that name another output hash for the segment before them than the chain has.
  pub forks: Vec<Fork>,
  /// Local copies that lost: from [`read`], what [`reconcile`] would set aside; from [`reconcile`], what it set aside.
  pub losers: Vec<Loser>,
  /// Local segments that link and that the tier lacks: the uploader pushes them first.
  pub unpushed: Vec<Key>,
}

impl Chain {
  /// The newest link.
  #[must_use]
  pub fn head(&self) -> Option<&Link> {
    self.links.last()
  }
}

/// Which side holds a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
  /// The local store only.
  Local,
  /// The tier only (fetched when read).
  Tier,
  /// Both, with one output hash.
  Both,
  /// The tier, while the local store holds a copy that lost: the tier's copy cannot be read here until the next
  /// start on this machine sets the local one aside.
  TierShadowed,
}

/// One segment of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
  /// Its place in the chain.
  pub ordinal: u64,
  /// Its key.
  pub key: Key,
  /// The output hash of the copy the chain holds.
  pub output: Key,
  /// Which side holds it.
  pub held: Held,
  /// Its `segment.json`; `None` only for [`Held::TierShadowed`].
  pub segment: Option<SegmentFile>,
}

impl Link {
  /// The attempt that sealed it.
  #[must_use]
  pub fn attempt(&self) -> Option<&Attempt> {
    self.segment.as_ref().map(|segment| &segment.attempt)
  }

  /// The first and last sequence numbers it holds.
  #[must_use]
  pub fn seq(&self) -> Option<(u64, u64)> {
    self.segment.as_ref().map(|segment| segment.seq)
  }

  /// The fewest and most units its events carry.
  #[must_use]
  pub fn units(&self) -> Option<(u64, u64)> {
    self.segment.as_ref().map(|segment| segment.units)
  }

  /// The state it names.
  #[must_use]
  pub fn state(&self) -> Option<&StateRef> {
    self.segment.as_ref().and_then(|segment| segment.state.as_ref())
  }

  /// The best state it names.
  #[must_use]
  pub fn best(&self) -> Option<&StateRef> {
    self.segment.as_ref().and_then(|segment| segment.best.as_ref())
  }
}

/// A link that names another output hash for the segment before it than the chain has: reported, never repaired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fork {
  /// The link's ordinal.
  pub ordinal: u64,
  /// The link's key.
  pub key: Key,
  /// The output it names for the segment before it.
  pub named: Option<Key>,
  /// The output the chain holds there.
  pub held: Option<Key>,
}

/// A local segment that lost: the tier holds its key with another output, or it descends from one that did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loser {
  /// Its ordinal.
  pub ordinal: u64,
  /// Its key.
  pub key: Key,
  /// The output of the local copy.
  pub output: Key,
}

/// Which sides a walk asks for manifests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sides {
  /// The local store only: the tier is asked nothing.
  Local,
  /// The local store and the tier.
  LocalAndTier,
}

/// Step 1, and what step 2 would do. Reads manifests and `segment.json` files; moves nothing, uploads nothing.
///
/// A link is read from the local copy where there is one, else from the tier's, fetched and verified. Where both
/// sides hold a key with different outputs the local copy is a [`Loser`] and the link is the tier's
/// ([`Held::TierShadowed`]). A local copy only this store holds that names another predecessor than the chain has is
/// a loser too, and so is every later local copy found by going on by key; one that links is `unpushed` (with a
/// tier). A link the tier holds that names another predecessor is a [`Fork`], and the walk goes on past it.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Json`] for a `segment.json` that does not read.
pub fn read(store: &Store, run: &Key, epoch: &str, sides: Sides) -> Result<Chain, RunsError> {
  let local = store.without_tier();
  let tier = sides == Sides::LocalAndTier && store.has_remote();

  let mut chain = Chain::default();
  let mut previous: Option<Key> = None;
  let mut held_before: Option<Key> = None;
  let mut ahead = Vec::new().into_iter();

  // In order: each key is a function of the one before it.
  for ordinal in 0_u64.. {
    let (key, theirs) = if tier {
      if ahead.len() == 0 {
        ahead = probe(store, run, epoch, ordinal, previous)?.into_iter();
      }

      match ahead.next() {
        Some((key, Some(theirs))) => (key, theirs),
        Some((key, None)) => (key, store.tier_manifest(&key)?),
        None => break,
      }
    } else {
      (segment_recipe(run, ordinal, previous, epoch)?.key(), None)
    };

    let mine = local.manifest(&key)?;

    let (mine, theirs) = match (mine, theirs) {
      (None, None) => break,
      pair => pair,
    };

    previous = Some(key);

    if let (Some(mine), Some(theirs)) = (&mine, &theirs)
      && mine.output != theirs.output
    {
      chain.losers.push(Loser {
        ordinal,
        key,
        output: mine.output,
      });
      chain.links.push(Link {
        ordinal,
        key,
        output: theirs.output,
        held: Held::TierShadowed,
        segment: None,
      });
      held_before = Some(theirs.output);

      continue;
    }

    let local_copy = if mine.is_some() { local.get(&key)? } else { None };

    let (artifact, held) = match (local_copy, &theirs) {
      (Some(artifact), Some(_)) => (artifact, Held::Both),
      (Some(artifact), None) => (artifact, Held::Local),
      // The tier's copy: fetched and verified; one that fails is no link.
      (None, Some(_)) => match store.get(&key)? {
        Some(artifact) => (artifact, Held::Tier),
        None => break,
      },
      (None, None) => break,
    };

    let segment: SegmentFile = read_json(&artifact, SEGMENT_JSON)?;
    let named = segment.previous.map(|named| named.output);
    let links = named == held_before;

    if held == Held::Local && !links {
      chain.losers.push(Loser {
        ordinal,
        key,
        output: artifact.manifest.output,
      });
      held_before = None;

      continue;
    }

    if !links {
      chain.forks.push(Fork {
        ordinal,
        key,
        named,
        held: held_before,
      });
    }

    if held == Held::Local && tier {
      chain.unpushed.push(key);
    }

    held_before = Some(artifact.manifest.output);
    chain.links.push(link(ordinal, &artifact, held, segment));
  }

  Ok(chain)
}

/// Step 2, for the holder of the run's lock, which `live` proves: walks both sides, sets every loser aside by key
/// and output, and returns the chain every machine on the tier sees. `losers` is then what was set aside.
///
/// # Errors
///
/// The errors of [`read`], and the store's errors from a move.
pub fn reconcile(store: &Store, live: &Live, epoch: &str) -> Result<Chain, RunsError> {
  let found = read(store, live.run(), epoch, Sides::LocalAndTier)?;

  // Nothing lost, nothing to move: the walk already is the chain every machine sees.
  if found.losers.is_empty() {
    return Ok(found);
  }

  let moved = set_aside_losers(store, live, &found.losers)?;

  let mut chain = read(store, live.run(), epoch, Sides::LocalAndTier)?;
  chain.losers = moved;

  Ok(chain)
}

/// The moves of [`reconcile`], for the holder of the run's lock: sets each loser aside while its key still holds the
/// loser's output, and returns those it moved. A key that holds another output by now is left alone.
///
/// # Errors
///
/// The store's errors from a move.
pub fn set_aside_losers(store: &Store, live: &Live, losers: &[Loser]) -> Result<Vec<Loser>, RunsError> {
  let mut moved = Vec::new();

  // One after another: each move takes its key's lock, and a chain has few losers.
  for loser in losers {
    if store.set_aside(&loser.key, &loser.output)? {
      tracing::info!(run = %live.run(), ordinal = loser.ordinal, key = %loser.key, "set aside a local segment that lost");
      moved.push(*loser);
    }
  }

  Ok(moved)
}

/// A key computed ahead, with the tier's manifest; `None` when it is to be asked alone.
type Probed = (Key, Option<Option<Manifest>>);

/// The [`PROBE_WINDOW`] segment keys from `ordinal` on, after the key `previous`, each with the tier's manifest; a
/// manifest is `None` (to be asked alone) when the window's one call failed.
///
/// The call takes a cancel that never fires: [`read`] takes none.
///
/// # Errors
///
/// The store's error for a key that cannot be computed.
fn probe(store: &Store, run: &Key, epoch: &str, ordinal: u64, previous: Option<Key>) -> Result<Vec<Probed>, RunsError> {
  let mut keys = Vec::with_capacity(PROBE_WINDOW);
  let mut before = previous;

  for at in (ordinal..).take(PROBE_WINDOW) {
    let key = segment_recipe(run, at, before, epoch)?.key();
    keys.push(key);
    before = Some(key);
  }

  // A failed call is asked again key by key as the walk reaches each one, so an error past the chain's end is never
  // seen, as when every key was asked alone.
  let answers = match store.tier_manifests(&keys, &Cancel::new()) {
    Ok(answers) => answers.into_iter().map(Some).collect(),
    Err(_) => vec![None; keys.len()],
  };

  Ok(keys.into_iter().zip(answers).collect())
}

/// The link of a segment read from `artifact`.
fn link(ordinal: u64, artifact: &Artifact, held: Held, segment: SegmentFile) -> Link {
  Link {
    ordinal,
    key: artifact.manifest.key,
    output: artifact.manifest.output,
    held,
    segment: Some(segment),
  }
}

#[cfg(test)]
pub(crate) mod tests;
