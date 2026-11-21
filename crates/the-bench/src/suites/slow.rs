//! A store whose remote tier is a folder behind the counting slow tier, shared by every row that counts tier or mount
//! calls.

use std::path::Path;
use std::time::Duration;

use the::store::testing::tier::{Probe, SlowTier};
use the::store::{DirTier, Store};

use crate::error::BenchError;
use crate::scratch::{Scratch, ScratchStore};

/// What each call to the tier waits before it runs in a full run: a slow mount.
pub(crate) const TIER_LATENCY: Duration = Duration::from_millis(1);

/// A fresh scratch store whose remote tier is the folder `drive`, wrapped so `probe` counts and delays each call.
///
/// The scratch store is returned beside the handle that has the tier, since the folder goes when the scratch store
/// is dropped.
///
/// # Errors
///
/// [`BenchError::Store`] if the scratch store or the tier cannot be opened.
pub(crate) fn with_slow_tier(
  scratch: &Scratch,
  drive: &Path,
  probe: &Probe,
) -> Result<(ScratchStore, Store), BenchError> {
  let local = scratch.store()?;
  let store = Store::clone(&local).with_remote(SlowTier::new(DirTier::open(drive)?, probe.clone()));

  Ok((local, store))
}

/// A fresh scratch store whose remote tier is the folder `drive`: `mount` counts (and delays) each file call the
/// directory tier makes on its mount, `calls` counts each tier call the store makes, undelayed.
///
/// # Errors
///
/// [`BenchError::Store`] if the scratch store or the tier cannot be opened.
pub(crate) fn with_probed_tier(
  scratch: &Scratch,
  drive: &Path,
  mount: &Probe,
  calls: &Probe,
) -> Result<(ScratchStore, Store), BenchError> {
  let local = scratch.store()?;
  let tier = DirTier::open(drive)?.with_probe(mount.clone());
  let store = Store::clone(&local).with_remote(SlowTier::new(tier, calls.clone()));

  Ok((local, store))
}
