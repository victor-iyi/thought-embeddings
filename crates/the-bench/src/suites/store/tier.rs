//! The remote tier: what a caller pays, in tier calls and in waiting, when the store has a tier behind it.
//!
//! The tier is a folder whose file calls a probe counts and delays by a fixed latency, wrapped in the counting slow
//! tier, which counts each tier call the store makes without delay. Each row hands the mount's count to the harness as
//! its `ops` and the tier calls to a note; `tier/create-many/16` counts tier calls, each delayed. The time is the
//! caller's wait.

use std::time::Duration;

use the::store::testing::tier::{Probe, SlowTier};
use the::store::{Determinism, DirTier, Key, Outcome, Pushed, Recipe, Store, Tier as _};

use super::{KIB, producer, window};
use crate::error::{BenchError, check};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::slow::{with_probed_tier, with_slow_tier};

/// Files in the artifact of `tier/remote-hit`, `tier/create` and `tier/publish`.
pub(super) const FILES: usize = 64;

/// The same in a quick run.
pub(super) const QUICK_FILES: usize = 4;

/// Bytes in each of those files.
pub(super) const FILE_BYTES: usize = 4 * KIB;

/// The same in a quick run.
pub(super) const QUICK_FILE_BYTES: usize = 256;

/// Artifacts the tier already holds in `tier/push`.
pub(super) const PRESENT: usize = 256;

/// The same in a quick run.
pub(super) const QUICK_PRESENT: usize = 8;

/// Small artifacts `tier/create-many` makes in a row.
pub(super) const MANY: usize = 16;

/// The same in a quick run.
pub(super) const QUICK_MANY: usize = 4;

/// Bytes in the one file of each small artifact.
const SMALL_BYTES: usize = 256;

/// What a tier row builds: the sizes of its artifacts and the latency of its tier.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizes {
  /// Files in the large artifact.
  pub(super) files: usize,
  /// Bytes in each of its files.
  pub(super) bytes: usize,
  /// Artifacts the tier holds before `tier/push`.
  pub(super) present: usize,
  /// Small artifacts of `tier/create-many`.
  pub(super) many: usize,
  /// What each tier call waits.
  pub(super) latency: Duration,
}

impl Sizes {
  /// The sizes of a full run.
  pub(super) const FULL: Self = Self {
    files: FILES,
    bytes: FILE_BYTES,
    present: PRESENT,
    many: MANY,
    latency: crate::suites::slow::TIER_LATENCY,
  };

  /// The sizes of a quick run: no waiting, so the smoke run stays short.
  pub(super) const QUICK: Self = Self {
    files: QUICK_FILES,
    bytes: QUICK_FILE_BYTES,
    present: QUICK_PRESENT,
    many: QUICK_MANY,
    latency: Duration::ZERO,
  };
}

/// The recipe of the large artifact number `turn`.
fn recipe(label: &str, turn: usize) -> Result<Recipe, BenchError> {
  Ok(Recipe::new("bench.tier", producer()).params(&serde_json::json!({ "label": label, "turn": turn }))?)
}

/// Writes `files` files of `bytes` bytes each into `dir`, cut from `buffer`.
fn write(dir: &std::path::Path, buffer: &[u8], files: usize, bytes: usize, turn: usize) -> std::io::Result<()> {
  for file in 0..files {
    std::fs::write(
      dir.join(format!("part-{file:03}.bin")),
      window(buffer, file, files, bytes, turn),
    )?;
  }

  Ok(())
}

/// Publishes the artifact `recipe` describes into a store whose tier is `drive`, as another machine would.
fn publish_elsewhere(
  scratch: &Scratch,
  drive: &std::path::Path,
  buffer: &[u8],
  sizes: Sizes,
  recipe: &Recipe,
) -> Result<Key, BenchError> {
  let machine = scratch.store()?;
  let store = Store::clone(&machine).with_remote(DirTier::open(drive)?);

  let (artifact, outcome) = store.get_or_create(recipe, Determinism::Exact, |dir| {
    Ok(write(dir, buffer, sizes.files, sizes.bytes, 0)?)
  })?;

  check(outcome == Outcome::Created, "the other machine makes the artifact")?;

  Ok(artifact.key())
}

/// The tier rows of the store suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a store or tier call fails, or a result is not the one a row must measure.
pub(super) fn benchmarks(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  let sizes = suite.sized(Sizes::FULL, Sizes::QUICK);

  remote_hit(suite, buffer, sizes)?;
  create(suite, buffer, sizes)?;
  create_many(suite, buffer, sizes)?;
  push(suite, buffer, sizes)?;
  open(suite, buffer)?;
  publish(suite, buffer, sizes)?;

  suite.note(format!(
    "store: the tier rows use a folder whose file calls wait {} ms each in a full run (`tier/create-many`: each tier \
     call); a large artifact has {} files of {} bytes, `tier/push` has {} artifacts on the tier, `tier/create-many` \
     makes {}",
    sizes.latency.as_millis(),
    sizes.files,
    sizes.bytes,
    sizes.present,
    sizes.many,
  ));

  Ok(())
}

/// `tier/remote-hit/64-files`: `get_or_create` of an artifact only the tier holds.
fn remote_hit(suite: &mut Suite, buffer: &[u8], sizes: Sizes) -> Result<(), BenchError> {
  let calls = Probe::new(Duration::ZERO);
  let reader = calls.clone();

  suite.bench("tier/remote-hit/64-files", |b| {
    let scratch = b.scratch();
    let drive = scratch.dir()?;
    let recipe = recipe("remote-hit", 0)?;

    publish_elsewhere(scratch, drive.path(), buffer, sizes, &recipe)?;

    let mount = Probe::new(sizes.latency);
    let counted = mount.clone();

    b.throughput_items(sizes.files as u64);
    b.ops("mount calls", move || counted.total());

    b.try_iter_with_setup(
      || with_probed_tier(scratch, drive.path(), &mount, &calls),
      |(local, store)| {
        let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| {
          Err("a remote hit must not run its producer".into())
        })?;

        check(outcome == Outcome::Fetched, "the artifact comes from the tier")?;
        check(artifact.manifest.files.len() == sizes.files, "every file came")?;

        Ok((local, artifact))
      },
    )
  })?;

  suite.note(format!(
    "store: tier/remote-hit/64-files made {} tier calls in all",
    reader.total()
  ));

  Ok(())
}

/// `tier/create/64-files`: `get_or_create` that makes the artifact on a store with a tier behind it.
fn create(suite: &mut Suite, buffer: &[u8], sizes: Sizes) -> Result<(), BenchError> {
  let calls = Probe::new(Duration::ZERO);
  let reader = calls.clone();

  suite.bench("tier/create/64-files", |b| {
    let scratch = b.scratch();
    let recipe = recipe("create", 0)?;
    let mount = Probe::new(sizes.latency);
    let counted = mount.clone();

    b.throughput_items(sizes.files as u64);
    b.ops("mount calls", move || counted.total());

    b.try_iter_with_setup(
      || {
        let drive = scratch.dir()?;
        let (local, store) = with_probed_tier(scratch, drive.path(), &mount, &calls)?;

        Ok((drive, local, store))
      },
      |(drive, local, store)| {
        let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
          Ok(write(dir, buffer, sizes.files, sizes.bytes, 0)?)
        })?;

        check(outcome == Outcome::Created, "the artifact is made here")?;

        Ok((drive, local, artifact))
      },
    )
  })?;

  suite.note(format!(
    "store: tier/create/64-files made {} tier calls in all",
    reader.total()
  ));

  Ok(())
}

/// `tier/create-many/16`: small creates in a row; the time is the caller's wait.
fn create_many(suite: &mut Suite, buffer: &[u8], sizes: Sizes) -> Result<(), BenchError> {
  suite.bench("tier/create-many/16", |b| {
    let scratch = b.scratch();
    let probe = Probe::new(sizes.latency);
    let reader = probe.clone();

    b.throughput_items(sizes.many as u64);
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || {
        let drive = scratch.dir()?;
        let (local, store) = with_slow_tier(scratch, drive.path(), &probe)?;

        Ok((drive, local, store))
      },
      |(drive, local, store)| {
        for turn in 0..sizes.many {
          let recipe = recipe("create-many", turn)?;

          let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
            Ok(write(dir, buffer, 1, SMALL_BYTES, turn)?)
          })?;

          check(outcome == Outcome::Created, "each artifact is made here")?;
        }

        Ok((drive, local))
      },
    )
  })
}

/// `tier/push/256-present`: `Store::push` when the tier already holds every local artifact.
fn push(suite: &mut Suite, buffer: &[u8], sizes: Sizes) -> Result<(), BenchError> {
  let calls = Probe::new(Duration::ZERO);
  let reader = calls.clone();

  suite.bench("tier/push/256-present", |b| {
    let scratch = b.scratch();
    let drive = scratch.dir()?;
    let local = scratch.store()?;

    // Made once with a plain tier: they are on the drive and in the store before any call is counted.
    let seeding = Store::clone(&local).with_remote(DirTier::open(drive.path())?);

    for turn in 0..sizes.present {
      seeding.get_or_create(&recipe("push", turn)?, Determinism::Exact, |dir| {
        Ok(write(dir, buffer, 1, SMALL_BYTES, turn)?)
      })?;
    }

    let mount = Probe::new(sizes.latency);
    let counted = mount.clone();
    let tier = DirTier::open(drive.path())?.with_probe(mount);
    let store = Store::clone(&local).with_remote(SlowTier::new(tier, calls.clone()));

    b.throughput_items(sizes.present as u64);
    b.ops("mount calls", move || counted.total());

    b.try_iter(|| {
      let pushed = store.push()?;

      check(pushed == 0, "the tier holds every artifact, so nothing is uploaded")?;

      Ok(pushed)
    })
  })?;

  suite.note(format!(
    "store: tier/push/256-present made {} tier calls in all",
    reader.total()
  ));

  Ok(())
}

/// `tier/open`: `DirTier::open` on a folder that already is a tier.
fn open(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  suite.bench("tier/open", |b| {
    let drive = b.scratch_dir()?;

    // A tier with something in it, as a real mount has.
    let seeding = b.scratch_store()?;
    let store = Store::clone(&seeding).with_remote(DirTier::open(drive.path())?);

    store.get_or_create(&recipe("open", 0)?, Determinism::Exact, |dir| {
      Ok(write(dir, buffer, 1, SMALL_BYTES, 0)?)
    })?;

    let mount = Probe::new(Duration::ZERO);
    let opened = Probe::new(Duration::ZERO);
    let counted = opened.clone();

    b.ops("mount calls", move || counted.total());

    b.try_iter(|| {
      // Each open's own calls go to `opened`; the check after it to `mount`, which is not read.
      let tier = DirTier::open_with_probe(drive.path(), opened.clone())?.with_probe(mount.clone());

      check(
        tier.has(&recipe("open", 0)?.key())?,
        "the opened tier holds what was published",
      )?;

      Ok(tier)
    })
  })
}

/// `tier/publish/64-files`: `Store::push_one` of a large artifact the tier lacks.
fn publish(suite: &mut Suite, buffer: &[u8], sizes: Sizes) -> Result<(), BenchError> {
  let calls = Probe::new(Duration::ZERO);
  let reader = calls.clone();

  suite.bench("tier/publish/64-files", |b| {
    let scratch = b.scratch();
    let mount = Probe::new(sizes.latency);
    let counted = mount.clone();
    let recipe = recipe("publish", 0)?;

    b.throughput_items(sizes.files as u64);
    b.ops("mount calls", move || counted.total());

    b.try_iter_with_setup(
      || {
        let drive = scratch.dir()?;
        let (local, store) = with_probed_tier(scratch, drive.path(), &mount, &calls)?;

        let (artifact, _) = store.without_tier().get_or_create(&recipe, Determinism::Exact, |dir| {
          Ok(write(dir, buffer, sizes.files, sizes.bytes, 0)?)
        })?;

        Ok((drive, local, store, artifact.key()))
      },
      |(drive, local, store, key)| {
        let pushed = store.push_one(&key)?;

        check(
          pushed == Pushed::Uploaded,
          "the tier lacked the artifact and now has it",
        )?;

        Ok((drive, local))
      },
    )
  })?;

  suite.note(format!(
    "store: tier/publish/64-files made {} tier calls in all",
    reader.total()
  ));

  Ok(())
}

#[cfg(test)]
mod tests;
