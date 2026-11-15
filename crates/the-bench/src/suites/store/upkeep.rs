//! Upkeep: reading manifests, and walking a store of many small artifacts.
//!
//! Every manifest here is one the store wrote, read back from a real artifact. So these benchmarks measure what a
//! hit, a `the store status` or a garbage collection pays per artifact.

use std::time::Duration;

use rayon::prelude::*;
use the::store::{Artifact, Determinism, GcOptions, Key, Manifest, Outcome, Recipe};

use super::{KIB, producer};
use crate::error::{BenchError, check};
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::lazily;

/// Files in the large manifest, in a full run: about twenty times a dozen-file artifact.
const LARGE_MANIFEST: usize = 256;

/// Artifacts in the store that is walked, in a full run.
const ARTIFACTS: usize = 256;

/// The name of the pin that keeps half of the walked store reachable.
const CHAIN_PIN: &str = "bench-chain";

/// A scratch store holding two artifacts: one with a single file, one with many.
struct Manifests {
  /// The store; the artifacts are removed with it.
  _store: ScratchStore,
  /// The artifact with one file.
  small: Artifact,
  /// The artifact with many files.
  large: Artifact,
}

/// The upkeep benchmarks: `manifest/*`, `scan`, `status` and `gc/dry-run`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  manifests(suite)?;
  walks(suite)
}

/// `manifest/*`: a manifest read from disk and checked against its key, and one already in memory checked again.
fn manifests(suite: &mut Suite) -> Result<(), BenchError> {
  let many = suite.sized(LARGE_MANIFEST, 8);

  // Both artifacts are published by the first of these benchmarks that runs.
  let mut published = None;

  for (large, variant) in [(false, "small"), (true, "large")] {
    // What every hit pays first: read the file, parse it, check it against the key.
    suite.bench(&format!("manifest/read/{variant}"), |b| {
      let scratch = b.scratch();
      let both = lazily(&mut published, || publish_manifests(scratch, many))?;
      let artifact = if large { &both.large } else { &both.small };
      let key = artifact.key();

      b.throughput_items(artifact.manifest.files.len() as u64);

      b.try_iter(|| Ok(Manifest::read_for(&artifact.dir, &key)?))
    })?;

    suite.bench(&format!("manifest/validate/{variant}"), |b| {
      let scratch = b.scratch();
      let both = lazily(&mut published, || publish_manifests(scratch, many))?;
      let artifact = if large { &both.large } else { &both.small };
      let key = artifact.key();

      b.throughput_items(artifact.manifest.files.len() as u64);

      b.try_iter(|| Ok(artifact.manifest.validate(&key)?))
    })?;
  }

  Ok(())
}

/// Publishes the artifact with one file and the artifact with `many` files into one scratch store.
fn publish_manifests(scratch: &Scratch, many: usize) -> Result<Manifests, BenchError> {
  let store = scratch.store()?;

  let publish = |files: usize| -> Result<Artifact, BenchError> {
    let recipe = Recipe::new("bench.manifest", producer()).params(&serde_json::json!({ "files": files }))?;

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      std::fs::create_dir(dir.join("streams"))?;

      for file in 0..files {
        std::fs::write(dir.join(format!("streams/part-{file:05}.bin")), file.to_le_bytes())?;
      }

      Ok(())
    })?;

    check(artifact.manifest.files.len() == files, "the manifest lists every file")?;

    Ok(artifact)
  };

  Ok(Manifests {
    small: publish(1)?,
    large: publish(many)?,
    _store: store,
  })
}

/// `scan`, `status` and `gc/dry-run`: each walks every artifact of a store once.
fn walks(suite: &mut Suite) -> Result<(), BenchError> {
  let artifacts = suite.sized(ARTIFACTS, 8);
  let pinned = artifacts / 2;

  // The store is filled by the first of these benchmarks that runs.
  let mut filled = None;

  suite.bench("scan/256-artifacts", |b| {
    let scratch = b.scratch();
    let store = lazily(&mut filled, || fill(scratch, artifacts, pinned))?;

    b.throughput_items(artifacts as u64);

    b.try_iter(|| {
      let (manifests, unreadable) = store.scan()?;

      check(
        manifests.len() == artifacts && unreadable.is_empty(),
        "every manifest reads",
      )?;

      Ok(manifests)
    })
  })?;

  suite.bench("status/256-artifacts", |b| {
    let scratch = b.scratch();
    let store = lazily(&mut filled, || fill(scratch, artifacts, pinned))?;

    b.throughput_items(artifacts as u64);

    b.try_iter(|| {
      let status = store.status()?;

      check(
        status.artifacts == artifacts && status.pins == 1,
        "every artifact and the pin are counted",
      )?;

      Ok(status)
    })
  })?;

  // A report only: nothing is removed, so every iteration walks the same store.
  suite.bench("gc/dry-run/256-artifacts", |b| {
    let scratch = b.scratch();
    let store = lazily(&mut filled, || fill(scratch, artifacts, pinned))?;

    b.throughput_items(artifacts as u64);

    b.try_iter(|| {
      let report = store.gc(GcOptions::default())?;

      // The rest are too young to collect: a result made moments ago is spared.
      check(
        report.kept == pinned && report.spared == artifacts - pinned && !report.applied,
        "the pinned chain is kept and nothing is removed",
      )?;

      Ok(report)
    })
  })?;

  // A collection that deletes: every iteration needs a store with something to remove, so each gets a fresh one,
  // filled outside the clock.
  suite.bench("gc/apply/256-artifacts", |b| {
    let scratch = b.scratch();

    b.throughput_items(artifacts as u64);

    b.try_iter_with_setup(
      || fill(scratch, artifacts, pinned),
      |store| {
        let report = store.gc(GcOptions {
          min_age: Duration::ZERO,
          apply: true,
          ..GcOptions::default()
        })?;

        check(
          report.applied && report.kept == pinned && report.unreachable.len() == artifacts - pinned,
          "the pinned chain is kept and every other artifact is removed",
        )?;

        // Returned, so the scratch store is removed after the clock has stopped.
        Ok((store, report))
      },
    )
  })
}

// Each artifact takes the one before it as an input, so the pin on artifact `pinned - 1` reaches exactly the first
// `pinned` artifacts, through a chain as long as the store allows.
/// A scratch store of `artifacts` one-file artifacts in a chain, with one pin that keeps the first `pinned` of them.
fn fill(scratch: &Scratch, artifacts: usize, pinned: usize) -> Result<ScratchStore, BenchError> {
  let store = scratch.store()?;
  let payload = crate::random_bytes(KIB);

  // A key needs only its recipe, so the whole chain is known before anything is published.
  let mut recipes = Vec::with_capacity(artifacts);
  let mut previous: Option<Key> = None;

  for index in 0..artifacts {
    let recipe = Recipe::new("bench.upkeep", producer()).params(&serde_json::json!({ "index": index }))?;

    let recipe = match previous {
      Some(key) => recipe.input(key),
      None => recipe,
    };

    previous = Some(recipe.key());
    recipes.push(recipe);
  }

  // Published on all cores: each publication waits on the disk, not on a core.
  recipes.par_iter().try_for_each(|recipe| {
    let (_, outcome) = store.get_or_create(recipe, Determinism::Exact, |dir| {
      std::fs::write(dir.join("payload.bin"), &payload)?;

      Ok(())
    })?;

    check(outcome == Outcome::Created, "a fresh store holds nothing yet")
  })?;

  if let Some(head) = pinned.checked_sub(1).and_then(|index| recipes.get(index)) {
    store.pin(CHAIN_PIN, &head.key())?;
  }

  Ok(store)
}
