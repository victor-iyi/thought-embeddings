//! Publishing: a hit, a publication of each artifact shape, and both ways to verify.
//!
//! A publication is everything `get_or_create` does on a miss: the producer's writes, hashing, the manifest, the
//! flush to disk, the rename into place and the stamp. Each one goes into a fresh scratch store, so an earlier run,
//! even an interrupted one, can never turn it into a hit.

use std::path::Path;

use rayon::prelude::*;

use the::store::{BoxError, Determinism, FileEntry, Key, NpyWriter, Outcome, Recipe, Verification};

use super::{KIB, MIB, producer, window};
use crate::error::{BenchError, check};
use crate::measure::Bencher;
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::lazily;

/// The size of a file in an artifact.
#[derive(Clone, Copy, Debug)]
struct Shape {
  /// How benchmark names spell the shape.
  label: &'static str,
  /// Files in the artifact.
  files: usize,
  /// Bytes in each file, in a full run.
  bytes: usize,
}

// The store's real artifacts: an ingest digest is one small file, an L2 artifact a dozen large ones, and a view many
// small ones.
/// The artifact shapes published.
const SHAPES: [Shape; 4] = [
  Shape {
    label: "1x17600B",
    files: 1,
    bytes: 17_600,
  },
  Shape {
    label: "12x1MiB",
    files: 12,
    bytes: MIB,
  },
  Shape {
    label: "64x64KiB",
    files: 64,
    bytes: 64 * KIB,
  },
  Shape {
    label: "12x16MiB",
    files: 12,
    bytes: 16 * MIB,
  },
];

/// The shape whose artifact is verified: the largest, so hashing it takes long enough to time.
const VERIFIED: Shape = SHAPES[3];

/// The shape whose artifact is asked for again: a dozen files, like most artifacts.
const HIT: Shape = SHAPES[1];

/// The most bytes a file has in quick mode.
const QUICK_FILE: usize = 4 * KIB;

/// How the producer of a publication writes its files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writer {
  /// With `std::fs::write`: the store reads every file back to hash it.
  Plain,
  /// With `NpyWriter`, which hashes as it writes: the store takes its entries and reads nothing back.
  Prehashed,
}

/// The publishing benchmarks: `get-or-create/*`, `publish/*` and `verify/*`.
pub(super) fn benchmarks(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  let sized = |shape: Shape| Shape {
    bytes: suite.sized(shape.bytes, shape.bytes.min(QUICK_FILE)),
    ..shape
  };

  let (hit, verified) = (sized(HIT), sized(VERIFIED));
  let shapes = SHAPES.map(sized);

  suite.bench("get-or-create/hit", |b| {
    let (store, key) = published(b.scratch(), buffer, hit)?;
    let recipe = recipe(hit, Writer::Plain, 0)?;
    check(recipe.key() == key, "the recipe asked for is the one published")?;

    b.throughput_items(hit.files as u64);

    b.try_iter(|| {
      let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| {
        Err("a hit must not run its producer".into())
      })?;

      check(outcome == Outcome::Hit, "the artifact is served from the store")?;

      Ok(artifact)
    })
  })?;

  // Many callers ask for one missing key at once, as the threads of a build do for a shared input: one produces, the
  // others wait on the key's lock and are served the result.
  suite.bench("get-or-create/contended", |b| {
    let scratch = b.scratch();
    let callers = rayon::current_num_threads();
    let mut turn = 0;

    b.throughput_items(callers as u64);

    b.try_iter_with_setup(
      || {
        turn += 1;

        Ok((scratch.store()?, recipe(hit, Writer::Plain, turn)?, turn))
      },
      |(store, recipe, turn)| {
        let outcomes: Vec<Outcome> = (0..callers)
          .into_par_iter()
          .map(|_| {
            let (_, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
              produce(dir, buffer, hit, Writer::Plain, turn)
            })?;

            Ok(outcome)
          })
          .collect::<Result<_, BenchError>>()?;

        let created = outcomes.iter().filter(|&&outcome| outcome == Outcome::Created).count();
        check(created == 1, "exactly one caller produces; the rest are served")?;

        // Returned, so the scratch store is removed after the clock has stopped.
        Ok((store, outcomes))
      },
    )
  })?;

  for shape in shapes {
    for (writer, variant) in [(Writer::Plain, "plain"), (Writer::Prehashed, "prehashed")] {
      suite.bench(&format!("publish/{}/{variant}", shape.label), |b| {
        publish(b, buffer, shape, writer)
      })?;
    }
  }

  // One artifact for both verifications, published by whichever runs first.
  let mut artifact = None;

  suite.bench("verify/hashed", |b| {
    let scratch = b.scratch();
    let (store, key) = lazily(&mut artifact, || published(scratch, buffer, verified))?;

    b.throughput_bytes((verified.files * verified.bytes) as u64);

    b.try_iter(|| {
      let how = store.verify(key, true)?;
      check(how == Verification::Hashed, "every file is hashed")?;

      Ok(how)
    })
  })?;

  suite.bench("verify/stamped", |b| {
    let scratch = b.scratch();
    let (store, key) = lazily(&mut artifact, || published(scratch, buffer, verified))?;

    b.throughput_items(verified.files as u64);

    b.try_iter(|| {
      let how = store.verify(key, false)?;

      check(
        how == Verification::Stamped,
        "the stamp is trusted and no file is hashed",
      )?;

      Ok(how)
    })
  })
}

/// Measures the publication of one artifact of `shape` into a fresh scratch store.
fn publish(b: &mut Bencher<'_>, buffer: &[u8], shape: Shape, writer: Writer) -> Result<(), BenchError> {
  let scratch = b.scratch();
  let mut turn = 0;

  b.throughput_bytes((shape.files * shape.bytes) as u64);

  b.try_iter_with_setup(
    || {
      turn += 1;

      Ok((scratch.store()?, recipe(shape, writer, turn)?, turn))
    },
    |(store, recipe, turn)| {
      let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        produce(dir, buffer, shape, writer, turn)
      })?;

      check(outcome == Outcome::Created, "every publication makes a new artifact")?;

      // Returned, so the scratch store is removed after the clock has stopped.
      Ok((store, artifact))
    },
  )
}

/// The recipe of one publication: a new key for every shape, writer and turn.
fn recipe(shape: Shape, writer: Writer, turn: usize) -> Result<Recipe, BenchError> {
  let params = serde_json::json!({
    "shape": shape.label,
    "prehashed": writer == Writer::Prehashed,
    "turn": turn,
  });

  Ok(Recipe::new("bench.publish", producer()).params(&params)?)
}

/// Writes the files of one artifact into `dir` and returns the entries of those hashed while they were written.
fn produce(dir: &Path, buffer: &[u8], shape: Shape, writer: Writer, turn: usize) -> Result<Vec<FileEntry>, BoxError> {
  let mut entries = Vec::new();

  for file in 0..shape.files {
    let data = window(buffer, file, shape.files, shape.bytes, turn);

    match writer {
      Writer::Plain => std::fs::write(dir.join(format!("part-{file:03}.bin")), data)?,
      Writer::Prehashed => {
        let name = format!("part-{file:03}.npy");

        entries.push(NpyWriter::write_array(dir, &name, &[data.len() as u64], data)?);
      }
    }
  }

  Ok(entries)
}

/// A scratch store holding one plain artifact of `shape`, and the artifact's key.
fn published(scratch: &Scratch, buffer: &[u8], shape: Shape) -> Result<(ScratchStore, Key), BenchError> {
  let store = scratch.store()?;
  let recipe = recipe(shape, Writer::Plain, 0)?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    produce(dir, buffer, shape, Writer::Plain, 0)
  })?;

  check(outcome == Outcome::Created, "a fresh store holds nothing yet")?;

  Ok((store, artifact.key()))
}
