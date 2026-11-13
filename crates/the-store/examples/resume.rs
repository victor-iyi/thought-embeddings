//! A build made of units is interrupted half way and run again: the finished units are hits, only the rest is
//! produced, and the result is the one an uninterrupted build gives.
//!
//! `cargo run -p the-store --example resume`
//!
//! The store has no "resume" switch. A long job resumes because each unit of it is its own artifact: a rerun asks
//! for every unit again, and the store answers at once for the ones it already holds. A unit that was cut short
//! published nothing, so nothing half-made is ever served. A real build runs its units in parallel; this one runs
//! them in order so that it prints the same lines every time.

use the_store::{Cancel, Determinism, Key, NpyWriter, Outcome, Recipe, Store, StoreError, producer};

/// How many units the build has.
const UNITS: u32 = 6;

/// Rows per unit.
const ROWS: u32 = 1000;

/// Builds twice in one store (interrupted, then to the end) and once in another (never interrupted), and compares.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = scratch()?;
  let store = Store::open(scratch.path().join("store"))?;

  // 1. The first run is interrupted in the middle of its fourth unit. In a real program a Ctrl-C handler sets the
  //    flag; here the build sets it itself, half way through unit 3.
  let interrupted = build(&store, &Cancel::new(), Some(3));
  let staging = std::fs::read_dir(store.root().join("tmp"))?.count();

  assert!(matches!(interrupted, Err(StoreError::Cancelled)));
  assert_eq!(store.keys()?.len(), 3, "units 0, 1 and 2 were finished and published");
  assert_eq!(staging, 0, "the unit that was cut short left nothing behind");

  println!("1. interrupted: {} of {UNITS} units published", store.keys()?.len());

  // 2. The same build again. Nothing says "resume": the recipes are the same, so the finished units are hits.
  let (outcomes, index) = build(&store, &Cancel::new(), None)?;

  assert_eq!(outcomes[..3], [Outcome::Hit; 3]);
  assert_eq!(outcomes[3..], [Outcome::Created; 3]);

  println!("2. run again: {outcomes:?}");

  // 3. A third run finds everything, and does no work.
  let (outcomes, again) = build(&store, &Cancel::new(), None)?;

  assert!(outcomes.iter().all(|outcome| *outcome == Outcome::Hit));
  assert_eq!(again, index);

  println!("3. and again: every unit is a hit");

  // 4. A build that was never interrupted, in a store of its own, ends at the same key: the interruption left no
  //    trace in the result.
  let clean = Store::open(scratch.path().join("clean"))?;
  let (_, uninterrupted) = build(&clean, &Cancel::new(), None)?;

  assert_eq!(index, uninterrupted);

  println!("4. the index is {index}, as in a build that was never interrupted");

  Ok(())
}

/// Builds every unit, then an index over them. Returns how each unit was obtained, and the index's key.
///
/// With `interrupt_at`, the build cancels itself half way through that unit.
fn build(store: &Store, cancel: &Cancel, interrupt_at: Option<u32>) -> Result<(Vec<Outcome>, Key), StoreError> {
  let mut outcomes = Vec::new();
  let mut units = Vec::new();

  for unit in 0..UNITS {
    let recipe =
      Recipe::new("resume.unit", producer!("the-store/resume", 1)).params(&serde_json::json!({ "unit": unit }))?;

    let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let mut rows = NpyWriter::<u32>::create(dir, "rows.npy", &[2])?;

      for row in 0..ROWS {
        if interrupt_at == Some(unit) && row == ROWS / 2 {
          cancel.cancel();
        }

        // A long producer asks between pieces of work. Once the flag is set, `?` ends it: the store removes what
        // it wrote so far and returns `StoreError::Cancelled`.
        cancel.check()?;

        rows.write(&[unit, row])?;
      }

      Ok(vec![rows.finish()?])
    })?;

    outcomes.push(outcome);
    units.push(artifact.key());
  }

  // The index names every unit as an input, so its key covers them all.
  let index = Recipe::new("resume.index", producer!("the-store/resume", 1)).inputs(units);

  let (index, _) = store.get_or_create(&index, Determinism::Exact, |dir| {
    Ok(std::fs::write(
      dir.join("units.txt"),
      format!("{UNITS} units of {ROWS} rows"),
    )?)
  })?;

  Ok((outcomes, index.key()))
}

/// A temporary directory under the workspace's `res/tmp`, removed when dropped.
fn scratch() -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  Ok(tempfile::tempdir_in(&tmp)?)
}
