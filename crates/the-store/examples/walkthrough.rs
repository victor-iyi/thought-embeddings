//! A tour of the store's life cycle in a throwaway directory: produce once, hit, stream an array with its hash,
//! survive corruption, pin, and collect garbage.
//!
//! `cargo run -p the-store --example walkthrough`
//!
//! Every step prints what happened and asserts it, so the program fails if the store stops keeping a promise.

use std::time::Duration;

use the_store::{Determinism, GcOptions, NpyWriter, Outcome, Recipe, Store, StoreError, Verification, producer};

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let scratch = tempfile::tempdir_in(&tmp)?;
  let store = Store::open(scratch.path().join("store"))?;
  println!("store at {}", store.root().display());

  // 1. A recipe names the computation; the producer runs only on a miss.
  let source = Recipe::new("walkthrough.source", producer!("the-store/walkthrough", 1))
    .params(&serde_json::json!({ "rows": 4, "channels": 3 }))?;

  let (made, outcome) = store.get_or_create(&source, Determinism::Exact, |dir| {
    std::fs::write(dir.join("notes.txt"), "four rows of three channels")?;
    Ok(())
  })?;

  assert_eq!(outcome, Outcome::Created);

  println!("1. produced {} ({outcome:?})", made.key());

  let (_, outcome) = store.get_or_create(&source, Determinism::Exact, |_| Err("a hit never runs this".into()))?;
  assert_eq!(outcome, Outcome::Hit);

  println!("   asked again: {outcome:?}, verified by its stamp");

  // 2. A derived artifact streams an NPY array, hashed as it is written, and names its input.
  let derived = Recipe::new("walkthrough.array", producer!("the-store/walkthrough", 1)).input(made.key());

  let (array, _) = store.get_or_create_prehashed(&derived, Determinism::Exact, |dir| {
    let mut writer = NpyWriter::<f32>::create(dir, "samples.npy", &[3])?;

    for row in 0_u8..4 {
      let value = f32::from(row);
      writer.write(&[value, value + 0.5, value + 0.25])?;
    }

    Ok(vec![writer.finish()?])
  })?;

  let samples = array.npy("samples.npy")?;
  assert_eq!(samples.shape(), [4, 3]);

  println!(
    "2. mapped samples.npy: shape {:?}, first row {:?}",
    samples.shape(),
    &samples.as_slice::<f32>()?[..3]
  );

  // 3. A changed byte is caught: the artifact is quarantined and the next request produces it again.
  std::fs::write(made.path("notes.txt")?, "tampered")?;

  let caught = store.verify(&made.key(), false);
  assert!(matches!(caught, Err(StoreError::Corrupt { .. })));

  println!(
    "3. after tampering: {}",
    caught.err().map(|error| error.to_string()).unwrap_or_default()
  );

  let (_, outcome) = store.get_or_create(&source, Determinism::Exact, |dir| {
    std::fs::write(dir.join("notes.txt"), "four rows of three channels")?;
    Ok(())
  })?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(store.verify(&made.key(), true)?, Verification::Hashed);

  println!(
    "   recomputed and verified again; quarantined copies: {}",
    store.status()?.quarantined
  );

  // 4. A pin keeps an artifact and everything it was computed from; garbage collection removes the rest.
  let orphan = Recipe::new("walkthrough.orphan", producer!("the-store/walkthrough", 1));

  store.get_or_create(&orphan, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  store.pin("walkthrough", &array.key())?;

  let report = store.gc(GcOptions {
    apply: true,
    staging_older_than: Duration::ZERO,
    min_age: Duration::ZERO,
  })?;

  assert_eq!(report.kept, 2, "the pinned array and its input");
  assert_eq!(report.unreachable, [orphan.key()]);

  println!(
    "4. gc kept {}, removed {} ({} bytes), cleared {} quarantined",
    report.kept,
    report.unreachable.len(),
    report.unreachable_bytes,
    report.old_quarantine
  );

  Ok(())
}
