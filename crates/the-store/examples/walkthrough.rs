//! A tour of the store's life cycle in a throwaway directory: produce once, hit, hash files while writing them,
//! survive corruption, pin, and collect garbage.
//!
//! `cargo run -p the-store --example walkthrough`
//!
//! Every step prints what happened and asserts it, so the program fails if the store stops keeping a promise.

use std::path::Path;
use std::time::Duration;

use the_store::{
  BoxError, Determinism, GcOptions, NpyWriter, Outcome, Recipe, Store, StoreError, Verification, producer, write_file,
};

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = scratch()?;
  let store = Store::open(scratch.path().join("store"))?;

  println!("store at {}", store.root().display());

  // 1. A recipe names the computation. The producer runs only on a miss.
  let source = Recipe::new("walkthrough.source", producer!("the-store/walkthrough", 1))
    .params(&serde_json::json!({ "rows": 4, "channels": 3 }))?;

  let (made, outcome) = store.get_or_create(&source, Determinism::Exact, write_notes)?;

  assert_eq!(outcome, Outcome::Created);

  println!("1. produced {} ({outcome:?})", made.key());

  let (_, outcome) = store.get_or_create(&source, Determinism::Exact, |_| Err("a hit never runs this".into()))?;

  assert_eq!(outcome, Outcome::Hit);

  println!("   asked again: {outcome:?}, verified by its stamp");

  // 2. A derived artifact names its input. Its files are hashed while they are written, so the store does not read
  //    them back: the producer returns their entries.
  let derived = Recipe::new("walkthrough.array", producer!("the-store/walkthrough", 1)).input(made.key());

  let (array, _) = store.get_or_create_prehashed(&derived, Determinism::Exact, |dir| {
    let mut samples = NpyWriter::<f32>::create(dir, "samples.npy", &[3])?;

    for row in 0_u8..4 {
      let value = f32::from(row);
      samples.write(&[value, value + 0.5, value + 0.25])?;
    }

    let card = write_file(dir, "card.json", br#"{ "channels": 3 }"#)?;

    Ok(vec![samples.finish()?, card])
  })?;

  // Mapped, not copied: the rows are the file's own bytes.
  let samples = array.npy("samples.npy")?;
  let rows = samples.rows::<f32, 3>()?;

  assert_eq!((samples.shape(), rows.len()), (&[4_u64, 3][..], 4));
  assert_eq!(rows[3], [3.0, 3.5, 3.25]);

  println!(
    "2. mapped samples.npy: shape {:?}, first row {:?}",
    samples.shape(),
    rows[0]
  );

  // 3. A changed byte is caught: the artifact is quarantined and the next request produces it again.
  std::fs::write(made.path("notes.txt")?, "tampered")?;

  let caught = store.verify(&made.key(), false);

  assert!(matches!(caught, Err(StoreError::Corrupt { .. })));

  println!(
    "3. after tampering: {}",
    caught.err().map(|error| error.to_string()).unwrap_or_default()
  );

  let (_, outcome) = store.get_or_create(&source, Determinism::Exact, write_notes)?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(store.verify(&made.key(), true)?, Verification::Hashed);

  println!(
    "   recomputed and verified again; quarantined copies: {}",
    store.status()?.quarantined
  );

  // 4. A pin keeps an artifact and everything it was computed from. Garbage collection removes the rest.
  let orphan = Recipe::new("walkthrough.orphan", producer!("the-store/walkthrough", 1));

  store.get_or_create(&orphan, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  store.pin("walkthrough", &array.key())?;

  // The default only reports, and spares anything made in the last hour. This one deletes, whatever the age.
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

/// The producer of the source artifact: one small text file.
fn write_notes(dir: &Path) -> Result<(), BoxError> {
  std::fs::write(dir.join("notes.txt"), "four rows of three channels")?;

  Ok(())
}

/// A temporary directory under the workspace's `res/tmp`, removed when dropped.
fn scratch() -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  Ok(tempfile::tempdir_in(&tmp)?)
}
