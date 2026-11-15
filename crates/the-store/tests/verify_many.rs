//! Verifying many artifacts at once: every key reported, in order, past a corrupt one, the same on any number of
//! threads, and stopped by a cancel; and the stamp a verification leaves behind.

mod common;

use std::fs;
use std::path::Path;

use common::{TestResult, object_dir, on_threads, recipe, tmp_entries};
use serde_json::json;
use the_store::{Cancel, Determinism, Key, Store, StoreError, Verification};

/// A store at `root` holding `count` one-file artifacts, and their keys in the order [`Store::keys`] lists them.
fn filled(root: &Path, count: u32) -> Result<(Store, Vec<Key>), Box<dyn std::error::Error>> {
  let store = Store::open(root)?;

  for n in 0..count {
    store.get_or_create(&recipe("many", &json!({ "n": n }))?, Determinism::Exact, |dir| {
      fs::write(dir.join("value.txt"), format!("artifact {n}"))?;
      Ok(())
    })?;
  }

  let keys = store.keys()?;

  Ok((store, keys))
}

/// Damages two artifacts of `store`: the file of `keys[3]` is rewritten, the manifest of `keys[10]` cut short.
fn damage(store: &Store, keys: &[Key]) -> TestResult {
  fs::write(object_dir(store.root(), &keys[3]).join("value.txt"), "tampered")?;

  let manifest = object_dir(store.root(), &keys[10]).join("manifest.json");
  let text = fs::read(&manifest)?;
  fs::write(&manifest, &text[..40])?;

  Ok(())
}

/// How a row reads, without what differs between two stores holding the same artifacts (the paths in an I/O error).
fn outcome(row: &Result<Verification, StoreError>) -> String {
  match row {
    Ok(how) => format!("{how:?}"),
    Err(StoreError::Corrupt { path, .. }) => format!("corrupt: {path}"),
    Err(StoreError::Io { source, .. }) => format!("io: {:?}", source.kind()),
    Err(error) => error.to_string(),
  }
}

#[test]
fn every_key_is_reported_in_order_past_a_corrupt_file_a_torn_manifest_and_a_missing_artifact() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, keys) = filled(root.path(), 16)?;
  damage(&store, &keys)?;

  // A key the store never held, asked for in the middle of the list.
  let absent = Key::from(blake3::hash(b"never made"));
  let mut asked = keys.clone();
  asked.insert(7, absent);

  let rows = store.verify_many(&asked, false, &Cancel::new());

  assert_eq!(rows.iter().map(|(key, _)| *key).collect::<Vec<_>>(), asked);

  for (key, row) in &rows {
    let expected = match key {
      key if *key == keys[3] => "corrupt: value.txt",
      key if *key == keys[10] => "corrupt: manifest.json",
      key if *key == absent => "io: NotFound",
      _ => "Stamped",
    };

    assert_eq!(outcome(row), expected, "{key}");
  }

  assert!(
    !store.contains(&keys[3]) && !store.contains(&keys[10]),
    "both are quarantined"
  );

  assert_eq!(store.status()?.quarantined, 2);

  // Forced, every artifact left is hashed again.
  let healthy = store.keys()?;
  let rows = store.verify_many(&healthy, true, &Cancel::new());

  assert_eq!(healthy.len(), 14);
  assert!(rows.iter().all(|(_, row)| matches!(row, Ok(Verification::Hashed))));

  Ok(())
}

#[test]
fn the_rows_do_not_depend_on_the_number_of_threads() -> TestResult {
  let read = |rows: &[(Key, Result<Verification, StoreError>)]| -> Vec<(Key, String)> {
    rows.iter().map(|(key, row)| (*key, outcome(row))).collect()
  };

  for force in [false, true] {
    // Two stores holding the same artifacts with the same damage: one verified on one thread, one on eight.
    let (one, many) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let (single, keys) = filled(one.path(), 24)?;
    let (pooled, same_keys) = filled(many.path(), 24)?;

    assert_eq!(keys, same_keys, "the same recipes give the same keys in both stores");

    damage(&single, &keys)?;
    damage(&pooled, &keys)?;

    let never = Cancel::new();
    let on_one = on_threads(1, || single.verify_many(&keys, force, &never))?;
    let on_eight = on_threads(8, || pooled.verify_many(&keys, force, &never))?;

    assert_eq!(read(&on_one), read(&on_eight), "force {force}");

    let corrupt = on_one.iter().filter(|(_, row)| row.is_err()).count();
    assert_eq!((on_one.len(), corrupt), (24, 2), "force {force}");
  }

  Ok(())
}

#[test]
fn a_cancel_leaves_the_artifacts_not_yet_started_untouched() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, keys) = filled(root.path(), 12)?;
  damage(&store, &keys)?;

  let cancel = Cancel::new();
  cancel.cancel();

  let rows = store.verify_many(&keys, true, &cancel);

  assert_eq!(rows.len(), keys.len());
  assert!(rows.iter().all(|(_, row)| matches!(row, Err(StoreError::Cancelled))));

  assert!(
    store.contains(&keys[3]) && store.contains(&keys[10]),
    "nothing was read, so nothing was quarantined"
  );

  // The same call with a flag nobody set does the work.
  let rows = store.verify_many(&keys, true, &Cancel::new());

  assert_eq!(
    rows
      .iter()
      .filter(|(_, row)| matches!(row, Err(StoreError::Corrupt { .. })))
      .count(),
    2
  );

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_stamp_is_replaced_whole_never_rewritten_in_place() -> TestResult {
  use std::os::unix::fs::MetadataExt;

  let root = tempfile::tempdir()?;
  let (store, keys) = filled(root.path(), 1)?;
  let stamp = store.root().join("stamps").join(format!("{}.json", keys[0]));
  let before = fs::metadata(&stamp)?.ino();

  // A forced verification hashes every file and stamps the artifact again.
  assert_eq!(store.verify(&keys[0], true)?, Verification::Hashed);

  // Written aside and renamed over the old stamp: a new file, so a reader never meets a half-written one.
  assert_ne!(fs::metadata(&stamp)?.ino(), before);
  assert_eq!(tmp_entries(&store)?, 0, "the file it was written to is gone");
  assert!(serde_json::from_slice::<serde_json::Value>(&fs::read(&stamp)?)?.is_object());
  assert_eq!(store.verify(&keys[0], false)?, Verification::Stamped);

  Ok(())
}
