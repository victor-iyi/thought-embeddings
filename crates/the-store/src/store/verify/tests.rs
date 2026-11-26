//! Unit tests of verified reads: names as serialised, a cancel that stops the keys after it, a manifest wrong about
//! one file, and a quarantine that leaves alone a copy installed after the one that failed.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::testing::TestResult;
use crate::{Determinism, Producer, Recipe};

#[test]
fn a_verification_is_named_as_it_is_serialised() -> TestResult {
  // Pinned: a verification is written into reports, so its text never moves.
  assert_eq!(serde_json::to_string(&Verification::ALL)?, r#"["hashed","stamped"]"#);

  for how in Verification::ALL {
    assert_eq!(serde_json::to_value(how)?, serde_json::json!(how.name()));
    assert_eq!(how.name().parse::<Verification>(), Ok(how));
  }

  Ok(())
}

#[test]
fn a_cancel_that_arrives_mid_run_stops_every_key_after_it() -> TestResult {
  let keys: Vec<Key> = (0..12_u8).map(|n| Key::from_bytes([n; 32])).collect();
  let cancel = Cancel::new();
  let calls = AtomicUsize::new(0);

  // One thread takes the keys in order, so the cancel lands between the sixth key and the seventh.
  let rows = rayon::ThreadPoolBuilder::new().num_threads(1).build()?.install(|| {
    each_unless_cancelled(&keys, &cancel, |key| {
      if calls.fetch_add(1, Ordering::SeqCst) == 5 {
        cancel.cancel();
      }

      Ok(*key)
    })
  });

  assert_eq!(rows.iter().map(|(key, _)| *key).collect::<Vec<_>>(), keys);
  assert_eq!(calls.load(Ordering::SeqCst), 6, "no work after the cancel");

  for (n, (key, row)) in rows.iter().enumerate() {
    match row {
      Ok(done) => assert!(n < 6 && done == key, "row {n}"),
      Err(StoreError::Cancelled) => assert!(n >= 6, "row {n}"),
      Err(error) => return Err(format!("row {n}: {error}").into()),
    }
  }

  Ok(())
}

#[test]
fn a_manifest_that_is_whole_but_wrong_about_a_file_blames_the_file() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = Recipe::new("test.verify", Producer::built_in("test", "1"));

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    fs::write(dir.join("a.txt"), "a")?;
    Ok(fs::write(dir.join("b.txt"), "b")?)
  })?;

  // Another hash for `b.txt`, and the output hash that goes with it: the manifest agrees with itself, so only
  // hashing the files can show it is wrong. Its bytes changed, so the stamp no longer spares that hashing.
  let mut manifest = artifact.manifest.clone();
  manifest.files[1].blake3 = Key::from(blake3::hash(b"not b"));
  manifest.output = manifest::output_hash(&manifest.files);
  manifest.validate(&artifact.key())?;
  manifest.write(&artifact.dir)?;

  let verified = store.verify(&artifact.key(), false);

  assert!(
    matches!(&verified, Err(StoreError::Corrupt { path, .. }) if path == "b.txt"),
    "{verified:?}"
  );

  assert!(!store.contains(&artifact.key()), "quarantined");

  Ok(())
}

#[test]
fn a_failed_check_never_quarantines_a_copy_installed_after_the_one_it_read() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = Recipe::new("test.replaced", Producer::built_in("test", "1"));
  let (first, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("a.txt"), "a")?)
  })?;

  // What a reader read before it started hashing: the first copy's manifest.
  let (manifest, read) = Manifest::read_hashed_for(&first.dir, &first.key())?;

  // Meanwhile another reader quarantined that copy and a producer installed a new one, published a moment later.
  let mut newer = manifest.clone();
  newer.created_unix_ms += 1;
  newer.write(&first.dir)?;

  // The first reader's hashing failed: the copy there now is not the one it read, so it stays.
  let failed = Err(StoreError::Corrupt {
    key: first.key(),
    path: "a.txt".to_owned(),
  });

  let checked = store.finish_check(&first.key(), &first.dir, &manifest, read, None, failed);
  assert!(matches!(checked, Err(StoreError::Corrupt { .. })), "{checked:?}");
  assert!(store.contains(&first.key()), "the newer copy was not quarantined");

  // The same failure against the copy it did read moves that copy.
  let (_, now) = Manifest::read_hashed_for(&first.dir, &first.key())?;
  let failed = Err(StoreError::Corrupt {
    key: first.key(),
    path: "a.txt".to_owned(),
  });

  assert!(
    store
      .finish_check(&first.key(), &first.dir, &newer, now, None, failed)
      .is_err()
  );

  assert!(!store.contains(&first.key()), "quarantined");

  Ok(())
}
