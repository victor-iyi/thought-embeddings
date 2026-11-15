//! Producer lifecycle around the store: prehashed entries, cancellation, staging sweeps, group hashes, and what a
//! producer may not publish.

mod common;

use std::fs;
use std::sync::mpsc;

use common::{TestResult, age, recipe, tmp_entries, writes};
use serde_json::json;
use the_store::{
  BoxError, Cancel, Determinism, FileEntry, Key, NpyWriter, Outcome, Recipe, Store, StoreError, Verification, producer,
};

#[test]
fn prehashed_entries_are_trusted_by_size_and_the_rest_are_hashed() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("prehashed", &json!({}))?;

  let (artifact, outcome) = store.get_or_create_prehashed(&r, Determinism::Exact, |dir| {
    let entry = NpyWriter::write_array(dir, "samples/x.npy", &[2, 2], &[1.0_f32, 2.0, 3.0, 4.0])?;
    fs::write(dir.join("report.json"), "{}")?;

    Ok(vec![entry])
  })?;

  assert_eq!(outcome, Outcome::Created);

  let paths: Vec<&str> = artifact.manifest.files.iter().map(|f| f.path.as_str()).collect();

  assert_eq!(paths, ["report.json", "samples/x.npy"]);

  // A full re-hash agrees with every entry, the supplied one included.
  assert_eq!(store.verify(&r.key(), true)?, Verification::Hashed);

  Ok(())
}

#[test]
fn a_wrong_prehashed_entry_publishes_nothing() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let entry = |path: &str, bytes| FileEntry {
    path: path.to_owned(),
    bytes,
    blake3: Key::from_bytes([0; 32]),
  };

  let cases: [(&str, Vec<FileEntry>); 3] = [
    ("size", vec![entry("a.txt", 99)]),
    ("missing", vec![entry("a.txt", 5), entry("ghost.txt", 1)]),
    ("twice", vec![entry("a.txt", 5), entry("a.txt", 5)]),
  ];

  for (name, supplied) in cases {
    let r = recipe("wrong", &json!({ "case": name }))?;

    let result = store.get_or_create_prehashed(&r, Determinism::Exact, |dir| {
      fs::write(dir.join("a.txt"), "hello")?;
      Ok(supplied)
    });

    assert!(
      matches!(result, Err(StoreError::Prehashed { .. })),
      "{name}: {result:?}"
    );

    assert!(!store.contains(&r.key()), "{name}");
  }

  assert_eq!(tmp_entries(&store)?, 0);

  Ok(())
}

#[test]
fn a_prehash_that_lies_about_content_is_caught_by_verification() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("liar", &json!({}))?;

  store.get_or_create_prehashed(&r, Determinism::Exact, |dir| {
    fs::write(dir.join("a.txt"), "hello")?;

    Ok(vec![FileEntry {
      path: "a.txt".into(),
      bytes: 5,
      blake3: Key::from_bytes([7; 32]),
    }])
  })?;

  assert!(matches!(store.verify(&r.key(), true), Err(StoreError::Corrupt { .. })));
  assert!(!store.contains(&r.key()), "quarantined");

  Ok(())
}

#[test]
fn a_cancelled_producer_leaves_no_staging_and_no_lock() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("cancelled", &json!({}))?;
  let cancel = Cancel::new();

  let result = store.get_or_create(&r, Determinism::Exact, |dir| {
    fs::write(dir.join("half.bin"), [0_u8; 64])?;
    cancel.cancel();
    cancel.check()?;

    Ok(())
  });

  assert!(matches!(result, Err(StoreError::Cancelled)), "{result:?}");
  assert_eq!(tmp_entries(&store)?, 0);
  assert!(!store.contains(&r.key()));

  // The lock is free: a rerun produces at once instead of waiting.
  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, |dir| -> Result<(), BoxError> {
    fs::write(dir.join("whole.bin"), [1_u8; 64])?;
    Ok(())
  })?;

  assert_eq!(outcome, Outcome::Created);

  Ok(())
}

#[test]
fn sweep_removes_abandoned_staging_at_once_but_unnamed_entries_only_once_old() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let tmp = store.root().join("tmp");

  // Left behind: a key-named staging directory, and two entries named after no key that are two days old.
  fs::create_dir_all(tmp.join(format!("{}-1-2-3", Key::from_bytes([9; 32]))))?;
  fs::create_dir_all(tmp.join("0123456789abcdef-1-2-3/nested"))?;
  fs::write(tmp.join("stray.partial"), b"x")?;
  age(&tmp.join("0123456789abcdef-1-2-3"), 48)?;
  age(&tmp.join("stray.partial"), 48)?;

  // Some other tool's live scratch directory (a `tempdir_in`), fresh: never the sweep's to remove.
  fs::create_dir_all(tmp.join(".tmpAbC123"))?;

  // And a producer that is still running, held until the sweep has passed.
  let (started_tx, started_rx) = mpsc::channel();
  let (release_tx, release_rx) = mpsc::channel::<()>();
  let r = recipe("live", &json!({}))?;

  let live = {
    let store = store.clone();
    let r = r.clone();

    std::thread::spawn(move || {
      store.get_or_create(&r, Determinism::Exact, move |dir| {
        fs::write(dir.join("a.txt"), "in progress")?;
        started_tx.send(())?;
        release_rx.recv()?;

        Ok(())
      })
    })
  };

  started_rx.recv()?;

  assert_eq!(tmp_entries(&store)?, 5);

  assert_eq!(
    store.sweep_staging()?,
    3,
    "the unlocked key-named entry goes at once, the old unnamed ones too"
  );

  assert_eq!(
    tmp_entries(&store)?,
    2,
    "the live producer's staging and the fresh scratch stay"
  );

  assert!(tmp.join(".tmpAbC123").is_dir());

  release_tx.send(())?;

  let (_, outcome) = live.join().map_err(|_| "producer thread panicked")??;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(store.sweep_staging()?, 0);

  Ok(())
}

#[test]
fn a_group_hash_follows_the_group_bytes_and_nothing_else() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let make = |seed: u8| {
    move |dir: &std::path::Path| -> Result<(), BoxError> {
      fs::create_dir_all(dir.join("index"))?;
      fs::create_dir_all(dir.join("samples"))?;
      fs::write(dir.join("index/sentences.bin"), [1_u8, 2, 3])?;
      fs::write(dir.join("samples/eeg.bin"), [seed; 16])?;

      Ok(())
    }
  };

  let (a, _) = store.get_or_create(&recipe("l2", &json!({ "parser": 1 }))?, Determinism::Exact, make(1))?;
  let (b, _) = store.get_or_create(&recipe("l2", &json!({ "parser": 2 }))?, Determinism::Exact, make(2))?;

  assert_ne!(a.key(), b.key());
  assert_eq!(a.manifest.group_hash("index/"), b.manifest.group_hash("index/"));
  assert_ne!(a.manifest.group_hash("samples/"), b.manifest.group_hash("samples/"));

  assert_ne!(
    a.manifest.group_hash("none/"),
    a.manifest.group_hash("other/"),
    "the prefix is part of the key"
  );

  // A downstream recipe that reads only `index/` is the same computation after the re-parse: early cutoff.
  let view = |artifact: &the_store::Artifact| {
    recipe("view", &json!({})).map(|r| r.input(artifact.manifest.group_hash("index/")))
  };

  assert_eq!(view(&a)?.key(), view(&b)?.key());

  Ok(())
}

#[test]
fn a_recipe_with_full_precision_float_params_publishes_and_reads_back() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // Without serde_json's correctly rounded parser this value parses back one bit off, and its manifest never
  // validates against its own key.
  let r = recipe("float", &json!({ "lr": 0.994_141_423_413_993_5_f64 }))?;

  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, writes("x"))?;

  assert_eq!(outcome, Outcome::Created);
  assert!(store.get(&r.key())?.is_some());
  assert_eq!(store.verify(&r.key(), true)?, Verification::Hashed);

  Ok(())
}

#[test]
fn non_finite_params_are_refused_rather_than_keyed_as_null() {
  for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
    let result = Recipe::new("nan", producer!("test/lifecycle", 1))
      .params(&std::collections::BTreeMap::from([("threshold", bad)]));

    assert!(matches!(result, Err(StoreError::Params { .. })), "{bad}: {result:?}");
  }

  assert!(recipe("null", &json!({ "threshold": null })).is_ok());
}

#[test]
fn os_metadata_files_neither_corrupt_an_artifact_nor_break_pins() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("finder", &json!({}))?;
  let (artifact, _) = store.get_or_create(&r, Determinism::Exact, writes("x"))?;

  fs::write(artifact.dir.join(".DS_Store"), b"finder")?;
  fs::write(artifact.dir.join("._value.txt"), b"resource fork")?;

  assert!(store.get(&r.key())?.is_some(), "a Finder file is not corruption");
  assert_eq!(store.verify(&r.key(), true)?, Verification::Hashed);
  assert!(store.contains(&r.key()));

  store.pin("kept", &r.key())?;
  fs::write(store.root().join("pins/.DS_Store"), b"finder")?;
  fs::write(store.root().join("pins/not-a-key"), b"hello")?;
  fs::create_dir_all(store.root().join("pins/folder"))?;

  assert_eq!(store.pins()?, vec![("kept".to_owned(), r.key())]);
  assert_eq!(store.status()?.pins, 1);

  // Garbage collection cannot know what a stray entry meant to protect, so it refuses until it is gone.
  assert!(matches!(
    store.gc(the_store::GcOptions::default()),
    Err(StoreError::GcRefused(_))
  ));

  fs::remove_file(store.root().join("pins/not-a-key"))?;
  fs::remove_dir(store.root().join("pins/folder"))?;

  assert_eq!(store.gc(the_store::GcOptions::default())?.kept, 1);

  Ok(())
}

#[test]
fn a_pin_that_holds_no_key_stops_gc_rather_than_freeing_what_it_protected() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("pinned", &json!({}))?;

  store.get_or_create(&r, Determinism::Exact, writes("x"))?;
  store.pin("keep", &r.key())?;

  assert_eq!(
    tmp_entries(&store)?,
    0,
    "a pin is renamed into place, leaving no temporary file"
  );

  assert_eq!(fs::read_to_string(store.root().join("pins/keep"))?, r.key().to_hex());

  fs::write(store.root().join("pins/keep"), b"")?;

  let options = the_store::GcOptions {
    apply: true,
    min_age: std::time::Duration::ZERO,
    ..the_store::GcOptions::default()
  };

  assert!(matches!(store.gc(options), Err(StoreError::GcRefused(_))));

  assert!(
    store.contains(&r.key()),
    "nothing is collected past a pin gc cannot read"
  );

  assert!(store.pins()?.is_empty(), "listing still skips it with a warning");

  Ok(())
}

#[test]
fn a_torn_manifest_is_reported_by_scan_and_stops_gc() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut made = Vec::new();

  for n in 0..2 {
    let (artifact, _) = store.get_or_create(&recipe("torn", &json!({ "n": n }))?, Determinism::Exact, |dir| {
      fs::write(dir.join("a.txt"), format!("{n}"))?;
      Ok::<_, BoxError>(())
    })?;

    made.push(artifact);
  }

  let manifest = made[0].dir.join("manifest.json");
  let text = fs::read(&manifest)?;
  fs::write(&manifest, &text[..50])?;

  let (manifests, unreadable) = store.scan()?;

  assert_eq!(manifests.iter().map(|m| m.key).collect::<Vec<_>>(), [made[1].key()]);
  assert_eq!(unreadable, [made[0].key()]);

  assert_eq!(store.status()?.artifacts, 1);
  assert_eq!(store.status()?.unreadable, 1);
  assert!(matches!(store.list(), Err(StoreError::Corrupt { .. })));

  assert!(matches!(
    store.gc(the_store::GcOptions::default()),
    Err(StoreError::GcRefused(_))
  ));

  // A verification quarantines it; then the store reads whole again.
  assert!(matches!(
    store.verify(&made[0].key(), true),
    Err(StoreError::Corrupt { .. })
  ));

  assert_eq!(store.status()?.unreadable, 0);
  assert_eq!(store.gc(the_store::GcOptions::default())?.spared, 1);

  Ok(())
}

#[test]
fn a_producer_cannot_publish_a_file_under_an_os_metadata_name() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  for name in ["._notes", ".DS_Store", "sub/Thumbs.db", "desktop.ini", "._dir/a.txt"] {
    let r = recipe("reserved", &json!({ "name": name }))?;

    let result = store.get_or_create(&r, Determinism::Exact, |dir| -> Result<(), BoxError> {
      let path = dir.join(name);

      if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
      }

      fs::write(path, "x")?;

      Ok(())
    });

    assert!(matches!(result, Err(StoreError::ReservedPath(_))), "{name}: {result:?}");
    assert!(!store.contains(&r.key()));
  }

  assert!(matches!(
    the_store::Manifest::check_path("._notes"),
    Err(StoreError::ReservedPath(_))
  ));

  Ok(())
}

#[test]
fn an_artifacts_npy_file_maps_through_the_artifact() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("npy", &json!({}))?;

  let (artifact, _) = store.get_or_create_prehashed(&r, Determinism::Exact, |dir| {
    Ok(vec![NpyWriter::write_array(dir, "x.npy", &[3], &[1_u32, 2, 3])?])
  })?;

  assert_eq!(artifact.npy("x.npy")?.as_slice::<u32>()?, [1, 2, 3]);
  assert!(matches!(artifact.npy("../x.npy"), Err(StoreError::InvalidPath(_))));

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_producer_cannot_publish_a_symbolic_link_or_a_fifo() -> TestResult {
  type Make = fn(&std::path::Path, &std::path::Path) -> std::io::Result<()>;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let outside = tempfile::tempdir()?;
  fs::write(outside.path().join("target.txt"), "outside")?;

  let link: Make = |dir, outside| std::os::unix::fs::symlink(outside.join("target.txt"), dir.join("sub/link.txt"));

  let fifo: Make = |dir, _| {
    let status = std::process::Command::new("mkfifo")
      .arg(dir.join("sub/pipe"))
      .status()?;

    if status.success() {
      Ok(())
    } else {
      Err(std::io::Error::other("mkfifo failed"))
    }
  };

  for (name, make, expected) in [("link", link, "sub/link.txt"), ("fifo", fifo, "sub/pipe")] {
    let r = recipe("special", &json!({ "kind": name }))?;

    let result = store.get_or_create(&r, Determinism::Exact, |dir| -> Result<(), BoxError> {
      fs::create_dir(dir.join("sub"))?;
      fs::write(dir.join("sub/real.txt"), "real")?;
      make(dir, outside.path())?;

      Ok(())
    });

    assert!(
      matches!(&result, Err(StoreError::SpecialFile(path)) if path == expected),
      "{name}: {result:?}"
    );

    assert!(!store.contains(&r.key()), "{name} was published");
    assert_eq!(tmp_entries(&store)?, 0, "{name} left staging behind");
  }

  // Keyed after producing: refused the same way.
  let result = store.create_keyed_after("special late", Determinism::Exact, |dir| {
    std::os::unix::fs::symlink(outside.path().join("target.txt"), dir.join("late.txt"))?;
    Ok((recipe("special.late", &json!({}))?, Vec::new()))
  });

  assert!(matches!(result, Err(StoreError::SpecialFile(path)) if path == "late.txt"));

  Ok(())
}
