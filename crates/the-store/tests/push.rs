//! Sharing with the tier by hand: `without_tier`, `push_one` and its answers when stores race, the tier's manifest
//! alone, and setting a local copy aside.

mod common;

use std::fs;
use std::path::Path;
use std::sync::{Arc, Barrier};

use common::{TestResult, object_dir, shared};
use the_store::{Determinism, DirTier, Key, Store, StoreError, Tier};

/// Publishes `shared(round)` in `store` without touching any tier, holding `text` in `value.txt`.
fn publish_local(store: &Store, round: usize, text: &'static str) -> Result<the_store::Artifact, StoreError> {
  Ok(
    store
      .without_tier()
      .get_or_create(&shared(round)?, Determinism::Recipe, common::writes(text))?
      .0,
  )
}

/// Two stores with two roots on one tier, each holding its own bytes under the one key `shared(0)`: the first has
/// published its copy to the tier, the second only locally.
struct Rivals {
  /// The tier's folder and the two stores' roots, removed when the test ends.
  _dirs: [tempfile::TempDir; 3],
  /// The tier's folder.
  drive: std::path::PathBuf,
  /// The store that published to the tier first.
  first: Store,
  /// The store that holds other bytes under the key, locally only.
  second: Store,
  /// The first store's copy, the one on the tier.
  theirs: the_store::Artifact,
  /// The second store's copy.
  ours: the_store::Artifact,
}

/// Sets up [`Rivals`].
fn rivals() -> Result<Rivals, Box<dyn std::error::Error>> {
  let dirs = [tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?];
  let drive = dirs[0].path().to_owned();
  let first = Store::open(dirs[1].path())?.with_remote(DirTier::open(&drive)?);
  let second = Store::open(dirs[2].path())?.with_remote(DirTier::open(&drive)?);

  let (theirs, _) = first.get_or_create(&shared(0)?, Determinism::Recipe, common::writes("theirs"))?;
  let ours = publish_local(&second, 0, "ours")?;

  assert_ne!(theirs.manifest.output, ours.manifest.output);

  Ok(Rivals {
    _dirs: dirs,
    drive,
    first,
    second,
    theirs,
    ours,
  })
}

/// Every file of the tier's copy of `key`, with its bytes, sorted by name.
fn tier_files(drive: &Path, key: &Key) -> Result<Vec<(String, Vec<u8>)>, std::io::Error> {
  let mut files = Vec::new();

  for entry in fs::read_dir(object_dir(drive, key))? {
    let entry = entry?;
    files.push((
      entry.file_name().to_string_lossy().into_owned(),
      fs::read(entry.path())?,
    ));
  }

  files.sort();

  Ok(files)
}

#[test]
fn without_tier_publishes_nothing_remote() -> TestResult {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  let quiet = store.without_tier();

  assert!(store.has_remote() && !quiet.has_remote());
  assert_eq!(quiet.root(), store.root());

  let artifact = publish_local(&store, 0, "local only")?;

  assert!(store.contains(&artifact.key()), "the same local store");
  assert!(!DirTier::open(drive.path())?.has(&artifact.key())?);
  assert_eq!(quiet.push()?, 0, "and it pushes nothing either");
  assert_eq!(fs::read_dir(drive.path().join("objects"))?.count(), 0);

  Ok(())
}

#[test]
fn a_push_marks_a_tier_made_before_markers_once_and_opening_it_adds_no_call() -> TestResult {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  // A tier as one was laid out before markers: its folders, no marker.
  fs::create_dir_all(drive.path().join("objects"))?;
  fs::create_dir_all(drive.path().join("claims"))?;
  let marker = drive.path().join(the_store::TIER_MARKER);

  let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  assert!(!marker.exists(), "opening an existing tier writes nothing");

  publish_local(&store, 0, "pushed later")?;
  store.push()?;
  assert!(marker.is_file(), "the push marked it");

  let written = fs::metadata(&marker)?.modified()?;
  store.push()?;
  assert_eq!(
    fs::metadata(&marker)?.modified()?,
    written,
    "once: a marked tier is only looked at"
  );

  Ok(())
}

#[test]
fn push_one_answers_uploaded_then_same_and_no_tier_without_one() -> TestResult {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  let artifact = publish_local(&store, 0, "pushed")?;

  assert_eq!(
    store.without_tier().push_one(&artifact.key())?,
    the_store::Pushed::NoTier
  );

  assert!(
    !DirTier::open(drive.path())?.has(&artifact.key())?,
    "nothing went up without a tier"
  );

  assert_eq!(store.push_one(&artifact.key())?, the_store::Pushed::Uploaded);
  assert_eq!(store.tier_manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));
  assert_eq!(store.push_one(&artifact.key())?, the_store::Pushed::Same);

  // Typed, so an uploader never takes it for a mount that failed and tries again.
  let absent = shared(1)?.key();
  let refused = store.push_one(&absent);

  assert!(
    matches!(&refused, Err(StoreError::NothingToPush { key }) if *key == absent),
    "nothing local to push: {refused:?}"
  );

  Ok(())
}

#[test]
fn push_one_answers_differs_and_uploads_nothing_when_the_tier_holds_other_bytes() -> TestResult {
  let rivals = rivals()?;
  let key = rivals.ours.key();
  let before = tier_files(&rivals.drive, &key)?;

  assert_eq!(
    rivals.second.push_one(&key)?,
    the_store::Pushed::Differs {
      theirs: rivals.theirs.manifest.output
    }
  );

  assert_eq!(tier_files(&rivals.drive, &key)?, before, "the tier's copy is untouched");

  assert_eq!(
    fs::read_dir(rivals.drive.join("tmp"))?.count(),
    0,
    "nothing was uploaded"
  );

  Ok(())
}

#[test]
fn two_stores_pushing_other_bytes_under_one_key_never_both_read_uploaded() -> TestResult {
  // Opened and published once, each store with its own bytes under the one key: a round races the two pushes and
  // nothing else. The tier's copy goes between rounds, with its shard folder, so every round meets a tier that
  // holds nothing, as a new one does.
  let (drive, roots) = (tempfile::tempdir()?, [tempfile::tempdir()?, tempfile::tempdir()?]);

  let stores = [
    Store::open(roots[0].path())?.with_remote(DirTier::open(drive.path())?),
    Store::open(roots[1].path())?.with_remote(DirTier::open(drive.path())?),
  ];

  let outputs = [
    publish_local(&stores[0], 0, "from a")?.manifest.output,
    publish_local(&stores[1], 0, "from b")?.manifest.output,
  ];

  let key = shared(0)?.key();
  let on_tier = object_dir(drive.path(), &key);
  let mut last_winner = 0;

  for round in 0..300 {
    if round > 0 {
      fs::remove_dir_all(on_tier.parent().ok_or("a copy lies in its shard folder")?)?;
    }

    let barrier = Arc::new(Barrier::new(2));

    let pushers: Vec<_> = stores
      .iter()
      .map(|store| {
        let (store, barrier) = (store.clone(), Arc::clone(&barrier));

        std::thread::spawn(move || {
          barrier.wait();
          store.push_one(&key)
        })
      })
      .collect();

    let mut answers = Vec::new();

    for pusher in pushers {
      answers.push(pusher.join().map_err(|_| "pusher panicked")??);
    }

    let winner = match answers.as_slice() {
      [the_store::Pushed::Uploaded, the_store::Pushed::Differs { theirs }] if *theirs == outputs[0] => 0,
      [the_store::Pushed::Differs { theirs }, the_store::Pushed::Uploaded] if *theirs == outputs[1] => 1,
      other => return Err(format!("round {round}: {other:?}").into()),
    };

    // The tier's copy verifies, and it is the winner's: a manifest that describes the key, every file it lists
    // there with the bytes it records, and nothing beside them.
    let manifest = stores[winner].tier_manifest(&key)?.ok_or("the tier holds the key")?;

    assert_eq!(manifest.output, outputs[winner], "round {round}");

    assert_eq!(
      fs::read_dir(&on_tier)?.count(),
      manifest.files.len() + 1,
      "round {round}: the files and the manifest, no more"
    );

    for entry in &manifest.files {
      common::assert_entry_matches_disk(&on_tier, entry)?;
    }

    last_winner = winner;
  }

  // And a third machine reads the copy through its own store, which verifies what it fetches.
  let elsewhere = tempfile::tempdir()?;
  let reader = Store::open(elsewhere.path())?.with_remote(DirTier::open(drive.path())?);
  let fetched = reader.get(&key)?.ok_or("the tier holds the key")?;

  assert_eq!(fetched.manifest.output, outputs[last_winner]);

  Ok(())
}

#[test]
fn tier_manifest_is_the_tiers_alone() -> TestResult {
  let rivals = rivals()?;
  let key = rivals.ours.key();

  assert_eq!(
    rivals.second.manifest(&key)?.as_ref(),
    Some(&rivals.ours.manifest),
    "the local copy comes first"
  );

  assert_eq!(
    rivals.second.tier_manifest(&key)?.as_ref(),
    Some(&rivals.theirs.manifest)
  );

  assert_eq!(
    rivals.second.without_tier().tier_manifest(&key)?,
    None,
    "no tier, no manifest"
  );

  assert_eq!(
    rivals.second.tier_manifest(&shared(1)?.key())?,
    None,
    "a key the tier lacks"
  );

  Ok(())
}

#[test]
fn set_aside_moves_only_the_copy_holding_the_output_named_and_the_key_then_reads_from_the_tier() -> TestResult {
  let rivals = rivals()?;
  let (store, key) = (&rivals.second, rivals.ours.key());
  let quarantine = store.root().join("quarantine");
  let tier_before = tier_files(&rivals.drive, &key)?;
  store.pin("run.head", &key)?;

  // Named after the tier's output, which this store does not hold: nothing moves.
  assert!(!store.set_aside(&key, &rivals.theirs.manifest.output)?);
  assert!(store.contains(&key));
  assert_eq!(fs::read_dir(&quarantine)?.count(), 0);

  assert!(store.set_aside(&key, &rivals.ours.manifest.output)?);

  assert!(
    !store.set_aside(&key, &rivals.ours.manifest.output)?,
    "nothing left to move"
  );

  assert!(!store.contains(&key));

  let entries: Vec<String> = fs::read_dir(&quarantine)?
    .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
    .collect::<Result<_, _>>()?;

  assert_eq!(entries.len(), 1);

  assert!(
    entries[0].starts_with(&key.to_hex()) && entries[0].contains("aside"),
    "{entries:?}"
  );

  let status = store.status()?;
  assert_eq!((status.set_aside, status.quarantined), (1, 0), "set aside, not corrupt");

  assert_eq!(
    tier_files(&rivals.drive, &key)?,
    tier_before,
    "the tier is never touched"
  );

  assert_eq!(store.pinned("run.head")?, Some(key), "a pin is left as it was");

  // The key now reads from the tier.
  let fetched = store.get(&key)?.ok_or("the tier holds it")?;
  assert_eq!(fetched.manifest.output, rivals.theirs.manifest.output);
  assert_eq!(fs::read(fetched.path("value.txt")?)?, b"theirs");

  // Collected as a quarantined copy is: once old enough, under its key's lock.
  let report = store.gc(common::COLLECT_ALL)?;
  assert_eq!(report.old_quarantine, 1);
  assert_eq!(fs::read_dir(&quarantine)?.count(), 0);
  assert_eq!(store.status()?.set_aside, 0);

  Ok(())
}

#[test]
fn set_aside_without_a_local_copy_moves_nothing() -> TestResult {
  let rivals = rivals()?;
  let key = rivals.theirs.key();
  let empty = Store::open(rivals.second.root().join("elsewhere"))?;

  assert!(!empty.set_aside(&key, &rivals.theirs.manifest.output)?);
  assert_eq!(fs::read_dir(empty.root().join("quarantine"))?.count(), 0);
  assert!(rivals.first.contains(&key), "another store's copy is not this store's");

  Ok(())
}

#[test]
fn push_verifies_each_local_copy_and_never_uploads_a_corrupt_one() -> TestResult {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);

  let sound = publish_local(&store, 0, "sound")?;
  let damaged = publish_local(&store, 1, "fine")?;
  fs::write(damaged.path("value.txt")?, "lost")?;

  assert_eq!(store.push()?, 1, "only the sound copy goes");

  let tier = DirTier::open(drive.path())?;
  assert!(tier.has(&sound.key())?);
  assert!(!tier.has(&damaged.key())?, "a corrupt copy never reaches the tier");
  assert!(!store.contains(&damaged.key()), "it was quarantined instead");

  Ok(())
}
