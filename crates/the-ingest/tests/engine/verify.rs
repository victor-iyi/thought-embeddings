//! Parity checks: what `verify` refuses, what it records per unit, when it republishes the dataset index, and how
//! parity is carried or lost across builds.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_ingest::testing::CheckedDemo;
use the_ingest::{
  IngestError, Options, Parity, ParityStatus, build, pinned_dataset, pinned_index, pinned_source, verify,
};
use the_store::{Cancel, Key, Outcome, Recipe};

use crate::adapters::{A, B, Grouped, Halting, local};
use crate::support::{reference, workspace};

#[test]
fn parity_is_carried_across_builds_until_the_digest_specification_changes() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  reference(&references, "S1", A);

  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  assert!(!built.index.verified);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  assert!(
    pinned_dataset(&store, "demo").unwrap().unwrap().1.index().verified,
    "the dataset index follows"
  );

  // Same digest specification: the next build keeps the pass without digesting anything.
  let again = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  assert!(again.source.verified && again.index.verified);
  assert_eq!(again.source_key, checked.source_key);

  // A new specification makes the old digest vouch for nothing: the pass is dropped, not carried.
  let bumped = build(&store, &CheckedDemo { spec: 2 }, &root, &Options::default()).unwrap();
  assert!(!bumped.source.verified && !bumped.index.verified);
  assert_eq!(bumped.source.units[0].parity, ParityStatus::Unchecked);
  assert_eq!(bumped.source.units[0].digest, None);
}

#[test]
fn verify_refuses_an_adapter_without_an_independent_reader_and_a_dataset_never_built() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);

  let unbuilt = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default());

  assert!(
    matches!(&unbuilt, Err(IngestError::NotBuilt(dataset)) if dataset == "demo"),
    "{unbuilt:?}"
  );

  build(&store, &local(), &root, &Options::default()).unwrap();

  let unchecked = verify(&store, &local(), &references, &Options::default());

  assert!(
    matches!(&unchecked, Err(IngestError::NoParity(dataset)) if dataset == "demo"),
    "{unchecked:?}"
  );
}

#[test]
fn verify_refuses_a_reference_folder_that_is_missing_or_holds_no_reference_for_any_unit() {
  let (work, root, references, store) = workspace(&[("S1.csv", A)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  let missing = verify(
    &store,
    &CheckedDemo { spec: 1 },
    &work.path().join("nowhere"),
    &Options::default(),
  );

  assert!(
    matches!(&missing, Err(IngestError::NoReferences { reason, .. }) if reason.contains("not a directory")),
    "{missing:?}"
  );

  // A folder of digests for other units is as good as a mistyped path.
  reference(&references, "S9", A);

  let unrelated = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default());

  assert!(
    matches!(&unrelated, Err(IngestError::NoReferences { reason, .. }) if reason.contains("any of the 1 units")),
    "{unrelated:?}"
  );

  assert_eq!(
    pinned_source(&store, "demo").unwrap().unwrap().0,
    built.source_key,
    "a refused verify publishes nothing"
  );
}

#[test]
fn a_reference_computed_from_another_source_is_refused_and_one_from_this_source_is_accepted() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let sidecar = references.join("S1.source.json");

  let other = Key::from(blake3::hash(B.as_bytes()));
  fs::write(&sidecar, format!(r#"{{"source_blake3": "{other}"}}"#)).unwrap();

  match verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()) {
    Err(IngestError::StaleReference { file, theirs, ours, .. }) => {
      assert_eq!(file, "S1.csv");
      assert_eq!(theirs, other);
      assert_eq!(ours, Key::from(blake3::hash(A.as_bytes())));
    }
    result => panic!("expected a stale reference, got {result:?}"),
  }

  let ours = Key::from(blake3::hash(A.as_bytes()));
  fs::write(&sidecar, format!(r#"{{"source_blake3": "{ours}"}}"#)).unwrap();

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  fs::write(&sidecar, b"{").unwrap();

  let unreadable = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default());
  assert!(matches!(unreadable, Err(IngestError::Json { .. })), "{unreadable:?}");
}

#[test]
fn verify_reports_each_unit_as_passed_failed_or_missing_and_the_gate_follows() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B), ("S3.csv", A)]);
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);
  reference(&references, "S2", A);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!((checked.checked(), checked.failed()), (2, 1));
  assert_eq!(checked.missing(), ["S3.csv"]);

  let states: Vec<_> = checked
    .units
    .iter()
    .map(|u| (u.name.as_str(), u.status.state()))
    .collect();

  assert_eq!(
    states,
    [
      ("S1.csv", the_ingest::ParityState::Pass),
      ("S2.csv", the_ingest::ParityState::Fail),
      ("S3.csv", the_ingest::ParityState::Unchecked)
    ]
  );

  assert!(matches!(
    checked.units[1].status,
    ParityStatus::Fail {
      patterns: 1,
      mismatched: 1,
      ..
    }
  ));

  assert!(!checked.source.verified);

  match the_ingest::verified_source(&store, "demo") {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(
        (unchecked, failed),
        (vec!["S3.csv".to_owned()], vec!["S2.csv".to_owned()])
      );
    }
    other => panic!("expected the gate to refuse, got {other:?}"),
  }

  // Fixing the source of the failure and adding the missing reference passes every unit.
  fs::write(root.join("S2.csv"), A).unwrap();
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S3", A);

  let fixed = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!((fixed.checked(), fixed.failed(), fixed.missing().len()), (3, 0, 0));

  let (key, index) = the_ingest::verified_source(&store, "demo").unwrap();
  assert_eq!((key, index.units.len()), (fixed.source_key, 3));
}

#[test]
fn a_lost_source_index_costs_only_the_parity_it_carried() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  let artifact = store.get(&checked.source_key).unwrap().unwrap();
  fs::remove_dir_all(&artifact.dir).unwrap();

  let lost = pinned_source(&store, "demo");

  assert!(
    matches!(lost, Err(IngestError::LostIndex(key)) if key == checked.source_key),
    "{lost:?}"
  );

  let rebuilt = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  assert_eq!(rebuilt.parsed(), 0, "the native artifact was not lost");
  assert_eq!(rebuilt.source.units[0].parity, ParityStatus::Unchecked);
  assert!(!rebuilt.index.verified);
}

#[test]
fn verify_republishes_the_dataset_index_only_if_it_was_lowered_from_the_verified_source() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let both = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!(both.capabilities(), both.index.capabilities.as_slice());

  fs::remove_file(root.join("S2.csv")).unwrap();

  let one = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  // The dataset pin is moved back to the two-unit index: it was not lowered from the one-unit source.
  store
    .pin(&the_ir::DatasetId::from_static("demo").pin(), &both.key)
    .unwrap();

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);
  assert_eq!(checked.dataset, None);

  assert_eq!(
    pinned_dataset(&store, "demo").unwrap().unwrap().0,
    both.key,
    "the pin is left alone"
  );

  store
    .pin(&the_ir::DatasetId::from_static("demo").pin(), &one.key)
    .unwrap();

  let republished = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let key = republished.dataset.unwrap();

  assert_ne!(key, one.key, "the verification is part of the index");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, key);
  assert!(dataset.index().verified);
}

#[test]
fn a_cancelled_verify_changes_no_pin() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let options = Options::default();
  options.cancel.cancel();

  assert!(
    verify(&store, &CheckedDemo { spec: 1 }, &references, &options)
      .unwrap_err()
      .is_cancelled()
  );

  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, built.source_key);
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, built.key);
}

#[test]
fn verify_does_not_republish_a_dataset_index_lowered_from_other_bytes_of_the_same_files() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let from_a = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  fs::write(root.join("S1.csv"), B).unwrap();

  let from_b = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  assert_ne!(from_a.key, from_b.key);

  // As a build interrupted between its two pins leaves it: the source pin is B's, the dataset pin still A's index,
  // whose one recording has the same subject and task as B's but was lowered from A.
  store
    .pin(&the_ir::DatasetId::from_static("demo").pin(), &from_a.key)
    .unwrap();
  reference(&references, "S1", B);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified, "B's parse passes");
  assert_eq!(checked.dataset, None, "A's recordings are not vouched for by B's check");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, from_a.key, "the pin is left alone");
  assert!(!dataset.index().verified);

  // Pointed at B's own index, the same verify republishes it, verified.
  store
    .pin(&the_ir::DatasetId::from_static("demo").pin(), &from_b.key)
    .unwrap();

  let republished = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let key = republished.dataset.unwrap();

  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, key);

  assert_eq!(
    pinned_dataset(&store, "demo").unwrap().unwrap().1.index().recordings[0].key,
    from_b.units[0].recording
  );
}

#[test]
fn verify_republishes_an_index_whose_recordings_another_native_artifact_lowers_to_alike() {
  // Early cutoff: a comment changes the native artifact but not the group the lowering reads, so the recording, and
  // the index holding it, are exactly what the commented source lowers to.
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let plain = build(&store, &Grouped, &root, &Options::default()).unwrap();
  fs::write(root.join("S1.csv"), format!("# a comment\n{A}")).unwrap();

  let commented = build(&store, &Grouped, &root, &Options::default()).unwrap();
  assert_ne!(commented.source.units[0].native, plain.source.units[0].native);
  assert_eq!(commented.units[0].recording, plain.units[0].recording);

  reference(&references, "S1", A);

  let checked = verify(&store, &Grouped, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  let key = checked
    .dataset
    .expect("the index holds what the verified source lowers to");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, key);
  assert!(dataset.index().verified);
}

#[test]
fn a_verify_cancelled_while_digesting_stops_the_other_units_and_changes_neither_pin() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B), ("S3.csv", A)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  for stem in ["S1", "S2", "S3"] {
    reference(&references, stem, A);
  }

  let halting = Halting {
    digests: AtomicUsize::new(0),
  };

  // One unit at a time, so the unit whose digest cancels the run is the only one that started.
  let options = Options::new(Cancel::new()).with_jobs(Some(1));

  let error = verify(&store, &halting, &references, &options).unwrap_err();
  assert!(error.is_cancelled(), "{error}");

  assert_eq!(
    halting.digests.load(Ordering::SeqCst),
    1,
    "no unit starts after the cancellation"
  );

  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, built.source_key);
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, built.key);
}

#[test]
fn a_parity_check_and_a_build_name_one_dataset_index_when_unit_names_do_not_sort_like_subjects() {
  // By name the units are `a_S2.csv`, `b_S1.csv`; the index lists subject S1 before S2.
  let (_work, root, references, store) = workspace(&[("b_S1.csv", A), ("a_S2.csv", B)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  let names: Vec<&str> = built.source.units.iter().map(|u| u.name.as_str()).collect();
  let subjects: Vec<&str> = built.index.recordings.iter().map(|r| r.id.subject.as_str()).collect();

  assert_eq!((names, subjects), (vec!["a_S2.csv", "b_S1.csv"], vec!["S1", "S2"]));

  reference(&references, "b_S1", A);
  reference(&references, "a_S2", B);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let verified = checked.dataset.expect("the index is republished, verified");

  assert_ne!(verified, built.key);

  // The build after the check asks for the index the check published: it finds it and does nothing.
  let again = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert!(again.nothing_done(), "{:?}", again.outcome);
  assert_eq!(again.key, verified);
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, verified);
}

#[test]
fn a_second_parity_check_opens_no_native_artifact() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let first = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!(first.units[0].outcome, Some(Outcome::Created));

  // With the native artifact gone, only a check that never opens it can pass.
  let native = built.source.units[0].native.unwrap();
  fs::remove_dir_all(store.get(&native).unwrap().unwrap().dir).unwrap();

  assert!(!store.contains(&native));

  let second = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();

  assert_eq!(second.units[0].outcome, Some(Outcome::Hit));
  assert_eq!(second.units[0].status, first.units[0].status);
  assert_eq!((second.source_key, second.dataset), (first.source_key, first.dataset));

  // A digest that must be computed still needs the artifact, and says which is missing.
  let other = verify(&store, &CheckedDemo { spec: 2 }, &references, &Options::default()).unwrap_err();

  let IngestError::Files { failures, .. } = &other else {
    panic!("expected the unit to fail, got {other}");
  };

  assert!(failures[0].1.contains(&native.to_hex()), "{failures:?}");
}

#[test]
fn a_comparison_is_keyed_by_the_content_of_its_reference_which_the_store_then_knows() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let unit = &checked.source.units[0];
  let theirs = Key::from(blake3::hash(&fs::read(references.join("S1.json")).unwrap()));

  let expected = Recipe::new("ingest.parity", Parity::producer(&CheckedDemo { spec: 1 }))
    .input(unit.digest.unwrap())
    .params(&serde_json::json!({ "reference_blake3": theirs }))
    .unwrap()
    .key();

  assert_eq!(unit.parity.key(), Some(expected));

  // The store remembers the reference's fingerprint under its stamp: the next check reads the file no more.
  assert_eq!(
    store.cached_fingerprint(references.join("S1.json")).unwrap(),
    Some(theirs)
  );

  // Another reference is another comparison.
  reference(&references, "S1", B);

  let failed = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!((failed.failed(), failed.units[0].outcome), (1, Some(Outcome::Created)));
  assert_ne!(failed.source.units[0].parity.key(), Some(expected));

  // A reference the store knows, met by a digest specified anew: the comparison runs on the file's bytes, which its
  // unchanged stamp vouches for.
  let known = store.cached_fingerprint(references.join("S1.json")).unwrap();
  let respecified = verify(&store, &CheckedDemo { spec: 2 }, &references, &Options::default()).unwrap();

  assert!(known.is_some());
  assert_eq!(
    (respecified.failed(), respecified.units[0].outcome),
    (1, Some(Outcome::Created))
  );
  assert_eq!(store.cached_fingerprint(references.join("S1.json")).unwrap(), known);
}

/// Every file of the artifact `key` in `store`, by its path in the artifact.
fn artifact_files(store: &the_store::Store, key: &Key) -> Vec<(String, Vec<u8>)> {
  let artifact = store.get(key).unwrap().unwrap();

  artifact
    .manifest
    .files
    .iter()
    .map(|entry| (entry.path.clone(), fs::read(artifact.dir.join(&entry.path)).unwrap()))
    .collect()
}

#[test]
fn verify_states_the_pinned_dataset_index_again_without_opening_a_recording() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  reference(&references, "S1", A);
  reference(&references, "S2", B);

  // Every recording is gone from the store: an index rebuilt from them could not be.
  let recordings: Vec<_> = built
    .index
    .recordings
    .iter()
    .map(|entry| store.get(&entry.key).unwrap().unwrap())
    .collect();

  let aside = store.root().join("recordings-aside");
  fs::create_dir_all(&aside).unwrap();

  for (n, recording) in recordings.iter().enumerate() {
    fs::rename(&recording.dir, aside.join(n.to_string())).unwrap();
  }

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let restated = checked.dataset.expect("the pinned index was lowered from this source");

  assert!(checked.source.verified);
  assert_ne!(restated, built.key, "the verification is part of the index");

  let (pinned, index) = pinned_index(&store, "demo").unwrap().unwrap();

  assert_eq!(pinned, restated);
  assert!(index.verified);
  assert_eq!(
    index.recordings, built.index.recordings,
    "the same recordings, in the same order"
  );
  assert_eq!(index.capabilities, built.index.capabilities);

  let from_the_index = artifact_files(&store, &restated);

  // The recordings come back, and the restated index is dropped: a build now writes the verified index from the
  // recordings themselves, under the same key and with the same bytes.
  for (n, recording) in recordings.iter().enumerate() {
    fs::rename(aside.join(n.to_string()), &recording.dir).unwrap();
  }

  fs::remove_dir_all(store.get(&restated).unwrap().unwrap().dir).unwrap();

  let rebuilt = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!((rebuilt.key, rebuilt.outcome), (restated, Outcome::Created));
  assert!(rebuilt.index.verified);
  assert_eq!(rebuilt.index, index);
  assert_eq!(artifact_files(&store, &rebuilt.key), from_the_index);
}

#[test]
fn a_pinned_dataset_index_that_is_gone_reads_as_lost_not_as_never_built() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);

  assert!(pinned_index(&store, "demo").unwrap().is_none(), "never built");

  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  let (key, index) = pinned_index(&store, "demo").unwrap().unwrap();

  assert_eq!((key, &index), (built.key, &built.index));
  assert_eq!(&index, pinned_dataset(&store, "demo").unwrap().unwrap().1.index());

  // The index artifact goes; its pin stays.
  let artifact = store.get(&built.key).unwrap().unwrap();
  fs::remove_dir_all(&artifact.dir).unwrap();

  for lost in [
    pinned_index(&store, "demo").map(|_| ()),
    pinned_dataset(&store, "demo").map(|_| ()),
  ] {
    assert!(
      matches!(lost, Err(IngestError::LostIndex(lost)) if lost == built.key),
      "one error for a pinned index that is gone, whichever reader asks"
    );
  }

  // A parity check does not republish around a lost index either.
  reference(&references, "S1", A);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default());

  assert!(
    matches!(checked, Err(IngestError::LostIndex(lost)) if lost == built.key),
    "{checked:?}"
  );

  // The parity it found is kept all the same: the source's pin moved before the dataset index failed it.
  let (source_key, source) = pinned_source(&store, "demo").unwrap().unwrap();

  assert_ne!(source_key, built.source_key);
  assert!(source.verified, "the next build carries the pass");
}

#[test]
fn verify_states_again_only_an_index_the_dataset_producer_wrote_and_builds_any_other_from_the_recordings() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let built = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  let honest = built.index.clone();

  // An index over the same recordings under the same card, whose computed fields differ: what another version of
  // the index producer could have written. It is published under a recipe of its own and pinned as the dataset.
  let published = store.get(&built.key).unwrap().unwrap();

  let mut other = honest.clone();
  other.shared_texts = 999;
  other.capabilities.clear();
  other.recordings.reverse();

  let recipe = Recipe::new("older.dataset", the_store::Producer::built_in("older-producer", "1"));

  let (foreign, _) = store
    .get_or_create(&recipe, the_store::Determinism::Exact, |dir| {
      fs::create_dir_all(dir.join("text"))?;

      for entry in &published.manifest.files {
        if entry.path != "dataset.json" {
          fs::copy(published.dir.join(&entry.path), dir.join(&entry.path))?;
        }
      }

      fs::write(dir.join("dataset.json"), serde_json::to_vec_pretty(&other)?)?;

      Ok(())
    })
    .unwrap();

  store
    .pin(&the_ir::DatasetId::from_static("demo").pin(), &foreign.key())
    .unwrap();

  reference(&references, "S1", A);
  reference(&references, "S2", B);

  let checked = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let restated = checked.dataset.expect("it holds the recordings this source lowers to");
  let (pinned, index) = pinned_index(&store, "demo").unwrap().unwrap();

  assert_eq!(pinned, restated);
  assert!(index.verified);

  // What is published under the producer's key is what the producer computes, not what the pinned index said.
  assert_eq!(index.shared_texts, honest.shared_texts);
  assert_eq!(index.capabilities, honest.capabilities);
  assert_eq!(index.recordings, honest.recordings, "in the build's order");

  // A later build asks for the same key and is served the same honest index.
  let rebuilt = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!((rebuilt.key, rebuilt.outcome), (restated, Outcome::Hit));
  assert_eq!(rebuilt.index, index);
}

#[test]
fn a_check_is_refused_for_a_missing_reference_unless_allowed_and_for_any_failure_new_or_carried() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  // S1 passes; S2 has no reference.
  reference(&references, "S1", A);

  let partial = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();
  let refused = partial.require(false).unwrap_err();

  assert!(
    matches!(&refused, IngestError::ParityIncomplete { total: 2, missing, failed } if missing == &["S2.csv"] && failed.is_empty()),
    "{refused:?}"
  );

  assert!(partial.require(true).is_ok(), "a partial check, accepted as one");
  assert!(!partial.source.verified, "which still verifies nothing");

  // S2 is compared with the digest of other bytes: it fails, and no allowance covers that.
  reference(&references, "S2", A);

  let failing = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();

  for allow_missing in [false, true] {
    let refused = failing.require(allow_missing).unwrap_err();

    assert!(
      matches!(&refused, IngestError::ParityIncomplete { missing, failed, .. } if missing.is_empty() && failed == &["S2.csv"]),
      "{refused:?}"
    );
  }

  // The failing reference is taken away: S2 is not compared again, and its failure is still a failure.
  fs::remove_file(references.join("S2.json")).unwrap();

  let carried = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();

  assert_eq!(
    (carried.checked(), carried.failed()),
    (1, 0),
    "this run compared S1 alone"
  );

  let refused = carried.require(true).unwrap_err();

  assert_eq!(refused.to_string(), "parity failed for S2.csv");

  assert_eq!(
    carried.require(false).unwrap_err().to_string(),
    "1 of 2 units have no reference digest: S2.csv; parity failed for S2.csv"
  );

  // Every unit passing is a complete check.
  reference(&references, "S2", B);

  let complete = verify(&store, &CheckedDemo { spec: 1 }, &references, &Options::default()).unwrap();

  assert!(complete.require(false).is_ok() && complete.source.verified);
}
