//! The engine running the ZuCo adapter on a store: build and rebuild, verification against reference digests,
//! cancellation, and healing a damaged index.

use std::fs;
use std::path::Path;

use the_adapter::parity::Digest;
use the_data::zuco::layout::EEG_CHANNELS;
use the_data::zuco1::ZUCO1;
use the_ingest::{BuildSummary, IngestError, Options, ParityStatus, VerifySummary, pinned_source, verified_source};
use the_store::{Cancel, Determinism, Recipe, Store, StoreError};

use crate::oracle::Oracle;
use crate::synthetic::{Noise, SENTENCE, corpus_value, nan, single, structure, text, write_corpus_file};
use crate::{single_sentence, write_l2};

/// The dataset every test here builds.
const DATASET: &str = "zuco1";

/// Builds the source folder `root` into `store` with the ZuCo 1.0 adapter.
fn build(store: &Store, root: &Path) -> BuildSummary {
  the_ingest::build(store, &ZUCO1, root, &Options::default()).unwrap()
}

/// Verifies the pinned build of `store` against the reference digests in `references`.
fn verify(store: &Store, references: &Path) -> Result<VerifySummary, IngestError> {
  the_ingest::verify(store, &ZUCO1, references, &Options::default())
}

/// Writes a two-file corpus into `dir` (the synthetic corpus and a one-sentence file), and a file that is no unit.
fn corpus(dir: &Path) {
  let value = corpus_value();
  write_corpus_file(dir, "resultsZAA_NR.mat", &value);

  write_corpus_file(
    dir,
    "resultsZAB_SR.mat",
    &structure(
      &SENTENCE,
      vec![vec![
        text("x"),
        single(105, Noise(3).rows(4, EEG_CHANNELS)),
        nan(),
        nan(),
      ]],
    ),
  );

  fs::write(dir.join("notes.txt"), "ignored").unwrap();
}

#[test]
fn a_second_build_is_all_hits_and_keeps_the_same_indexes() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();

  let first = build(&store, work.path());
  let second = build(&store, work.path());

  assert_eq!((first.parsed(), first.lowered()), (2, 2));
  assert!(second.nothing_done());
  assert_eq!((first.source_key, first.key), (second.source_key, second.key));
  assert_eq!(second.source.units.len(), 2);
  assert!(second.source.units.iter().all(|u| u.parity == ParityStatus::Unchecked));
  assert_eq!(second.source.units[1].summary["sentences"], 1);

  // The first build hashed each source in the pass that parsed it; the store now knows both without reading them.
  for unit in &second.source.units {
    let path = work.path().join(&unit.sources[0].path);
    assert_eq!(store.cached_fingerprint(&path).unwrap(), Some(unit.sources[0].blake3));

    assert_eq!(
      unit.sources[0].blake3,
      the_store::Key::from(blake3::hash(&fs::read(&path).unwrap()))
    );
  }
}

#[test]
fn a_parsed_but_unchecked_corpus_is_pinned_unverified_and_the_gate_refuses_it() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();

  let parsed = build(&store, work.path());

  assert!(!parsed.source.verified && !parsed.index.verified);

  let (_, pinned) = pinned_source(&store, DATASET).unwrap().unwrap();
  assert!(!pinned.verified, "status and resume still see the pinned index");

  match pinned.require_verified() {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(unchecked, ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]);
      assert_eq!(failed, [] as [String; 0]);
    }
    other => panic!("expected Unverified, got {other:?}"),
  }

  assert!(matches!(
    verified_source(&store, DATASET),
    Err(IngestError::Unverified { .. })
  ));
}

/// Writes `digest` as the reference `<stem>.json` in `references`, as `tools/parity` would.
fn write_reference(references: &Path, stem: &str, digest: &Digest) {
  fs::write(
    references.join(format!("{stem}.json")),
    the_adapter::parity::to_json(digest).unwrap(),
  )
  .unwrap();
}

#[test]
fn only_a_corpus_whose_every_file_passes_is_verified() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  build(&store, work.path());

  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));

  let partial = verify(&store, &references).unwrap();
  assert!(!partial.source.verified, "one file has no reference");
  assert_eq!(partial.missing(), ["resultsZAB_SR.mat"]);
  assert_eq!((partial.checked(), partial.failed()), (1, 0));

  write_reference(&references, "resultsZAB_SR", &Oracle::digest(&single_sentence()));

  let full = verify(&store, &references).unwrap();
  assert!(full.source.verified);

  full.source.require_verified().unwrap();

  let (key, _) = verified_source(&store, DATASET).unwrap();
  assert_eq!(key, full.source_key);

  // The dataset index is republished with the verification.
  let (_, dataset) = the_ingest::pinned_dataset(&store, DATASET).unwrap().unwrap();
  assert!(dataset.index().verified);

  assert_eq!(
    Some(the_ingest::pinned_dataset(&store, DATASET).unwrap().unwrap().0),
    full.dataset
  );
}

#[test]
fn verify_refuses_a_missing_or_empty_reference_directory() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = build(&store, work.path());

  let typo = work.path().join("no-such-dir");
  assert!(matches!(verify(&store, &typo), Err(IngestError::NoReferences { .. })));

  let empty = work.path().join("empty");
  fs::create_dir(&empty).unwrap();
  fs::write(empty.join("resultsZZZ_NR.json"), "{}").unwrap();

  assert!(matches!(verify(&store, &empty), Err(IngestError::NoReferences { .. })));

  assert_eq!(
    pinned_source(&store, DATASET).unwrap().unwrap().0,
    parsed.source_key,
    "a refused verify changes nothing"
  );
}

#[test]
fn a_reference_computed_from_another_source_is_refused() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = build(&store, work.path());
  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));

  let sidecar = references.join("resultsZAA_NR.source.json");

  fs::write(&sidecar, format!("{{\"source_blake3\": \"{}\"}}", "0".repeat(64))).unwrap();

  assert!(matches!(
    verify(&store, &references),
    Err(IngestError::StaleReference { .. })
  ));

  let source = parsed.source.units[0].sources[0].blake3;

  fs::write(
    &sidecar,
    format!("{{\"source_blake3\": \"{source}\", \"scipy\": \"1.18.1\"}}"),
  )
  .unwrap();

  let summary = verify(&store, &references).unwrap();
  assert!(matches!(summary.source.units[0].parity, ParityStatus::Pass { .. }));
}

#[test]
fn verify_passes_on_a_true_reference_and_fails_on_a_wrong_one() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  build(&store, work.path());

  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();

  let mut truth = Oracle::digest(&corpus_value());

  fs::write(
    references.join("resultsZAA_NR.json"),
    the_adapter::parity::to_json(&truth).unwrap(),
  )
  .unwrap();

  let summary = verify(&store, &references).unwrap();
  assert!(matches!(summary.source.units[0].parity, ParityStatus::Pass { .. }));

  assert_eq!(
    summary.source.units[1].parity,
    ParityStatus::Unchecked,
    "no reference for this one"
  );

  assert!(!summary.source.verified);

  // A build after verify carries the parity forward: same index, nothing redone.
  let again = build(&store, work.path());
  assert_eq!(again.source_key, summary.source_key);
  assert!(again.nothing_done() || again.outcome == the_store::Outcome::Hit);

  truth.get_mut("sentenceData.content").unwrap().count += 1;

  fs::write(
    references.join("resultsZAA_NR.json"),
    the_adapter::parity::to_json(&truth).unwrap(),
  )
  .unwrap();

  let failed = verify(&store, &references).unwrap();

  assert!(matches!(
    failed.source.units[0].parity,
    ParityStatus::Fail { mismatched: 1, .. }
  ));

  assert_eq!(failed.failed(), 1);

  assert!(matches!(
    failed.source.require_verified(),
    Err(IngestError::Unverified { failed, .. }) if failed == ["resultsZAA_NR.mat"]
  ));
}

#[test]
fn a_parse_cancelled_mid_file_publishes_nothing_and_leaves_no_staging() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  let recipe = Recipe::new("test.l2", the_store::producer!("test/l2", 1));

  let result = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let after_first = |_| cancel.cancel();
    let job = the_adapter::Job::new(&cancel, &after_first);

    match write_l2(&source, dir, &job) {
      Ok(written) => Ok(written.entries),
      Err(IngestError::Cancelled) => Err(Box::new(StoreError::Cancelled)),
      Err(error) => Err(Box::new(error)),
    }
  });

  assert!(matches!(result, Err(StoreError::Cancelled)));
  assert!(!store.contains(&recipe.key()));
  assert_eq!(fs::read_dir(work.path().join("store/tmp")).unwrap().count(), 0);
}

#[test]
fn a_cancelled_build_publishes_no_index_and_a_rerun_does_only_the_unfinished_units() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = the_ingest::build(&store, &ZUCO1, work.path(), &Options::new(cancel).with_jobs(Some(1)));
  assert!(matches!(stopped, Err(IngestError::Cancelled)));
  assert!(pinned_source(&store, DATASET).unwrap().is_none());

  // One file finished before an interruption (built alone): the rerun parses and lowers only the other.
  let aside = work.path().join("aside.mat");
  fs::rename(work.path().join("resultsZAB_SR.mat"), &aside).unwrap();
  build(&store, work.path());
  fs::rename(&aside, work.path().join("resultsZAB_SR.mat")).unwrap();

  let resumed = build(&store, work.path());
  assert_eq!((resumed.parsed(), resumed.lowered()), (1, 1));
  assert_eq!(resumed.units.len(), 2);
  assert_eq!(fs::read_dir(work.path().join("store/tmp")).unwrap().count(), 0);
}

#[test]
fn a_pinned_index_that_fails_verification_is_lost_not_absent_and_a_parse_heals_it() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = build(&store, work.path());
  let artifact = store.get(&parsed.source_key).unwrap().unwrap();
  let path = artifact.path("source.json").unwrap();
  let mut permissions = fs::metadata(&path).unwrap().permissions();

  #[expect(
    clippy::permissions_set_readonly_false,
    reason = "the test corrupts a store file on purpose"
  )]
  permissions.set_readonly(false);

  fs::set_permissions(&path, permissions).unwrap();

  let mut text = fs::read(&path).unwrap();
  let last = text.len() - 2;
  text[last] ^= 1;
  fs::write(&path, text).unwrap();

  assert!(matches!(
    store.verify(&parsed.source_key, true),
    Err(StoreError::Corrupt { .. })
  ));

  assert!(matches!(pinned_source(&store, DATASET), Err(IngestError::LostIndex(key)) if key == parsed.source_key));

  let healed = build(&store, work.path());
  assert_eq!(healed.source_key, parsed.source_key);
  assert_eq!(pinned_source(&store, DATASET).unwrap().unwrap().0, parsed.source_key);
}
