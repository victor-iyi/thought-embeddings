//! Unit tests of `Corpus`: which remote files each corpus lists and where it places them, and the producer names,
//! versions and params its artifacts are keyed by.

use super::*;
use crate::{zuco1::ZUCO1, zuco2::ZUCO2};

#[test]
fn only_the_results_files_of_the_osf_project_are_listed_and_placed() {
  let adapter = ZUCO1;
  assert!(adapter.descend("/task1- SR/"));
  assert!(adapter.descend("/task2 - NR/Matlab files/"));
  assert!(!adapter.descend("/task1- SR/Raw data/"));
  assert!(!adapter.descend("/task_materials/"));
  assert!(!adapter.descend("/scripts/"));

  assert_eq!(
    adapter.place("/task1- SR/Matlab files/resultsZDN_SR.mat").as_deref(),
    Some("Matlab files/resultsZDN_SR.mat")
  );

  assert_eq!(adapter.place("/task1- SR/Matlab files/notes.txt"), None);
  assert_eq!(adapter.place("/task1- SR/Preprocessed/resultsZDN_SR.mat"), None);
  assert_eq!(adapter.place("resultsZDN_SR.mat"), None, "a file outside any folder");
  assert_eq!(adapter.remote(), Some(Remote::Osf { project: "q3zws" }));
  assert!(adapter.expected().contains("Matlab files"));
}

#[test]
fn only_nr_and_tsr_results_files_of_the_zuco2_project_are_listed_and_placed() {
  let adapter = ZUCO2;
  assert!(adapter.descend("/task1 - NR/"));
  assert!(adapter.descend("/task2 - TSR/Matlab files/"));
  assert!(!adapter.descend("/task1 - NR/Preprocessed/"));
  assert!(!adapter.descend("/task_materials/"));
  assert!(!adapter.descend("/answers/"));

  assert_eq!(
    adapter.place("/task1 - NR/Matlab files/resultsYHS_NR.mat").as_deref(),
    Some("Matlab files/resultsYHS_NR.mat")
  );

  assert_eq!(adapter.place("/task1 - NR/Matlab files/resultsYHS_SR.mat"), None);
  assert_eq!(adapter.place("/task1 - NR/Preprocessed/wordbounds_NR1.mat"), None);
  assert_eq!(adapter.remote(), Some(Remote::Osf { project: "2urht" }));
}

// Every string below is part of a store key or written into a recording: changing one re-keys or re-lowers every
// artifact of that corpus, so it must be a deliberate edit of this test, never a side effect of a refactor.
#[test]
fn the_producer_names_versions_and_params_of_both_corpora_are_the_ones_their_artifacts_are_keyed_by() {
  let keyed = |corpus: &Corpus| {
    let native = corpus
      .native()
      .map(|native| (native.kind(), native.producer(), native.params().to_string()));

    let digest = corpus.native().and_then(Native::parity).map(Parity::producer);

    (corpus.lowering(), native, digest, corpus.lowering_params().to_string())
  };

  let name_version = |producer: &Producer| (producer.name.clone(), producer.version.clone());
  let montage = r#"{"montage":"997096790fb67bae1a37f8f65e6d8100513b45cb072e007d83e2da787c740850"}"#;

  for (corpus, id, adapter, version, params) in [
    (&ZUCO1, "zuco1", "the_data::zuco1", "5", r#"{"layout":2}"#),
    (
      &ZUCO2,
      "zuco2",
      "the_data::zuco2",
      "5",
      r#"{"layout":2,"precision":"double"}"#,
    ),
  ] {
    let (lowering, native, digest, lowering_params) = keyed(corpus);
    let (kind, l2, native_params) = native.unwrap_or_else(|| panic!("{id} has a native parse"));
    let digest = digest.unwrap_or_else(|| panic!("{id} has a parity check"));

    assert_eq!(
      name_version(&lowering),
      (format!("the-data/{id}-lower"), version.to_owned())
    );

    assert_eq!(name_version(&l2), (format!("the-data/{id}-l2"), "2".to_owned()));
    assert_eq!(name_version(&digest), (format!("the-data/{id}-digest"), "2".to_owned()));
    assert_eq!((kind, native_params.as_str()), (format!("{id}.l2").as_str(), params));
    assert_eq!(lowering_params, montage, "the vendored table's hash");
    assert_eq!((corpus.adapter, corpus.card().adapter.as_str()), (adapter, adapter));
    assert_eq!(corpus.card().adapter_version.to_string(), version);
  }
}
