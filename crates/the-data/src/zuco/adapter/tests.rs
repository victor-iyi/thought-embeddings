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

#[test]
fn a_zuco_unit_waits_for_its_results_file_only() -> Result<(), Box<dyn std::error::Error>> {
  let work = tempfile::tempdir()?;
  let folder = work.path().join(super::MATLAB_FILES);
  std::fs::create_dir_all(&folder)?;
  std::fs::write(folder.join("resultsZAB_NR.mat"), b"bytes")?;
  std::fs::write(folder.join("resultsZDN_SR.mat"), b"more bytes")?;

  for unit in ZUCO1.discover(work.path())? {
    assert_eq!(ZUCO1.unit_sources(&unit), [format!("Matlab files/{}", unit.name)]);
    assert_eq!(ZUCO1.unit_sources(&unit), unit.files);
  }

  Ok(())
}

/// A source folder under `work` named `name`, holding one results file of `corpus` (one sentence).
fn one_file(corpus: &Corpus, work: &Path, name: &str) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
  let root = work.join(name);
  std::fs::create_dir_all(&root)?;

  let sentence = crate::zuco::testing::one_sentence("Hello there", 3);
  std::fs::write(
    root.join("resultsZAB_NR.mat"),
    crate::zuco::testing::results_file(corpus, &sentence)?,
  )?;

  Ok(root)
}

/// The keys a build of `root` gave: the fingerprint of its one file, its native and recording keys, the source and
/// dataset indexes' keys.
fn keys(
  store: &the_store::Store,
  root: &Path,
  built: &the_ingest::BuildSummary,
) -> Result<impl PartialEq + std::fmt::Debug + use<>, Box<dyn std::error::Error>> {
  let unit = built.source.units.first().ok_or("one unit")?;
  let fingerprint = store.cached_fingerprint(root.join("resultsZAB_NR.mat"))?;

  Ok((
    fingerprint,
    unit.sources.clone(),
    unit.native,
    built.units[0].recording,
    built.source_key,
    built.key,
  ))
}

#[test]
fn the_fingerprint_and_every_key_are_the_same_with_the_hash_beside_or_inside() -> Result<(), Box<dyn std::error::Error>>
{
  use the_ingest::Options;

  for corpus in [&ZUCO2, &ZUCO1] {
    let work = tempfile::tempdir()?;
    let root = one_file(corpus, work.path(), "source")?;

    let inside = the_store::Store::open(work.path().join("inside"))?;
    let beside = the_store::Store::open(work.path().join("beside"))?;

    let in_pass = the_ingest::build(&inside, corpus, &root, &Options::default())?;
    let hashed_beside = the_ingest::build(&beside, corpus, &root, &Options::default().with_hash_beside_parse(true))?;

    assert_eq!((in_pass.parsed(), hashed_beside.parsed()), (1, 1), "{}", corpus.dataset);
    assert!(
      keys(&inside, &root, &in_pass)?.eq(&keys(&beside, &root, &hashed_beside)?),
      "{}",
      corpus.dataset
    );
    assert!(beside.cached_fingerprint(root.join("resultsZAB_NR.mat"))?.is_some());
  }

  Ok(())
}

#[test]
fn a_mat_v5_unit_adds_only_a_header_read_with_the_hash_beside_on() -> Result<(), Box<dyn std::error::Error>> {
  use the_ingest::Options;
  use the_store::testing::reads;

  let work = tempfile::tempdir()?;

  // The header says which parse reads by address: MAT v7.3 does, MAT v5 does not.
  for (corpus, by_address) in [(&ZUCO1, false), (&ZUCO2, true)] {
    let root = one_file(corpus, work.path(), corpus.dataset)?;
    let unit = corpus.discover(&root)?.pop().ok_or("one unit")?;

    assert_eq!(corpus.reads_by_address(&unit, &root)?, by_address, "{}", corpus.dataset);
  }

  reads::record()?;

  let off = one_file(&ZUCO1, work.path(), "off")?;
  let on = one_file(&ZUCO1, work.path(), "on")?;

  let store_off = the_store::Store::open(work.path().join("store-off"))?;
  let store_on = the_store::Store::open(work.path().join("store-on"))?;

  let built_off = the_ingest::build(&store_off, &ZUCO1, &off, &Options::default())?;
  let built_on = the_ingest::build(&store_on, &ZUCO1, &on, &Options::default().with_hash_beside_parse(true))?;

  let (read_off, read_on) = (reads::under(&off), reads::under(&on));
  let source = |root: &Path| root.join("resultsZAB_NR.mat");

  // One open per source of the unit with the option off; the same opens and one header read with it on.
  assert_eq!(read_off, [source(&off)], "N = 1: the unit's one source, opened once");
  assert_eq!(read_on.len(), read_off.len() + 1, "{read_on:?}");
  assert!(read_on.iter().all(|path| *path == source(&on)), "{read_on:?}");
  assert!(keys(&store_off, &off, &built_off)?.eq(&keys(&store_on, &on, &built_on)?));

  Ok(())
}
