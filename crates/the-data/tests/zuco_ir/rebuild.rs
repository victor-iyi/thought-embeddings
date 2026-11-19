//! A second build is all hits, and an unknown dataset is a typed error.

use the_ingest::IngestError;
use the_store::{Outcome, Store};

use crate::corpus::{build, corpus};

#[test]
fn a_second_build_is_all_hits_with_the_same_key() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();

  let first = build(&store, work.path());
  let second = build(&store, work.path());

  assert_eq!(first.lowered(), 2);
  assert_eq!(first.outcome, Outcome::Created);
  assert!(!first.nothing_done());
  assert!(second.nothing_done(), "{second:?}");

  assert!(
    second
      .units
      .iter()
      .all(|u| u.lowered == Outcome::Hit && u.native == Some(Outcome::Hit))
  );

  assert_eq!(second.key, first.key);
}

#[test]
fn an_unknown_dataset_is_a_typed_error_naming_the_implemented_ones() {
  let Err(error) = the_data::adapter("zuco9") else {
    panic!("zuco9 has no adapter");
  };

  assert!(matches!(&error, IngestError::UnknownDataset { dataset, .. } if dataset == "zuco9"));
  assert!(error.to_string().contains("zuco1"), "{error}");
}
