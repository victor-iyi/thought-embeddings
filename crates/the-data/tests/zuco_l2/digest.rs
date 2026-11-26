//! The L2 digest against its specification: equal to the oracle's on a whole corpus and on empty values of every shape,
//! and stopped by a cancel.

use the_adapter::mat::{Struct, Value};
use the_data::zuco::{L2File, digest};
use the_ingest::probe_with;
use the_store::Cancel;

use crate::oracle::Oracle;
use crate::rebuild::rebuild;
use crate::synthetic::{corpus_value, double, structure, write_corpus_file};
use crate::{parse_to, read_back};

#[test]
fn the_l2_digest_equals_the_specification_applied_to_the_values() {
  let work = tempfile::tempdir().unwrap();
  let value = corpus_value();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let ours = digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap();

  assert_eq!(ours, Oracle::digest(&value));
  assert!(ours.contains_key("sentenceData.word.rawEEG{}"));
  assert_eq!(ours["sentenceData.word.rawEEG{}"].count, 7);
}

#[test]
fn empty_values_of_every_shape_and_class_digest_with_their_own_dims() {
  use the_adapter::mat::{Cell, Char, DataType};

  // Every empty but the zero-byte `[]` keeps its own dims in the digest; `1 x 0` alone would hide a wrong rule.
  let empties = vec![
    double([0, 3], vec![]),
    double([0, 0], vec![]),
    double([3, 0], vec![]),
    Value::Char(Char {
      dims: [0, 0].into(),
      storage: DataType::Utf8,
      units: vec![],
    }),
    Value::Cell(Cell {
      dims: [0, 2].into(),
      items: vec![],
    }),
    Value::Struct(Struct {
      dims: [0, 1].into(),
      fields: vec!["inner".to_owned()],
      values: vec![],
    }),
    Value::Empty,
  ];

  let names: Vec<String> = (0..empties.len()).map(|i| format!("e{i}")).collect();
  let names: Vec<&str> = names.iter().map(String::as_str).collect();
  let value = structure(&names, vec![empties]);
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let ours = digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap();

  assert_eq!(ours, Oracle::digest(&value));

  // The spec bytes, written out once more for the 0 x 3 double: tag "empty", length-prefixed, then dims [0, 3].
  let mut spec = blake3::Hasher::new();
  spec.update(&5_u64.to_le_bytes());
  spec.update(b"empty");

  for word in [2_u64, 0, 3] {
    spec.update(&word.to_le_bytes());
  }

  assert_eq!(ours["sentenceData.e0"].blake3, the_store::Key::from(spec.finalize()));

  assert_ne!(
    ours["sentenceData.e0"], ours["sentenceData.e1"],
    "a 0 x 3 and a 0 x 0 double differ"
  );

  assert_eq!(rebuild(&out), read_back(&source));
}

#[test]
fn digest_and_probe_stop_when_cancelled() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let cancel = Cancel::new();
  cancel.cancel();

  assert!(
    digest(&L2File::open(&out).unwrap(), &cancel)
      .unwrap_err()
      .is_cancelled()
  );

  assert!(probe_with(&source, &cancel).unwrap_err().is_cancelled());
}
