//! L2 rebuilt from its tables alone equals the value the MAT reader returns: for the corpus, and for any sentence
//! array.

use proptest::prelude::*;
use proptest::sample::subsequence;
use the_adapter::mat::{Dims, Struct, Value};
use the_adapter::testing::strategies;

use crate::rebuild::rebuild;
use crate::synthetic::{corpus_value, write_corpus_file};
use crate::{parse_to, read_back};

#[test]
fn the_l2_tables_rebuild_exactly_the_value_the_reader_returns() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");

  parse_to(&out, &source);

  assert_eq!(rebuild(&out), read_back(&source));
}

/// Any `sentenceData`: up to three sentences with a few of five field names, in any order, holding any values.
fn sentences() -> impl Strategy<Value = Value> {
  let names = vec!["content", "rawData", "word", "a", "bb"];

  (subsequence(names, 0..4).prop_shuffle(), 0_usize..4).prop_flat_map(|(fields, n)| {
    let fields: Vec<String> = fields.into_iter().map(String::from).collect();

    prop::collection::vec(strategies::value(), fields.len() * n).prop_map(move |values| {
      Value::Struct(Struct {
        dims: Dims::row(u32::try_from(n).unwrap()),
        fields: fields.clone(),
        values,
      })
    })
  })
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

  #[test]
  fn any_sentence_array_rebuilds_from_l2_exactly(value in sentences()) {
    let work = tempfile::tempdir().unwrap();
    let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
    let out = work.path().join("l2");

    parse_to(&out, &source);

    prop_assert_eq!(rebuild(&out), read_back(&source));
  }
}
