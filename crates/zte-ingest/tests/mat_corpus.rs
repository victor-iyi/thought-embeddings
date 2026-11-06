//! The reader streams the real ZuCo files (run with `ZTE_CORPUS` set to the folder holding `Matlab files`).
//!
//! `ZTE_CORPUS=<absolute dir> cargo test --release -p zte-ingest --test mat_corpus -- --ignored`

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::path::PathBuf;

use zte_ingest::mat::{MatFile, Value};

fn corpus_file(name: &str) -> Option<PathBuf> {
  let root = PathBuf::from(std::env::var_os("ZTE_CORPUS")?);
  assert!(root.is_absolute(), "ZTE_CORPUS must be an absolute path");
  Some(root.join("Matlab files").join(name))
}

#[test]
#[ignore = "reads the real corpus; set ZTE_CORPUS"]
fn zab_tsr_holds_407_sentences_that_all_parse() {
  let path = corpus_file("resultsZAB_TSR.mat").expect("set ZTE_CORPUS to the folder holding `Matlab files`");
  let mut file = MatFile::open(&path).unwrap();
  let reader = file
    .find("sentenceData")
    .unwrap()
    .expect("sentenceData exists")
    .into_struct_array()
    .unwrap();
  assert_eq!(reader.header().dims.as_slice(), &[1, 407]);
  assert!(reader.fields().iter().any(|f| f == "content"));
  assert!(reader.fields().iter().any(|f| f == "rawData"));

  let mut count = 0;
  let mut empty_fields = 0;
  for element in reader {
    let element = element.unwrap();
    assert!(
      element.get("content").and_then(Value::as_char).is_some(),
      "sentence {} has text",
      element.index()
    );
    empty_fields += element.values().iter().filter(|v| matches!(v, Value::Empty)).count();
    count += 1;
  }
  assert_eq!(count, 407);
  eprintln!("{count} sentences, {empty_fields} top-level fields are zero-byte []");
}
