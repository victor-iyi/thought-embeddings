//! The reader streams the real ZuCo files: the workspace's `res/data/zuco1`, or the folder `THE_DATA/zuco1` names.
//!
//! `cargo test --release -p the-data --test mat_corpus -- --ignored`

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::path::PathBuf;

use the_adapter::mat::{MatFile, Value};

/// Where the results file `name` lies in the ZuCo 1.0 source folder's `Matlab files`.
fn corpus_file(name: &str) -> Option<PathBuf> {
  let root = the_ingest::default_source("zuco1").ok()?;

  Some(root.join("Matlab files").join(name))
}

#[test]
#[ignore = "reads the real corpus: res/data/zuco1 or THE_DATA/zuco1"]
fn zab_tsr_holds_407_sentences_that_all_parse() {
  let path = corpus_file("resultsZAB_TSR.mat").expect("the corpus is at res/data/zuco1 or THE_DATA/zuco1");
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
