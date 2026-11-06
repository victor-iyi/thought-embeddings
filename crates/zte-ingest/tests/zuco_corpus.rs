//! The L2 writer and digest on a real ZuCo file. Ignored by default; run with the corpus at hand:
//!
//! `ZTE_CORPUS=<dir> ZTE_PARITY=<tools/parity output dir> cargo test --release -p zte-ingest --test zuco_corpus -- --ignored`

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod rebuild;

use std::path::PathBuf;

use zte_ingest::mat::MatFile;
use zte_ingest::pipeline::write_l2;
use zte_ingest::zuco::{Digest, L2File, compare, digest};
use zte_store::Cancel;

fn corpus_file(name: &str) -> Option<PathBuf> {
  let root = PathBuf::from(std::env::var_os("ZTE_CORPUS")?);
  [root.join("Matlab files").join(name), root.join(name)]
    .into_iter()
    .find(|p| p.is_file())
}

#[test]
#[ignore = "needs the ZuCo corpus and its reference digests: set ZTE_CORPUS and ZTE_PARITY"]
fn zjs_nr_keeps_its_shifted_block_and_digests_like_scipy() {
  let source = corpus_file("resultsZJS_NR.mat").expect("ZTE_CORPUS holds resultsZJS_NR.mat");
  let work = tempfile::tempdir().unwrap();
  let (_, report, _) = write_l2(&source, work.path(), &Cancel::new(), &mut |_| {}).unwrap();

  assert_eq!(report.sentences, 300);
  // A block of sentences whose word segments are slices of sentence i + 1's rawData, not their own.
  let shifted = &report.segments.shifted_sentences["+1"];
  assert_eq!(shifted.len(), 42);
  assert_eq!(shifted.first(), Some(&250));
  assert_eq!(
    report.segments.eeg["other"], 77,
    "1 x 1 NaN placeholders are kept in cell order"
  );

  let ours = digest(&L2File::open(work.path()).unwrap(), &Cancel::new()).unwrap();
  // The scipy comparison is the point of this test: without its reference it fails rather than passing unchecked.
  let dir = std::env::var_os("ZTE_PARITY").expect("set ZTE_PARITY to tools/parity's output directory");
  let reference = std::fs::read(PathBuf::from(dir).join("resultsZJS_NR.json")).unwrap();
  let theirs: Digest = serde_json::from_slice(&reference).unwrap();
  let parity = compare(&ours, &theirs);
  assert!(parity.pass, "{} patterns differ", parity.mismatched);
}

#[test]
#[ignore = "needs the ZuCo corpus: set ZTE_CORPUS"]
fn zjs_nr_rebuilds_from_l2_exactly_as_the_reader_reads_it() {
  let source = corpus_file("resultsZJS_NR.mat").expect("ZTE_CORPUS holds resultsZJS_NR.mat");
  let work = tempfile::tempdir().unwrap();
  write_l2(&source, work.path(), &Cancel::new(), &mut |_| {}).unwrap();

  let read = MatFile::open(&source)
    .unwrap()
    .find("sentenceData")
    .unwrap()
    .unwrap()
    .read()
    .unwrap();
  assert!(rebuild::rebuild(work.path()) == read, "L2 and the reader disagree");
}
