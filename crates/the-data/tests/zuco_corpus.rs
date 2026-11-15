//! The L2 writer and digest on a real ZuCo file. Ignored by default; the corpus and reference digests come from the
//! workspace's `res/data/zuco1` and `res/parity/zuco1`, or `$THE_DATA/zuco1` and `$THE_PARITY/zuco1`:
//!
//! `cargo test --release -p the-data --test zuco_corpus -- --ignored`

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod rebuild;

use std::path::PathBuf;

use the_adapter::mat::MatFile;
use the_adapter::parity::{Digest, compare};
use the_data::zuco::{L2File, digest};
use the_store::Cancel;

/// The results file `name` of the ZuCo 1.0 source folder, in its `Matlab files` or beside it; `None` if absent.
fn corpus_file(name: &str) -> Option<PathBuf> {
  let root = the_ingest::default_source("zuco1").ok()?;

  [root.join("Matlab files").join(name), root.join(name)]
    .into_iter()
    .find(|p| p.is_file())
}

/// Parses the ZuCo 1.0 file `source` into an L2 artifact in `dir`; returns its report.
fn write_l2(source: &std::path::Path, dir: &std::path::Path) -> the_data::zuco::FileReport {
  the_data::zuco1::ZUCO1.parse_file(source, dir).unwrap()
}

#[test]
#[ignore = "needs the ZuCo corpus and its reference digests in res/ (or THE_DATA/zuco1 and THE_PARITY/zuco1)"]
fn zjs_nr_keeps_its_shifted_block_and_digests_like_scipy() {
  let source = corpus_file("resultsZJS_NR.mat").expect("the corpus holds resultsZJS_NR.mat");
  let work = tempfile::tempdir().unwrap();
  let report = write_l2(&source, work.path());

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
  let dir =
    the_ingest::default_parity("zuco1").expect("the reference digests are at res/parity/zuco1 or THE_PARITY/zuco1");

  let reference = std::fs::read(dir.join("resultsZJS_NR.json")).unwrap();
  let theirs: Digest = serde_json::from_slice(&reference).unwrap();
  let parity = compare(&ours, &theirs);

  assert!(parity.pass, "{} patterns differ", parity.mismatched);
}

#[test]
#[ignore = "needs the ZuCo corpus in res/data/zuco1 (or THE_DATA/zuco1)"]
fn zjs_nr_rebuilds_from_l2_exactly_as_the_reader_reads_it() {
  let source = corpus_file("resultsZJS_NR.mat").expect("the corpus holds resultsZJS_NR.mat");
  let work = tempfile::tempdir().unwrap();
  write_l2(&source, work.path());

  let read = MatFile::open(&source)
    .unwrap()
    .find("sentenceData")
    .unwrap()
    .unwrap()
    .read()
    .unwrap();

  assert!(rebuild::rebuild(work.path()) == read, "L2 and the reader disagree");
}
