//! Edge cases of the ZuCo adapter that a well-formed corpus never reaches. One module per group:
//!
//! - `lowering`: files the lowering must cope with or refuse (no EEG, too little eye tracking to measure, fields it
//!   leaves out);
//! - `tables`: L2 tables that no longer hold together;
//! - `guards`: the adapter's own guards (discovery, unit shape, parity input).
//!
//! This file holds the helpers they share.
//!
//! Inconsistent L2 artifacts are made by parsing a synthetic file and then rewriting one table. So every refusal is
//! checked against the reader's real failure mode, not against a hand-built artifact.

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod guards;
mod lowering;
#[path = "../synthetic/mod.rs"]
mod synthetic;
mod tables;

use std::fs;
use std::path::{Path, PathBuf};

use synthetic::{double, structure, text, write_file_of};
use the_adapter::mat::Value;
use the_adapter::{IngestError, Unit};
use the_data::zuco::Corpus;
use the_data::zuco1::ZUCO1;
use the_data::zuco2::ZUCO2;
use the_store::{Npy, NpyDtype, NpyWriter};

/// Both corpora: an edge of the lowering is checked on single samples, which it adopts, and on double ones, which it
/// rounds and writes.
const CORPORA: [&Corpus; 2] = [&ZUCO1, &ZUCO2];

/// The unit every lowering here stands for.
fn unit() -> Unit {
  synthetic::unit("resultsZAA_NR.mat")
}

/// Writes `value` as a ZuCo 1.0 results file in `work` and parses it into L2 at `work/l2`; returns the artifact
/// directory.
fn parsed(work: &Path, value: &Value) -> PathBuf {
  parsed_as(&ZUCO1, work, value)
}

/// Writes `value` as a results file of `corpus` in `work`, as the corpus stores it, and parses it into L2 at
/// `work/l2`; returns the artifact directory.
fn parsed_as(corpus: &Corpus, work: &Path, value: &Value) -> PathBuf {
  let source = write_file_of(corpus, work, "resultsZAA_NR.mat", value);
  let dir = work.join("l2");
  corpus.parse_file(&source, &dir).unwrap();

  dir
}

/// Rewrites the `(n, W)` table `relative` of the artifact in `dir` through `edit`.
fn rewrite<T: NpyDtype, const W: usize>(dir: &Path, relative: &str, edit: impl FnOnce(&mut Vec<[T; W]>))
where
  [T; W]: bytemuck::Pod,
{
  let mut rows: Vec<[T; W]> = {
    let npy = Npy::open(dir.join(relative)).unwrap();
    bytemuck::cast_slice(npy.as_slice::<T>().unwrap()).to_vec()
  };

  edit(&mut rows);
  fs::remove_file(dir.join(relative)).unwrap();

  NpyWriter::<T>::write_array(
    dir,
    relative,
    &[rows.len() as u64, W as u64],
    bytemuck::cast_slice(&rows),
  )
  .unwrap();
}

/// The `Layout` error's reason, failing the test for any other outcome.
fn layout_reason<T: std::fmt::Debug>(result: Result<T, IngestError>) -> String {
  match result {
    Err(IngestError::Layout { reason, .. }) => reason,
    other => panic!("expected a layout error, got {other:?}"),
  }
}

/// One element of `sentenceData` (in [`synthetic::SENTENCE`]'s field order): the text `content`, the `rawData` value
/// `raw`, a `word` struct of one word, whose fields `word_fields` hold the values `word`, and an omission rate of 0.
fn word_sentence(content: &str, raw: Value, word_fields: &[&str], word: Vec<Value>) -> Vec<Value> {
  vec![
    text(content),
    raw,
    structure(word_fields, vec![word]),
    double([1, 1], vec![0.0]),
  ]
}
