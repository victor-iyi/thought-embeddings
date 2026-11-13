//! The L2 writer, its digest, and the engine running the ZuCo adapter, on synthetic ZuCo-shaped files built with the
//! MAT test writer.
//!
//! One module per subject:
//!
//! - `digest`: the digest against its specification;
//! - `segments`: fixation segments placed in sentence buffers;
//! - `parse`: what one parse records and refuses;
//! - `frames`: value blocks and their two frames;
//! - `roundtrip`: L2 rebuilt into the value it was parsed from;
//! - `engine`: build, verify, cancel and healing on a store.
//!
//! This file holds the helpers they share, and `oracle` the digest specification they check against.

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod digest;
mod engine;
mod frames;
mod oracle;
mod parse;
#[path = "../rebuild/mod.rs"]
mod rebuild;
mod roundtrip;
mod segments;
#[path = "../../../the-adapter/tests/strategies/mod.rs"]
mod strategies;
#[path = "../synthetic/mod.rs"]
mod synthetic;

use std::fs;
use std::path::Path;

use synthetic::{Noise, SENTENCE, nan, single, structure, text};
use the_adapter::Job;
use the_adapter::mat::{MatFile, Value};
use the_data::zuco::layout::EEG_CHANNELS;
use the_data::zuco::{ReadOrder, Written};
use the_data::zuco1::ZUCO1;
use the_ingest::IngestError;

/// Parses `source` into `dir` as the engine does: through the corpus's reader, with a job.
fn write_l2(source: &Path, dir: &Path, job: &Job<'_>) -> Result<Written, IngestError> {
  let mut file = fs::File::open(source).unwrap();
  (ZUCO1.read)(&mut file, ReadOrder::FileOrder, source, dir, job)
}

/// Parses the ZuCo 1.0 file `source` into an L2 artifact in `dir`, by path; returns its report.
fn parse_to(dir: &Path, source: &Path) -> the_data::zuco::FileReport {
  ZUCO1.parse_file(source, dir).unwrap()
}

/// The `sentenceData` of the MAT v5 file at `path`, as the MAT reader returns it whole.
fn read_back(path: &Path) -> Value {
  MatFile::open(path)
    .unwrap()
    .find("sentenceData")
    .unwrap()
    .unwrap()
    .read()
    .unwrap()
}

/// A `sentenceData` of one sentence: a text, a four-row EEG buffer, and NaN placeholders for the other fields.
fn single_sentence() -> Value {
  structure(
    &SENTENCE,
    vec![vec![
      text("x"),
      single(105, Noise(3).rows(4, EEG_CHANNELS)),
      nan(),
      nan(),
    ]],
  )
}
