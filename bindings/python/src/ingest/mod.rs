//! `thought_embeddings.ingest`: the engine for any implemented dataset (fetch, build once, verify, source index).
//!
//! Nothing here names a dataset: each call looks the id up with [`the::data::adapter`] and hands the
//! adapter to the engine. The long calls ([`build`], [`fetch`], [`verify`]) and the index lookup ([`source_index`])
//! run on a worker thread through [`crate::cancel::run_cancellable`], so Ctrl-C reaches Python within
//! [`crate::cancel::POLL`] and cancels the job cleanly. Each has a `start_` form that runs the same body as a
//! [`crate::task::PyTask`] and returns at once.

mod engine;
mod error;
mod index;
mod start;

use pyo3::prelude::*;
use the::ingest::Adapter;

// The two record builders are for every caller that hands back an engine record, so each is built in one place.
pub(crate) use engine::{build, fetch, probe, verify};
pub(crate) use engine::{build_record, fetch_record};
pub(crate) use error::{IngestError, to_py_ingest};
pub(crate) use index::{require_verified, source_index, start_source_index};
pub(crate) use start::{start_build, start_fetch, start_verify};

// PyO3 records a signature default for the stubs only when it is a literal (a path renders as `...`), so the four
// `dataset = "zuco1"` defaults in `engine` and `index` spell the id out; this fails the build if `the_data::DEFAULT`
// moves without them.
const _: () = assert!(
  same_text(the::data::DEFAULT, "zuco1"),
  "the `dataset` defaults of build, fetch, verify and source_index must be the_data::DEFAULT"
);

/// Whether `a` and `b` are the same text, in a constant context.
const fn same_text(a: &str, b: &str) -> bool {
  let (a, b) = (a.as_bytes(), b.as_bytes());

  if a.len() != b.len() {
    return false;
  }

  let mut at = 0;

  while at < a.len() {
    if a[at] != b[at] {
      return false;
    }

    at += 1;
  }

  true
}

/// The adapter of the dataset id `dataset`, such as `zuco1`.
///
/// # Errors
///
/// An `IngestError` naming the implemented datasets if `dataset` has no adapter.
fn adapter(dataset: &str) -> PyResult<&'static dyn Adapter> {
  the::data::adapter(dataset).map_err(to_py_ingest)
}
