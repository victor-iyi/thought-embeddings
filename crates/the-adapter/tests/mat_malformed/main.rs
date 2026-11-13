//! Hand-built elements.
//!
//! Every structural rule the reader enforces is refused with its own typed error, and the bytes the format allows but
//! rarely sees (trailing bytes, huge payloads) read correctly.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

#[path = "../common/mod.rs"]
mod common;

mod children;
mod element;
mod header;
mod payload;

use common::open;
use common::raw::file;
use the_adapter::mat::Malformed;

/// The defect a file whose only variable is `variable` is refused with, wherever the reader finds it.
fn defect(variable: Vec<u8>) -> Malformed {
  let error = match open(file(&[variable])).unwrap().next_variable() {
    Ok(Some(variable)) => variable.read().unwrap_err(),
    Ok(None) => panic!("no variable"),
    Err(error) => error,
  };

  error
    .malformed()
    .cloned()
    .unwrap_or_else(|| panic!("not malformed: {error}"))
}
