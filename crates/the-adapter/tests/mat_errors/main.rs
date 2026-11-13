//! The MAT reader turns every malformed or unsupported input into a typed error with its offset and path.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

#[path = "../common/mod.rs"]
mod common;

mod file;
mod limits;
mod values;

use common::double;
use the_adapter::mat::ByteOrder;
use the_adapter::mat::testing::{WriteOptions, header};

/// A little-endian, uncompressed layout: the bytes a test cuts or patches are the bytes the reader parses.
const PLAIN: WriteOptions = WriteOptions {
  order: ByteOrder::Little,
  compress: false,
  small_elements: true,
};

/// A file in byte order `order` holding the one top-level element `element`.
fn file_with(element: &[u8], order: ByteOrder) -> Vec<u8> {
  let mut bytes = header(order);
  bytes.extend_from_slice(element);

  bytes
}
