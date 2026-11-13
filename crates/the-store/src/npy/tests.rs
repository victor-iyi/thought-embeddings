//! Unit tests of the NPY header: what the writer emits, and what the parser accepts and refuses.

use super::Dtype;
use super::header::{HeaderParser, header};
use crate::hashing::HEADER_LEN;

#[test]
fn the_header_is_numpy_v1_padded_to_a_page() -> Result<(), &'static str> {
  let bytes = header(Dtype::F32, &[3, 105]).ok_or("no header")?;
  assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
  assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 4086);

  let text = b"{'descr': '<f4', 'fortran_order': False, 'shape': (3, 105), }";
  assert_eq!(&bytes[10..10 + text.len()], text);
  assert!(bytes[10 + text.len()..HEADER_LEN - 1].iter().all(|&b| b == b' '));
  assert_eq!(bytes[HEADER_LEN - 1], b'\n');

  let one = header(Dtype::Bool, &[7]).ok_or("no header")?;
  assert!(one[10..].starts_with(b"{'descr': '|b1', 'fortran_order': False, 'shape': (7,), }"));

  Ok(())
}

#[test]
fn numpy_written_headers_parse() {
  let text = b"{'descr': '<i8', 'fortran_order': False, 'shape': (2, 3), }      \n";
  let parsed = HeaderParser { text, at: 0 }.dictionary();

  assert_eq!(parsed, Some(("<i8".to_owned(), false, vec![2, 3])));

  let scalar = HeaderParser {
    text: b"{'descr': '<f8', 'fortran_order': True, 'shape': (), }",
    at: 0,
  };

  assert_eq!(scalar.dictionary(), Some(("<f8".to_owned(), true, vec![])));

  let extra = HeaderParser {
    text: b"{'descr': '<f8', 'fortran_order': True, 'shape': (), 'x': 1}",
    at: 0,
  };

  assert!(extra.dictionary().is_none());
}

fn parse(text: &[u8]) -> Option<(String, bool, Vec<u64>)> {
  HeaderParser { text, at: 0 }.dictionary()
}

#[test]
fn the_parser_takes_numpy_spellings_and_refuses_anything_else() {
  assert_eq!(
    parse(b"{\"descr\":\"|u1\",\"fortran_order\":False,\"shape\":(4,)}"),
    Some(("|u1".to_owned(), false, vec![4])),
    "double quotes, no spaces, a one-tuple"
  );

  assert_eq!(
    parse(b"{'shape': (1, 2, 3), 'descr': '<u2', 'fortran_order': False}"),
    Some(("<u2".to_owned(), false, vec![1, 2, 3])),
    "any key order, no trailing comma"
  );

  assert_eq!(
    parse(b"{'descr': '<u2', 'descr': '<f4', 'fortran_order': False, 'shape': (2,)}").map(|parsed| parsed.0),
    Some("<f4".to_owned()),
    "a repeated key keeps its last value"
  );

  for bad in [
    &b""[..],
    b"[]",
    b"{'descr' '<f4', 'fortran_order': False, 'shape': (1,)}",
    b"{'descr': '<f4, 'fortran_order': False, 'shape': (1,)}",
    b"{'descr': '<f4', 'fortran_order': false, 'shape': (1,)}",
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,}",
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (-1,)}",
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999,)}",
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (1 2)}",
    b"{'descr': '<f4', 'fortran_order': False}",
    b"{'descr': 4, 'fortran_order': False, 'shape': (1,)}",
    b"{'descr': '\xff', 'fortran_order': False, 'shape': (1,)}",
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,)",
  ] {
    assert_eq!(parse(bad), None, "{}", String::from_utf8_lossy(bad));
  }
}

#[test]
fn a_header_too_long_for_one_page_is_refused() {
  assert!(header(Dtype::U8, &[u64::MAX; 100]).is_some());
  assert!(header(Dtype::U8, &[u64::MAX; 300]).is_none());
}
