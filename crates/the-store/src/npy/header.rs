//! The NPY header text: the 4,096-byte header this crate writes, and a parser for the dictionary numpy writes.

use super::dtype::Dtype;
use super::{MAGIC, PREAMBLE_V1};
use crate::hashing::HEADER_LEN;

/// The header dictionary as numpy writes it, without padding or the final newline.
///
/// `shape` is every dimension, leading first. A one-element shape is written as Python's `(n,)`.
fn dictionary(dtype: Dtype, shape: &[u64]) -> String {
  let dims: Vec<String> = shape.iter().map(u64::to_string).collect();

  let tuple = if dims.len() == 1 {
    format!("({},)", dims[0])
  } else {
    format!("({})", dims.join(", "))
  };

  format!(
    "{{'descr': '{}', 'fortran_order': False, 'shape': {tuple}, }}",
    dtype.descr()
  )
}

/// The v1.0 preamble (magic, version, header length) followed by `text` padded with spaces to `total` bytes and a
/// newline, or `None` if the text does not fit or the length does not fit the `u16` field.
fn frame(text: &str, total: usize) -> Option<Vec<u8>> {
  if PREAMBLE_V1 + text.len() + 1 > total {
    return None;
  }

  let text_len = u16::try_from(total - PREAMBLE_V1).ok()?;

  let mut out = vec![b' '; total];
  out[..6].copy_from_slice(MAGIC);
  out[6] = 1;
  out[7] = 0;
  out[8..10].copy_from_slice(&text_len.to_le_bytes());
  out[PREAMBLE_V1..PREAMBLE_V1 + text.len()].copy_from_slice(text.as_bytes());
  out[total - 1] = b'\n';

  Some(out)
}

/// The 4,096-byte v1.0 header for an array of `dtype` and `shape`, or `None` if the text does not fit.
pub(super) fn header(dtype: Dtype, shape: &[u64]) -> Option<[u8; HEADER_LEN]> {
  frame(&dictionary(dtype, shape), HEADER_LEN)?.try_into().ok()
}

/// The v1.0 header for an array of `dtype` and `shape`, padded to the next multiple of 64 as numpy itself writes it,
/// or `None` if the text does not fit.
pub(super) fn compact_header(dtype: Dtype, shape: &[u64]) -> Option<Vec<u8>> {
  let text = dictionary(dtype, shape);

  frame(&text, (PREAMBLE_V1 + text.len() + 1).next_multiple_of(64))
}

/// A minimal reader for the Python-literal header dictionary numpy writes.
pub(super) struct HeaderParser<'a> {
  /// The header text: from just after the preamble to the start of the data.
  pub(super) text: &'a [u8],
  /// Index of the next unread byte in `text`.
  pub(super) at: usize,
}

/// One value in the header dictionary.
enum Literal {
  /// A quoted string: the `descr`.
  Text(String),
  /// `True` or `False`: `fortran_order`.
  Flag(bool),
  /// A tuple of non-negative integers: `shape`.
  Tuple(Vec<u64>),
}

impl HeaderParser<'_> {
  /// Moves past ASCII whitespace.
  fn skip_space(&mut self) {
    while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
      self.at += 1;
    }
  }

  /// Skips whitespace, then consumes `byte` (a `{`, `}`, `:`, `,`, `(` or `)`) if it is next; whether it was.
  fn eat(&mut self, byte: u8) -> bool {
    self.skip_space();

    if self.text.get(self.at) == Some(&byte) {
      self.at += 1;
      true
    } else {
      false
    }
  }

  /// A single- or double-quoted string, without escapes (numpy writes none); `None` if there is none or it is not
  /// UTF-8.
  fn string(&mut self) -> Option<String> {
    self.skip_space();

    let quote = *self.text.get(self.at).filter(|&&q| q == b'\'' || q == b'"')?;
    let start = self.at + 1;
    let length = self.text.get(start..)?.iter().position(|&b| b == quote)?;
    self.at = start + length + 1;

    String::from_utf8(self.text[start..start + length].to_vec()).ok()
  }

  /// The next value: a string, a tuple of integers or a boolean; `None` for anything else.
  fn literal(&mut self) -> Option<Literal> {
    self.skip_space();

    match self.text.get(self.at)? {
      b'\'' | b'"' => self.string().map(Literal::Text),
      b'(' => {
        self.at += 1;

        let mut dims = Vec::new();

        loop {
          if self.eat(b')') {
            return Some(Literal::Tuple(dims));
          }

          self.skip_space();

          let digits = self
            .text
            .get(self.at..)?
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();

          let number = std::str::from_utf8(&self.text[self.at..self.at + digits]).ok()?;
          dims.push(number.parse().ok()?);
          self.at += digits;

          if !self.eat(b',') {
            return self.eat(b')').then_some(Literal::Tuple(dims));
          }
        }
      }
      _ if self.text[self.at..].starts_with(b"True") => {
        self.at += 4;
        Some(Literal::Flag(true))
      }
      _ if self.text[self.at..].starts_with(b"False") => {
        self.at += 5;
        Some(Literal::Flag(false))
      }
      _ => None,
    }
  }

  /// `(descr, fortran_order, shape)`, or `None` for anything but a dictionary with exactly those keys.
  ///
  /// A repeated key keeps its last value, as Python's own parser would.
  pub(super) fn dictionary(mut self) -> Option<(String, bool, Vec<u64>)> {
    let (mut descr, mut fortran, mut shape) = (None, None, None);

    if !self.eat(b'{') {
      return None;
    }

    while !self.eat(b'}') {
      let key = self.string()?;

      if !self.eat(b':') {
        return None;
      }

      match (key.as_str(), self.literal()?) {
        ("descr", Literal::Text(text)) => descr = Some(text),
        ("fortran_order", Literal::Flag(flag)) => fortran = Some(flag),
        ("shape", Literal::Tuple(dims)) => shape = Some(dims),
        _ => return None,
      }

      self.eat(b',');
    }

    Some((descr?, fortran?, shape?))
  }
}
