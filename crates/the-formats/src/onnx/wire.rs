//! The protobuf wire format: a writer of the few field kinds ONNX needs, and a reader that never panics.

use crate::FormatsError;

/// The container's name in errors.
const FORMAT: &str = "onnx";

/// Appends `value` as a base-128 varint.
pub(super) fn varint(out: &mut Vec<u8>, mut value: u64) {
  while value >= 0x80 {
    out.push(value.to_le_bytes()[0] | 0x80);
    value >>= 7;
  }

  out.push(value.to_le_bytes()[0]);
}

/// Appends the key of `field` with wire type `wire`.
fn key(out: &mut Vec<u8>, field: u32, wire: u8) {
  varint(out, (u64::from(field) << 3) | u64::from(wire));
}

/// Appends a varint field; a negative value is its two's complement, ten bytes long, as protobuf encodes `int64`.
pub(super) fn int(out: &mut Vec<u8>, field: u32, value: i64) {
  key(out, field, 0);
  varint(out, u64::from_ne_bytes(value.to_ne_bytes()));
}

/// Appends a 32-bit float field.
pub(super) fn float(out: &mut Vec<u8>, field: u32, value: f32) {
  key(out, field, 5);
  out.extend_from_slice(&value.to_le_bytes());
}

/// Appends the key and length of a length-delimited field whose `len` bytes follow.
pub(super) fn delimited(out: &mut Vec<u8>, field: u32, len: u64) {
  key(out, field, 2);
  varint(out, len);
}

/// Appends a length-delimited field holding `bytes`.
pub(super) fn bytes(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
  delimited(out, field, bytes.len() as u64);
  out.extend_from_slice(bytes);
}

/// Appends a nested message that `body` writes.
pub(super) fn message(out: &mut Vec<u8>, field: u32, body: impl FnOnce(&mut Vec<u8>)) {
  let mut inner = Vec::new();
  body(&mut inner);
  bytes(out, field, &inner);
}

/// One field read from a message.
#[derive(Clone, Copy, Debug)]
pub(super) enum Field<'a> {
  /// A varint.
  Varint(u64),
  /// A 64-bit fixed value, skipped: no field this crate reads has that type.
  Fixed64,
  /// A 32-bit fixed value.
  Fixed32(u32),
  /// A length-delimited value and where it starts in the whole input.
  Bytes(&'a [u8], usize),
}

impl<'a> Field<'a> {
  /// The varint as an `i64` (its two's complement), or an error naming `what`.
  pub(super) fn int(self, what: &str) -> Result<i64, FormatsError> {
    match self {
      Self::Varint(value) => Ok(i64::from_ne_bytes(value.to_ne_bytes())),
      _ => Err(wrong(what)),
    }
  }

  /// The length-delimited bytes, or an error naming `what`.
  pub(super) fn bytes(self, what: &str) -> Result<&'a [u8], FormatsError> {
    match self {
      Self::Bytes(bytes, _) => Ok(bytes),
      _ => Err(wrong(what)),
    }
  }

  /// The length-delimited bytes as UTF-8 text, or an error naming `what`.
  pub(super) fn text(self, what: &str) -> Result<String, FormatsError> {
    std::str::from_utf8(self.bytes(what)?)
      .map(str::to_owned)
      .map_err(|_| FormatsError::malformed(FORMAT, format!("{what} is not UTF-8")))
  }

  /// A nested message's reader, or an error naming `what`.
  pub(super) fn message(self, what: &str) -> Result<Reader<'a>, FormatsError> {
    match self {
      Self::Bytes(bytes, start) => Ok(Reader { bytes, at: 0, start }),
      _ => Err(wrong(what)),
    }
  }

  /// The integers of a repeated `int64` field: one varint, or a packed run of them.
  pub(super) fn ints(self, what: &str, into: &mut Vec<i64>) -> Result<(), FormatsError> {
    match self {
      Self::Varint(_) => into.push(self.int(what)?),
      Self::Bytes(bytes, start) => {
        let mut packed = Reader { bytes, at: 0, start };
        while !packed.done() {
          into.push(i64::from_ne_bytes(packed.varint()?.to_ne_bytes()));
        }
      }
      _ => return Err(wrong(what)),
    }

    Ok(())
  }
}

/// The error for a field of the wrong wire type.
fn wrong(what: &str) -> FormatsError {
  FormatsError::malformed(FORMAT, format!("{what} has the wrong wire type"))
}

/// A reader over one message's bytes.
pub(super) struct Reader<'a> {
  /// The message's bytes.
  bytes: &'a [u8],
  /// The next byte to read.
  at: usize,
  /// Where `bytes` starts in the whole input.
  start: usize,
}

impl<'a> Reader<'a> {
  /// A reader over a whole input.
  pub(super) const fn new(bytes: &'a [u8]) -> Self {
    Self { bytes, at: 0, start: 0 }
  }

  /// Whether every byte is read.
  const fn done(&self) -> bool {
    self.at >= self.bytes.len()
  }

  /// The next varint.
  fn varint(&mut self) -> Result<u64, FormatsError> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
      let Some(&byte) = self.bytes.get(self.at) else {
        return Err(FormatsError::malformed(
          FORMAT,
          "a varint runs past the end of its message",
        ));
      };

      self.at += 1;
      value |= u64::from(byte & 0x7f) << shift;
      if byte & 0x80 == 0 {
        return Ok(value);
      }
    }

    Err(FormatsError::malformed(FORMAT, "a varint longer than ten bytes"))
  }

  /// `len` bytes, checked against what is left.
  fn take(&mut self, len: u64) -> Result<&'a [u8], FormatsError> {
    let left = (self.bytes.len() - self.at) as u64;
    if len > left {
      return Err(FormatsError::malformed(
        FORMAT,
        format!("a field of {len} bytes where {left} are left"),
      ));
    }

    // `len` is at most what is left, so it fits a `usize`.
    let end = self.at + usize::try_from(len).unwrap_or(0);
    let taken = &self.bytes[self.at..end];
    self.at = end;

    Ok(taken)
  }

  /// The next field's number and value, or `None` at the end of the message.
  pub(super) fn next(&mut self) -> Result<Option<(u64, Field<'a>)>, FormatsError> {
    if self.done() {
      return Ok(None);
    }

    let key = self.varint()?;
    let number = key >> 3;
    if number == 0 {
      return Err(FormatsError::malformed(FORMAT, "a field numbered 0"));
    }

    let field = match key & 7 {
      0 => Field::Varint(self.varint()?),
      1 => {
        self.take(8)?;
        Field::Fixed64
      }
      2 => {
        let len = self.varint()?;
        let begin = self.start + self.at;

        Field::Bytes(self.take(len)?, begin)
      }
      5 => Field::Fixed32(self.take(4)?.try_into().map_or(0, u32::from_le_bytes)),
      wire => {
        return Err(FormatsError::malformed(
          FORMAT,
          format!("wire type {wire} (groups are not read)"),
        ));
      }
    };

    Ok(Some((number, field)))
  }
}
