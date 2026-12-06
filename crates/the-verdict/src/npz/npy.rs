//! `.npy` arrays from bytes: the header dictionary and C-order data of the dtypes numpy writes for metadata.

use serde::{Deserialize, Serialize};

use crate::NpzError;

/// The magic string every `.npy` opens with.
const MAGIC: &[u8] = b"\x93NUMPY";

/// The values of an array, by dtype.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum NpyData {
  /// `<f4`.
  F32(Vec<f32>),
  /// `<f8`.
  F64(Vec<f64>),
  /// `|i1`, `<i2`, `<i4` or `<i8`, widened.
  Int(Vec<i64>),
  /// `|u1`, `<u2`, `<u4` or `<u8`, widened.
  Uint(Vec<u64>),
  /// `|b1`.
  Bool(Vec<bool>),
  /// `<U{n}`: fixed-width UTF-32 strings, trailing NULs removed.
  Str(Vec<String>),
}

/// An array read from an `.npy` member.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpyArray {
  /// Its shape; empty for a scalar.
  pub shape: Vec<usize>,
  /// Its values in C order.
  pub data: NpyData,
}

impl NpyArray {
  /// The number of values.
  #[must_use]
  pub fn len(&self) -> usize {
    self.shape.iter().product()
  }

  /// Whether it holds no values.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Its values as f64, for a numeric or boolean array; f64 data is moved, not copied.
  #[must_use]
  pub fn into_f64(self) -> Option<Vec<f64>> {
    match self.data {
      NpyData::F64(values) => Some(values),
      data => Self {
        shape: self.shape,
        data,
      }
      .to_f64(),
    }
  }

  /// Its values as f64, for a numeric or boolean array.
  #[must_use]
  pub fn to_f64(&self) -> Option<Vec<f64>> {
    #[expect(clippy::cast_precision_loss, reason = "numpy's own widening of integers to float64")]
    let values = match &self.data {
      NpyData::F32(values) => values.iter().copied().map(f64::from).collect(),
      NpyData::F64(values) => values.clone(),
      NpyData::Int(values) => values.iter().map(|&value| value as f64).collect(),
      NpyData::Uint(values) => values.iter().map(|&value| value as f64).collect(),
      NpyData::Bool(values) => values.iter().map(|&value| f64::from(u8::from(value))).collect(),
      NpyData::Str(_) => return None,
    };

    Some(values)
  }

  /// Its values as i64, for an integer or boolean array (unsigned values above `i64::MAX` refuse).
  #[must_use]
  pub fn to_i64(&self) -> Option<Vec<i64>> {
    match &self.data {
      NpyData::Int(values) => Some(values.clone()),
      NpyData::Uint(values) => values.iter().map(|&value| i64::try_from(value).ok()).collect(),
      NpyData::Bool(values) => Some(values.iter().map(|&value| i64::from(value)).collect()),
      NpyData::F32(_) | NpyData::F64(_) | NpyData::Str(_) => None,
    }
  }

  /// Its strings, for a unicode array; integers and booleans are written out in decimal.
  #[must_use]
  pub fn to_strings(&self) -> Option<Vec<String>> {
    match &self.data {
      NpyData::Str(values) => Some(values.clone()),
      _ => Some(self.to_i64()?.iter().map(i64::to_string).collect()),
    }
  }
}

/// The text after `key` and its colon in the header dictionary.
fn value_after<'h>(header: &'h str, key: &str) -> Option<&'h str> {
  let at = header.find(&format!("'{key}'"))? + key.len() + 2;
  let rest = header[at..].trim_start().strip_prefix(':')?;

  Some(rest.trim_start())
}

/// Parses the header dictionary: the dtype descriptor, the order and the shape.
fn parse_header(header: &str) -> Option<(String, bool, Vec<usize>)> {
  let descr = value_after(header, "descr")?;
  let quote = descr.chars().next().filter(|c| *c == '\'' || *c == '"')?;
  let descr = descr[1..].split(quote).next()?.to_owned();

  let fortran = value_after(header, "fortran_order")?.starts_with("True");

  let shape = value_after(header, "shape")?.strip_prefix('(')?;
  let shape = shape.split(')').next()?;
  let dims = shape
    .split(',')
    .map(str::trim)
    .filter(|dim| !dim.is_empty())
    .map(|dim| dim.trim_end_matches('L').parse().ok())
    .collect::<Option<Vec<usize>>>()?;

  Some((descr, fortran, dims))
}

/// Decodes little-endian values of `N` bytes each.
fn decode<const N: usize, T>(data: &[u8], from: impl Fn([u8; N]) -> T) -> Vec<T> {
  let (chunks, _) = data.as_chunks::<N>();

  chunks.iter().map(|chunk| from(*chunk)).collect()
}

/// Appends little-endian values of `N` bytes each to `out`, widened by `from`.
fn widen_into<const N: usize>(data: &[u8], out: &mut Vec<f64>, from: impl Fn([u8; N]) -> f64) {
  let (chunks, _) = data.as_chunks::<N>();

  out.extend(chunks.iter().map(|chunk| from(*chunk)));
}

/// Appends whole values of one dtype, as f64, to a values array.
pub(super) type Widen = fn(&[u8], &mut Vec<f64>);

/// How values of dtype `descr` widen to f64, numpy's own widening; `None` for a dtype that is not numeric.
#[expect(clippy::cast_precision_loss, reason = "numpy's own widening of integers to float64")]
pub(super) fn widen(descr: &str) -> Option<Widen> {
  let widen: Widen = match descr {
    "|b1" => |data, out| out.extend(data.iter().map(|&byte| f64::from(u8::from(byte != 0)))),
    "|i1" => |data, out| out.extend(data.iter().map(|&byte| f64::from(i8::from_le_bytes([byte])))),
    "|u1" => |data, out| out.extend(data.iter().map(|&byte| f64::from(byte))),
    "<i2" => |data, out| widen_into(data, out, |b| f64::from(i16::from_le_bytes(b))),
    "<u2" => |data, out| widen_into(data, out, |b| f64::from(u16::from_le_bytes(b))),
    "<i4" => |data, out| widen_into(data, out, |b| f64::from(i32::from_le_bytes(b))),
    "<u4" => |data, out| widen_into(data, out, |b| f64::from(u32::from_le_bytes(b))),
    "<i8" => |data, out| widen_into(data, out, |b| i64::from_le_bytes(b) as f64),
    "<u8" => |data, out| widen_into(data, out, |b| u64::from_le_bytes(b) as f64),
    "<f4" => |data, out| widen_into(data, out, |b| f64::from(f32::from_le_bytes(b))),
    "<f8" => |data, out| widen_into(data, out, f64::from_le_bytes),
    _ => return None,
  };

  Some(widen)
}

/// What an `.npy` header says of its values.
pub(super) struct Header {
  /// The dtype descriptor.
  pub(super) descr: String,
  /// The shape.
  pub(super) shape: Vec<usize>,
  /// The number of values: the shape's product, checked not to overflow.
  pub(super) count: usize,
  /// Bytes per value (per string for `<U`).
  pub(super) width: usize,
  /// The value bytes, `count * width`, checked not to overflow.
  pub(super) length: usize,
}

/// Where an `.npy`'s values are and what they are.
struct Layout<'a> {
  /// The header.
  header: Header,
  /// The value bytes, exactly `header.length` of them.
  data: &'a [u8],
}

/// The bytes before the header dictionary of a version 1 `.npy`: the magic, the version and a 2-byte length.
pub(super) const PREFIX: usize = 10;

/// The same for versions 2 and 3, whose length takes 4 bytes.
pub(super) const WIDE_PREFIX: usize = 12;

/// From the first bytes of an `.npy` member named `member` (at least [`PREFIX`], [`WIDE_PREFIX`] for versions 2 and
/// 3), the header dictionary's length and where it starts.
pub(super) fn header_span(member: &str, bytes: &[u8]) -> Result<(usize, usize), NpzError> {
  let fail = |reason: &str| NpzError::Npy {
    member: member.to_owned(),
    reason: reason.to_owned(),
  };

  if !bytes.starts_with(MAGIC) || bytes.len() < PREFIX {
    return Err(fail("no .npy magic"));
  }

  match bytes[6] {
    1 => Ok((usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), PREFIX)),
    2 | 3 if bytes.len() >= WIDE_PREFIX => Ok((
      u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
      WIDE_PREFIX,
    )),
    _ => Err(fail("unknown .npy version")),
  }
}

/// Parses the header dictionary `header` of an `.npy` member named `member`: what its values are, without them.
pub(super) fn header(member: &str, header: &[u8]) -> Result<Header, NpzError> {
  let fail = |reason: &str| NpzError::Npy {
    member: member.to_owned(),
    reason: reason.to_owned(),
  };

  let header = std::str::from_utf8(header).map_err(|_| fail("header is not text"))?;
  let (descr, fortran, shape) = parse_header(header).ok_or_else(|| fail("unreadable header dictionary"))?;

  if fortran && shape.len() > 1 {
    return Err(fail("Fortran-order arrays are not read"));
  }

  // The header is untrusted: a product or a width that overflows is refused, never wrapped.
  let count = shape
    .iter()
    .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
    .ok_or_else(|| fail("shape overflows"))?;
  let unsupported = || NpzError::Dtype {
    member: member.to_owned(),
    descr: descr.clone(),
  };

  let width = match descr.as_str() {
    "|b1" | "|i1" | "|u1" => 1,
    "<i2" | "<u2" => 2,
    "<f4" | "<i4" | "<u4" => 4,
    "<f8" | "<i8" | "<u8" => 8,
    text if text.starts_with("<U") => text[2..]
      .parse::<usize>()
      .map_err(|_| unsupported())?
      .checked_mul(4)
      .ok_or_else(|| fail("shape overflows"))?,
    _ => return Err(unsupported()),
  };

  // Zero-width strings hold no bytes, so their count is bounded by nothing in the member: only an empty one is read.
  if width == 0 && count > 0 {
    return Err(fail("zero-width strings with a nonzero count"));
  }

  let length = count.checked_mul(width).ok_or_else(|| fail("shape overflows"))?;

  Ok(Header {
    descr,
    shape,
    count,
    width,
    length,
  })
}

/// Reads the header of an `.npy` member named `member` and locates its values.
fn layout<'a>(member: &str, bytes: &'a [u8]) -> Result<Layout<'a>, NpzError> {
  let fail = |reason: &str| NpzError::Npy {
    member: member.to_owned(),
    reason: reason.to_owned(),
  };

  let (header_len, header_start) = header_span(member, bytes)?;
  let text = bytes
    .get(header_start..header_start + header_len)
    .ok_or_else(|| fail("header cut short"))?;
  let header = header(member, text)?;
  let data = bytes[header_start + header_len..]
    .get(..header.length)
    .ok_or_else(|| fail("data cut short"))?;

  Ok(Layout { header, data })
}

/// Reads a numeric or boolean `.npy` member named `member` straight into f64, without an intermediate typed copy.
#[cfg(test)]
pub(super) fn parse_f64(member: &str, bytes: &[u8]) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
  let Layout { header, data } = layout(member, bytes)?;
  let widen = widen(&header.descr).ok_or_else(|| NpzError::Npy {
    member: member.to_owned(),
    reason: "is not numeric".to_owned(),
  })?;
  let mut values = Vec::with_capacity(header.count);

  widen(data, &mut values);

  Ok((header.shape, values))
}

/// A one-dimensional `.npy` of fixed-width UTF-32 strings (`<U{n}`, `n` the longest string's characters, at least
/// 1), version 1.0, its header padded to a multiple of 64 bytes as numpy writes it.
pub(super) fn unicode(member: &str, values: &[String]) -> Result<Vec<u8>, NpzError> {
  let width = values
    .iter()
    .map(|value| value.chars().count())
    .max()
    .unwrap_or(1)
    .max(1);
  let dictionary = format!(
    "{{'descr': '<U{width}', 'fortran_order': False, 'shape': ({},), }}",
    values.len()
  );

  // The magic, version, length field, dictionary and closing newline fill a multiple of 64 bytes.
  let total = (MAGIC.len() + 4 + dictionary.len() + 1).next_multiple_of(64);
  let header_len = u16::try_from(total - MAGIC.len() - 4).map_err(|_| NpzError::Npy {
    member: member.to_owned(),
    reason: "header too long".to_owned(),
  })?;

  let mut bytes = Vec::with_capacity(total + 4 * width * values.len());
  bytes.extend_from_slice(MAGIC);
  bytes.extend_from_slice(&[1, 0]);
  bytes.extend_from_slice(&header_len.to_le_bytes());
  bytes.extend_from_slice(dictionary.as_bytes());
  bytes.resize(total - 1, b' ');
  bytes.push(b'\n');

  for value in values {
    let start = bytes.len();

    for character in value.chars() {
      bytes.extend_from_slice(&u32::from(character).to_le_bytes());
    }

    bytes.resize(start + 4 * width, 0);
  }

  Ok(bytes)
}

/// Reads an `.npy` member named `member` from its bytes.
pub(super) fn parse(member: &str, bytes: &[u8]) -> Result<NpyArray, NpzError> {
  let fail = |reason: &str| NpzError::Npy {
    member: member.to_owned(),
    reason: reason.to_owned(),
  };
  let Layout {
    header: Header {
      descr,
      shape,
      count,
      width,
      ..
    },
    data,
  } = layout(member, bytes)?;

  let values = match descr.as_str() {
    "|b1" => NpyData::Bool(data.iter().map(|&byte| byte != 0).collect()),
    "|i1" => NpyData::Int(data.iter().map(|&byte| i64::from(i8::from_le_bytes([byte]))).collect()),
    "|u1" => NpyData::Uint(data.iter().map(|&byte| u64::from(byte)).collect()),
    "<i2" => NpyData::Int(decode(data, |b| i64::from(i16::from_le_bytes(b)))),
    "<u2" => NpyData::Uint(decode(data, |b| u64::from(u16::from_le_bytes(b)))),
    "<i4" => NpyData::Int(decode(data, |b| i64::from(i32::from_le_bytes(b)))),
    "<u4" => NpyData::Uint(decode(data, |b| u64::from(u32::from_le_bytes(b)))),
    "<i8" => NpyData::Int(decode(data, i64::from_le_bytes)),
    "<u8" => NpyData::Uint(decode(data, u64::from_le_bytes)),
    "<f4" => NpyData::F32(decode(data, f32::from_le_bytes)),
    "<f8" => NpyData::F64(decode(data, f64::from_le_bytes)),
    _ if width == 0 => NpyData::Str(vec![String::new(); count]),
    _ => NpyData::Str(
      data
        .chunks_exact(width)
        .map(|chars| {
          decode(chars, u32::from_le_bytes)
            .into_iter()
            .take_while(|&code| code != 0)
            .map(|code| char::from_u32(code).ok_or_else(|| fail("a string holds an invalid code point")))
            .collect::<Result<String, _>>()
        })
        .collect::<Result<_, _>>()?,
    ),
  };

  Ok(NpyArray { shape, data: values })
}
