//! The binary payload of a large numeric read: a `u32` little-endian length, that many bytes of JSON, zero padding to
//! four bytes, then raw little-endian columns, each padded to four bytes, so the page maps every column as a typed
//! array over the reply's own buffer, with no parse and no copy.
//!
//! ```text
//! u32 n | JSON (n bytes) {"header": ..., "columns": [{"name", "dtype", "len"}, ...]} | pad | col 0 | pad | col 1 | ...
//! ```

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use the_store::Closed;

use super::response::Response;

/// The content type of a binary payload.
///
/// # Examples
///
/// ```
/// let reply = the_dash::http::binary::response(&(), &[]);
///
/// assert_eq!(reply.header("Content-Type"), Some(the_dash::http::binary::CONTENT_TYPE));
/// ```
pub const CONTENT_TYPE: &str = "application/octet-stream";

// Four bytes is the widest element (`f32`, `u32`): a column starting on it starts on every narrower type's boundary,
// which is what a typed array over the reply's buffer requires.
/// The boundary the JSON header and every column end on, padded with zeros.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{ALIGN, Column, encode};
///
/// let one: &[u8] = &[7];
/// let bytes = encode(&(), &[("a", Column::from(one))])?;
///
/// assert_eq!(bytes.len() % ALIGN, 0);
/// # Ok::<(), the_dash::http::binary::BinaryError>(())
/// ```
pub const ALIGN: usize = 4;

/// The type of a column's elements, as the header names it.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::Dtype;
///
/// assert_eq!(Dtype::NAMES, ["f32", "i16", "u16", "u8", "u32"]);
/// assert_eq!(Dtype::I16.size(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
  /// 32-bit float.
  F32,
  /// 16-bit signed integer.
  I16,
  /// 16-bit unsigned integer.
  U16,
  /// 8-bit unsigned integer.
  U8,
  /// 32-bit unsigned integer.
  U32,
}

impl Dtype {
  /// The bytes of one element.
  ///
  /// # Examples
  ///
  /// Shown on [`Dtype`].
  #[must_use]
  pub const fn size(self) -> usize {
    match self {
      Self::F32 | Self::U32 => 4,
      Self::I16 | Self::U16 => 2,
      Self::U8 => 1,
    }
  }
}

/// One column of a payload: borrowed when written, owned when read back by [`decode`].
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{Column, Dtype};
///
/// let values: &[f32] = &[1.0, 2.5];
/// let column = Column::from(values);
///
/// assert_eq!((column.dtype(), column.len()), (Dtype::F32, 2));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum Column<'a> {
  /// `f32` values.
  F32(Cow<'a, [f32]>),
  /// `i16` values.
  I16(Cow<'a, [i16]>),
  /// `u16` values.
  U16(Cow<'a, [u16]>),
  /// `u8` values.
  U8(Cow<'a, [u8]>),
  /// `u32` values.
  U32(Cow<'a, [u32]>),
}

/// `From<&[T]>` for [`Column`], and the per-type arms of its methods, for every element type.
macro_rules! columns {
  ($($variant:ident => $element:ty,)+) => {
    $(
      impl<'a> From<&'a [$element]> for Column<'a> {
        fn from(values: &'a [$element]) -> Self {
          Self::$variant(Cow::Borrowed(values))
        }
      }
    )+

    impl Column<'_> {
      /// The type of its elements.
      ///
      /// # Examples
      ///
      /// Shown on [`Column`].
      #[must_use]
      pub const fn dtype(&self) -> Dtype {
        match self {
          $(Self::$variant(_) => Dtype::$variant,)+
        }
      }

      /// The number of its elements.
      ///
      /// # Examples
      ///
      /// Shown on [`Column`].
      #[must_use]
      pub fn len(&self) -> usize {
        match self {
          $(Self::$variant(values) => values.len(),)+
        }
      }

      /// Whether it has no element.
      ///
      /// # Examples
      ///
      /// ```
      /// use the_dash::http::binary::Column;
      ///
      /// let none: &[u16] = &[];
      ///
      /// assert!(Column::from(none).is_empty());
      /// ```
      #[must_use]
      pub fn is_empty(&self) -> bool {
        self.len() == 0
      }

      /// Appends its elements to `out`, little-endian.
      fn write_le(&self, out: &mut Vec<u8>) {
        // Sequential: one pass of `memcpy`-like stores over a bounded column is far below a pool dispatch.
        match self {
          $(Self::$variant(values) => values.iter().for_each(|value| out.extend_from_slice(&value.to_le_bytes())),)+
        }
      }

      /// The column of `dtype` read from `bytes`, little-endian, `bytes` holding whole elements.
      fn read_le(dtype: Dtype, bytes: &[u8]) -> Column<'static> {
        match dtype {
          $(Dtype::$variant => Column::$variant(Cow::Owned(
            bytes
              .chunks_exact(Dtype::$variant.size())
              .map(|chunk| {
                let mut array = [0; Dtype::$variant.size()];
                array.copy_from_slice(chunk);

                <$element>::from_le_bytes(array)
              })
              .collect(),
          )),)+
        }
      }
    }
  };
}

columns! {
  F32 => f32,
  I16 => i16,
  U16 => u16,
  U8 => u8,
  U32 => u32,
}

/// The errors of a payload written or read back.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{BinaryError, decode};
///
/// assert!(matches!(decode(&[1, 0]), Err(BinaryError::Truncated { .. })));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum BinaryError {
  /// The header did not serialise or does not read.
  #[error("the payload's header: {0}")]
  Json(#[from] serde_json::Error),
  /// The header is longer than its `u32` length can say.
  #[error("the payload's header is {0} bytes, more than a u32 length can say")]
  HeaderTooLong(usize),
  /// The bytes end before what the header promises.
  #[error("the payload ends at byte {have}, before byte {need}")]
  Truncated {
    /// The bytes it would take.
    need: usize,
    /// The bytes there are.
    have: usize,
  },
}

/// How the header describes one column.
#[derive(Debug, Serialize, Deserialize)]
struct Described<'a> {
  /// Its name.
  #[serde(borrow)]
  name: Cow<'a, str>,
  /// The type of its elements.
  dtype: Dtype,
  /// The number of its elements.
  len: usize,
}

/// The JSON part of a payload, as written.
#[derive(Serialize)]
struct Head<'a, H: Serialize> {
  /// What the read says about its columns: units, scales, dictionaries.
  header: &'a H,
  /// Each column, in the order its bytes follow.
  columns: Vec<Described<'a>>,
}

/// The JSON part of a payload, as read back.
#[derive(Deserialize)]
struct ReadHead<'a> {
  /// The read's own header.
  header: serde_json::Value,
  /// Each column, in the order its bytes follow.
  #[serde(borrow)]
  columns: Vec<Described<'a>>,
}

/// A payload read back by [`decode`]: the read's header and each column by name, in order.
///
/// # Examples
///
/// Shown on [`decode`].
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
  /// The read's own header.
  pub header: serde_json::Value,
  /// Each column, with its name, in the order they were written.
  pub columns: Vec<(String, Column<'static>)>,
}

impl Decoded {
  /// The column named `name`, if any.
  ///
  /// # Examples
  ///
  /// Shown on [`decode`].
  #[must_use]
  pub fn column(&self, name: &str) -> Option<&Column<'static>> {
    self
      .columns
      .iter()
      .find(|(named, _)| named == name)
      .map(|(_, column)| column)
  }
}

/// The zeros that take `len` up to the next multiple of [`ALIGN`].
const fn padding(len: usize) -> usize {
  (ALIGN - len % ALIGN) % ALIGN
}

/// The payload of `header` and `columns`, in order.
///
/// # Errors
///
/// [`BinaryError::Json`] when `header` does not serialise, [`BinaryError::HeaderTooLong`] when its JSON passes
/// `u32::MAX` bytes.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{Column, decode, encode};
///
/// let wave: &[i16] = &[-3, 0, 7];
/// let bytes = encode(&serde_json::json!({ "scale": 0.5 }), &[("wave", Column::from(wave))])?;
/// let read = decode(&bytes)?;
///
/// assert_eq!(read.header["scale"], 0.5);
/// assert_eq!(read.column("wave"), Some(&Column::from(wave)));
/// # Ok::<(), the_dash::http::binary::BinaryError>(())
/// ```
pub fn encode<H: Serialize>(header: &H, columns: &[(&str, Column<'_>)]) -> Result<Vec<u8>, BinaryError> {
  let head = Head {
    header,
    columns: columns
      .iter()
      .map(|(name, column)| Described {
        name: Cow::Borrowed(name),
        dtype: column.dtype(),
        len: column.len(),
      })
      .collect(),
  };
  let json = serde_json::to_vec(&head)?;
  let length = u32::try_from(json.len()).map_err(|_| BinaryError::HeaderTooLong(json.len()))?;

  let body: usize = columns
    .iter()
    .map(|(_, column)| {
      let bytes = column.len() * column.dtype().size();

      bytes + padding(bytes)
    })
    .sum();
  let mut out = Vec::with_capacity(4 + json.len() + padding(json.len()) + body);

  out.extend_from_slice(&length.to_le_bytes());
  out.extend_from_slice(&json);
  out.resize(out.len() + padding(json.len()), 0);

  for (_, column) in columns {
    column.write_le(&mut out);
    out.resize(out.len() + padding(out.len()), 0);
  }

  Ok(out)
}

/// The reply of 200 carrying the payload of `header` and `columns`; a JSON 500 when it cannot be written.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{Column, response};
///
/// let points: &[f32] = &[0.0, 1.0, 2.0];
/// let reply = response(&serde_json::json!({ "rows": 1 }), &[("points", Column::from(points))]);
///
/// assert_eq!(reply.status, 200);
/// assert_eq!(reply.body.len() % 4, 0);
/// ```
#[must_use]
pub fn response<H: Serialize>(header: &H, columns: &[(&str, Column<'_>)]) -> Response {
  match encode(header, columns) {
    Ok(body) => Response::new(200, CONTENT_TYPE, body),
    Err(error) => Response::error(500, &format!("the binary reply could not be written: {error}")),
  }
}

/// The payload in `bytes` read back: the reader the tests use, the page's being `assets/parts/binary.js`.
///
/// # Errors
///
/// [`BinaryError::Truncated`] when `bytes` end before the length, the header or a column, and [`BinaryError::Json`]
/// when the header does not read.
///
/// # Examples
///
/// ```
/// use the_dash::http::binary::{Column, decode, encode};
///
/// let codes: &[u16] = &[4, 5];
/// let read = decode(&encode(&"labels", &[("codes", Column::from(codes))])?)?;
///
/// assert_eq!(read.header, "labels");
/// assert_eq!(read.column("codes").map(Column::len), Some(2));
/// assert_eq!(read.column("absent"), None);
/// # Ok::<(), the_dash::http::binary::BinaryError>(())
/// ```
pub fn decode(bytes: &[u8]) -> Result<Decoded, BinaryError> {
  let slice = |start: usize, len: usize| {
    let end = start.saturating_add(len);

    bytes.get(start..end).ok_or(BinaryError::Truncated {
      need: end,
      have: bytes.len(),
    })
  };

  let mut length = [0; 4];
  length.copy_from_slice(slice(0, 4)?);
  let length = u32::from_le_bytes(length) as usize;
  let head: ReadHead<'_> = serde_json::from_slice(slice(4, length)?)?;

  let mut at = 4 + length + padding(length);
  let mut columns = Vec::with_capacity(head.columns.len());

  for described in head.columns {
    let len = described.len.saturating_mul(described.dtype.size());
    columns.push((
      described.name.into_owned(),
      Column::read_le(described.dtype, slice(at, len)?),
    ));
    at = at.saturating_add(len + padding(len));
  }

  Ok(Decoded {
    header: head.header,
    columns,
  })
}

#[cfg(test)]
mod tests {
  use super::{ALIGN, BinaryError, Column, Dtype, decode, encode};

  #[test]
  fn every_column_type_reads_back_as_written_at_any_length_including_none() -> Result<(), BinaryError> {
    let floats = [1.5_f32, -0.0, f32::MAX, f32::MIN_POSITIVE, 3.25];
    let shorts = [i16::MIN, -1, 0, i16::MAX];
    let words = [0_u16, 1, u16::MAX];
    let bytes = [0_u8, 255, 7];
    let longs = [u32::MAX, 0, 42];
    let empty: [u16; 0] = [];

    for header_len in 0..ALIGN {
      // A header of every length modulo four moves every column's start through each padding.
      let header = "x".repeat(header_len);

      for take in 0..=floats.len() {
        let columns = [
          ("f", Column::from(&floats[..take])),
          ("u8", Column::from(&bytes[..take.min(bytes.len())])),
          ("i", Column::from(&shorts[..take.min(shorts.len())])),
          ("none", Column::from(&empty[..])),
          ("w", Column::from(&words[..take.min(words.len())])),
          ("l", Column::from(&longs[..take.min(longs.len())])),
        ];

        let written = encode(&header, &columns)?;
        let read = decode(&written)?;

        assert_eq!(written.len() % ALIGN, 0);
        assert_eq!(read.header, serde_json::Value::String(header.clone()));
        assert_eq!(read.columns.len(), columns.len());

        for ((name, column), (read_name, read_column)) in columns.iter().zip(&read.columns) {
          assert_eq!(
            (name, column),
            (&read_name.as_str(), read_column),
            "{header_len} {take}"
          );
        }
      }
    }

    Ok(())
  }

  #[test]
  fn every_column_starts_on_a_four_byte_boundary_so_a_typed_array_maps_it_in_place() -> Result<(), BinaryError> {
    let odd: &[u8] = &[1, 2, 3];
    let after: &[f32] = &[9.0];
    let written = encode(&"h", &[("odd", Column::from(odd)), ("after", Column::from(after))])?;

    let length = u32::from_le_bytes([written[0], written[1], written[2], written[3]]) as usize;
    let first = 4 + length.next_multiple_of(ALIGN);

    assert_eq!(first % ALIGN, 0);
    assert_eq!(&written[first..first + 3], odd);
    assert_eq!(
      &written[first + 3..first + 4],
      &[0],
      "the odd column is padded with a zero"
    );
    assert_eq!(&written[first + 4..first + 8], &9.0_f32.to_le_bytes());

    Ok(())
  }

  #[test]
  fn a_payload_cut_short_or_a_header_that_does_not_read_is_refused() -> Result<(), BinaryError> {
    let values: &[u32] = &[1, 2];
    let written = encode(&(), &[("v", Column::from(values))])?;

    assert!(matches!(
      decode(&written[..written.len() - 1]),
      Err(BinaryError::Truncated { .. })
    ));
    assert!(matches!(decode(&[2, 0, 0, 0, b'{', b'x']), Err(BinaryError::Json(_))));

    let unknown = br#"{"header":null,"columns":[{"name":"a","dtype":"f64","len":0}]}"#;
    let mut framed = u32::try_from(unknown.len()).map_or_else(|_| Vec::new(), |len| len.to_le_bytes().to_vec());
    framed.extend_from_slice(unknown);

    assert!(matches!(decode(&framed), Err(BinaryError::Json(_))), "f64 is no dtype");
    assert_eq!(Dtype::from_name("f64"), None);

    Ok(())
  }
}
