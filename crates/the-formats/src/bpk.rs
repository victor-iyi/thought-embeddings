//! The burnpack header reader.
//!
//! A burnpack file (Burn's native `.bpk`) is a 10-byte header (the magic `0x4255524E`, a format version, the
//! metadata's length, all little-endian), CBOR metadata naming each tensor's type, shape, byte range and parameter
//! id beside a string map and typed scalars, zero padding, then a data section whose tensors start 256-aligned.
//! Burn writes these files; this module only reads their header.

use std::collections::BTreeMap;

use ciborium::Value;

use crate::{ElemType, FormatsError, TensorInfo, TensorView, element_count};

/// The container's name in errors.
const FORMAT: &str = "burnpack";

/// The magic number, `"BURN"` read as a little-endian `u32`.
pub const MAGIC: u32 = 0x4255_524E;

/// The newest format version this reader knows.
pub const VERSION: u16 = 1;

/// The fixed header's length.
pub const HEADER_BYTES: u64 = 10;

/// The alignment of the data section's start.
pub const ALIGNMENT: u64 = 256;

/// The largest metadata read, Burn's own limit.
pub const MAX_METADATA_BYTES: u64 = 100 * 1024 * 1024;

/// The most tensors one file may describe, Burn's own limit.
pub const MAX_TENSORS: usize = 100_000;

/// The deepest CBOR nesting read, Burn's own limit.
const MAX_DEPTH: usize = 128;

/// A parsed burnpack header.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
  /// The format version.
  pub version: u16,
  /// Every tensor, in the order of its bytes in the file; `offset` counts from the file's start.
  pub tensors: Vec<TensorInfo>,
  /// The string metadata map.
  pub metadata: BTreeMap<String, String>,
  /// The typed scalars, each written as text (`int 3`, `float 0.5`, `bool true`).
  pub scalars: BTreeMap<String, String>,
  /// Where the data section starts.
  pub data_start: u64,
  /// The data section's length, to the end of its last tensor.
  pub data_len: u64,
}

impl Header {
  /// A view of every tensor in `file`, the whole file's bytes, in file order.
  ///
  /// # Errors
  ///
  /// [`FormatsError::Truncated`] when `file` ends before a tensor does, and [`FormatsError::Tensor`] for a tensor
  /// whose type has no [`Dtype`](crate::Dtype) (a `u32` or a quantised one).
  pub fn views<'a>(&'a self, file: &'a [u8]) -> Result<Vec<TensorView<'a>>, FormatsError> {
    crate::safetensors::tensor_views(FORMAT, &self.tensors, file)
  }
}

/// Reads the header at the start of `bytes`, which may be only a prefix of the file.
///
/// # Errors
///
/// [`FormatsError::Truncated`] with the bytes needed when `bytes` ends inside the metadata,
/// [`FormatsError::TooLarge`] for metadata above [`MAX_METADATA_BYTES`], and [`FormatsError::Malformed`] for a
/// wrong magic number, a newer version, or metadata that is not the CBOR Burn writes.
pub fn header(bytes: &[u8]) -> Result<Header, FormatsError> {
  let have = bytes.len() as u64;
  let Some(fixed) = bytes.first_chunk::<10>() else {
    return Err(FormatsError::Truncated {
      format: FORMAT,
      needed: HEADER_BYTES,
      have,
    });
  };

  let [m0, m1, m2, m3, v0, v1, s0, s1, s2, s3] = *fixed;
  if u32::from_le_bytes([m0, m1, m2, m3]) != MAGIC {
    return Err(FormatsError::malformed(FORMAT, "no burnpack magic number"));
  }

  let version = u16::from_le_bytes([v0, v1]);
  if version > VERSION {
    return Err(FormatsError::malformed(
      FORMAT,
      format!("version {version} is newer than {VERSION}, the newest known"),
    ));
  }

  let size = u64::from(u32::from_le_bytes([s0, s1, s2, s3]));
  if size > MAX_METADATA_BYTES {
    return Err(FormatsError::TooLarge {
      format: FORMAT,
      what: "the metadata",
      size,
      limit: MAX_METADATA_BYTES,
      why: "Burn's own limit",
    });
  }

  let end = HEADER_BYTES + size;
  if have < end {
    return Err(FormatsError::Truncated {
      format: FORMAT,
      needed: end,
      have,
    });
  }

  // `end` is at most `bytes.len()`, so it fits a `usize`.
  let cbor = &bytes[10..usize::try_from(end).unwrap_or(bytes.len())];
  let root: Value = ciborium::de::from_reader_with_recursion_limit(cbor, MAX_DEPTH)
    .map_err(|error| FormatsError::malformed(FORMAT, format!("metadata CBOR: {error}")))?;
  let root = as_map(&root, "the metadata")?;

  let data_start = end.div_ceil(ALIGNMENT) * ALIGNMENT;
  let mut tensors = match field(root, "tensors") {
    Some(value) => tensors(as_map(value, "`tensors`")?)?,
    None => return Err(FormatsError::malformed(FORMAT, "the metadata has no `tensors`")),
  };
  let metadata = field(root, "metadata").map_or_else(|| Ok(BTreeMap::new()), strings)?;
  let scalars = field(root, "scalars").map_or_else(|| Ok(BTreeMap::new()), scalars)?;

  tensors.sort_unstable_by(|a, b| (a.offset, a.len, &a.name).cmp(&(b.offset, b.len, &b.name)));
  let mut data_len = 0;
  for tensor in &mut tensors {
    if tensor.offset < data_len {
      return Err(FormatsError::malformed(
        FORMAT,
        format!("tensor `{}` overlaps the one before", tensor.name),
      ));
    }

    data_len = tensor.offset + tensor.len;
    tensor.offset = tensor
      .offset
      .checked_add(data_start)
      .ok_or_else(|| FormatsError::malformed(FORMAT, format!("tensor `{}` lies past the largest file", tensor.name)))?;
  }

  Ok(Header {
    version,
    tensors,
    metadata,
    scalars,
    data_start,
    data_len,
  })
}

/// The tensor descriptors, with offsets still relative to the data section.
fn tensors(entries: &[(Value, Value)]) -> Result<Vec<TensorInfo>, FormatsError> {
  if entries.len() > MAX_TENSORS {
    return Err(FormatsError::malformed(
      FORMAT,
      format!("{} tensors, above the limit of {MAX_TENSORS}", entries.len()),
    ));
  }

  entries
    .iter()
    .map(|(name, descriptor)| {
      let name = name
        .as_text()
        .ok_or_else(|| FormatsError::malformed(FORMAT, "a tensor name is not text"))?;
      let bad = |what: &str| FormatsError::malformed(FORMAT, format!("tensor `{name}`: {what}"));
      let descriptor = descriptor.as_map().ok_or_else(|| bad("the descriptor is not a map"))?;

      let (dtype, size) =
        dtype(field(descriptor, "dtype").ok_or_else(|| bad("no `dtype`"))?).ok_or_else(|| bad("an unknown `dtype`"))?;
      let shape = field(descriptor, "shape")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("no array `shape`"))?
        .iter()
        .map(as_u64)
        .collect::<Option<Vec<u64>>>()
        .ok_or_else(|| bad("a dimension is not a non-negative integer"))?;
      let [Some(begin), Some(end)] = (match field(descriptor, "data_offsets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
      {
        Some([begin, end]) => [as_u64(begin), as_u64(end)],
        _ => [None, None],
      }) else {
        return Err(bad("`data_offsets` is not two non-negative integers"));
      };
      let param_id = match field(descriptor, "param_id") {
        None | Some(Value::Null) => None,
        Some(value) => Some(as_u64(value).ok_or_else(|| bad("`param_id` is not a non-negative integer"))?),
      };

      if begin > end {
        return Err(bad("`data_offsets` end before they begin"));
      }

      // A quantised tensor packs its values and scales its own way; its length is not checked here.
      if let Some(size) = size
        && element_count(&shape).and_then(|numel| numel.checked_mul(size)) != Some(end - begin)
      {
        return Err(bad(&format!("{} bytes for shape {shape:?} of {dtype}", end - begin)));
      }

      Ok(TensorInfo {
        name: name.to_owned(),
        dtype: ElemType::from_name(&dtype),
        shape,
        offset: begin,
        len: end - begin,
        param_id,
      })
    })
    .collect()
}

/// This crate's name of a Burn `DType` and its bytes per element (`None` for a quantised type).
///
/// Burn writes a plain type as its variant's name (`"F32"`), a boolean as `{"Bool": store}` and a quantised type as
/// `{"QFloat": scheme}`.
fn dtype(value: &Value) -> Option<(String, Option<u64>)> {
  if let Some(name) = value.as_text() {
    let size = match name {
      "F64" | "I64" | "U64" => 8,
      "F32" | "Flex32" | "I32" | "U32" => 4,
      "F16" | "BF16" | "I16" | "U16" => 2,
      "I8" | "U8" => 1,
      _ => return None,
    };

    return Some((name.to_ascii_lowercase(), Some(size)));
  }

  match value.as_map()?.as_slice() {
    [(tag, store)] if tag.as_text() == Some("Bool") => match store.as_text()? {
      "Native" | "U8" => Some(("bool".to_owned(), Some(1))),
      "U32" => Some(("bool_u32".to_owned(), Some(4))),
      _ => None,
    },
    [(tag, _)] if tag.as_text() == Some("QFloat") => Some(("qfloat".to_owned(), None)),
    _ => None,
  }
}

/// A map of text to text.
fn strings(value: &Value) -> Result<BTreeMap<String, String>, FormatsError> {
  as_map(value, "`metadata`")?
    .iter()
    .map(|(key, value)| match (key.as_text(), value.as_text()) {
      (Some(key), Some(value)) => Ok((key.to_owned(), value.to_owned())),
      _ => Err(FormatsError::malformed(FORMAT, "a metadata entry is not text to text")),
    })
    .collect()
}

/// The typed scalars, each as text: `{"Int": 3}` -> `int 3`.
fn scalars(value: &Value) -> Result<BTreeMap<String, String>, FormatsError> {
  as_map(value, "`scalars`")?
    .iter()
    .map(|(key, value)| {
      let key = key
        .as_text()
        .ok_or_else(|| FormatsError::malformed(FORMAT, "a scalar's name is not text"))?;
      let bad = || FormatsError::malformed(FORMAT, format!("scalar `{key}` is not one of Int, UInt, Float, Bool"));
      let text = match value.as_map().map(Vec::as_slice) {
        Some([(tag, Value::Integer(number))]) if matches!(tag.as_text(), Some("Int" | "UInt")) => {
          format!("int {}", i128::from(*number))
        }
        Some([(tag, Value::Float(number))]) if tag.as_text() == Some("Float") => format!("float {number}"),
        Some([(tag, Value::Bool(flag))]) if tag.as_text() == Some("Bool") => format!("bool {flag}"),
        _ => return Err(bad()),
      };

      Ok((key.to_owned(), text))
    })
    .collect()
}

/// The entries of a CBOR map, or an error naming `what`.
fn as_map<'a>(value: &'a Value, what: &str) -> Result<&'a [(Value, Value)], FormatsError> {
  value
    .as_map()
    .map(Vec::as_slice)
    .ok_or_else(|| FormatsError::malformed(FORMAT, format!("{what} is not a map")))
}

/// The value of the text key `name` in a CBOR map.
fn field<'a>(entries: &'a [(Value, Value)], name: &str) -> Option<&'a Value> {
  entries
    .iter()
    .find(|(key, _)| key.as_text() == Some(name))
    .map(|(_, value)| value)
}

/// A CBOR integer as a `u64`, or `None` when it is negative, too large or not an integer.
fn as_u64(value: &Value) -> Option<u64> {
  value.as_integer().and_then(|number| u64::try_from(number).ok())
}
