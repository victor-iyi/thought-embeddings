//! The safetensors header reader and file writer.
//!
//! A file is an 8-byte little-endian header length `n`, `n` bytes of JSON naming each tensor's type, shape and byte
//! range, then the data section. The reader works on any prefix that holds the header, so a remote file can be
//! read by range; the writer is deterministic.

mod write;

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde_json::Value;

use crate::{Dtype, ElemType, FormatsError, TensorInfo, TensorView, element_count};

pub use write::write;

/// The container's name in errors.
const FORMAT: &str = "safetensors";

/// The largest JSON header read, the same limit the reference implementation sets.
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// The most tensors one header may describe.
pub const MAX_TENSORS: usize = 1 << 20;

/// The JSON key of the string metadata map.
pub(crate) const METADATA_KEY: &str = "__metadata__";

/// A parsed safetensors header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
  /// Every tensor, in the order of its bytes in the file; `offset` counts from the file's start.
  pub tensors: Vec<TensorInfo>,
  /// The string metadata map (`__metadata__`).
  pub metadata: BTreeMap<String, String>,
  /// Where the data section starts: 8 plus the header length.
  pub data_start: u64,
  /// The data section's length, from the tensors' byte ranges.
  pub data_len: u64,
}

impl Header {
  /// The file's length that this header describes.
  #[must_use]
  pub const fn file_len(&self) -> u64 {
    self.data_start.saturating_add(self.data_len)
  }

  /// A view of every tensor in `file`, the whole file's bytes, in file order.
  ///
  /// # Errors
  ///
  /// [`FormatsError::Truncated`] when `file` ends before the data section does, and [`FormatsError::Tensor`] for a
  /// tensor whose type none of this crate's writers take (a safetensors `F8_E4M3`, say).
  pub fn views<'a>(&'a self, file: &'a [u8]) -> Result<Vec<TensorView<'a>>, FormatsError> {
    tensor_views(FORMAT, &self.tensors, file)
  }
}

/// Reads the header from the start of `reader`, a file of `len` bytes, reading only as far as its 8-byte length
/// announces; `path` names the file in a read error.
///
/// A length above [`MAX_HEADER_BYTES`] or past `len` is refused from the prefix alone, before any large read.
///
/// # Errors
///
/// [`FormatsError::Read`] when `reader` fails, and the errors of [`header`].
pub fn read_header(reader: &mut impl Read, len: u64, path: &Path) -> Result<Header, FormatsError> {
  let failed = |source| FormatsError::Read {
    path: path.to_owned(),
    source,
  };

  let mut bytes = Vec::with_capacity(8);
  reader.by_ref().take(8).read_to_end(&mut bytes).map_err(failed)?;

  if let Some(prefix) = bytes.first_chunk::<8>() {
    let announced = u64::from_le_bytes(*prefix);

    if announced <= MAX_HEADER_BYTES && announced.saturating_add(8) <= len {
      reader
        .by_ref()
        .take(announced)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    }
  }

  header(&bytes)
}

/// Reads the header at the start of `bytes`, which may be only a prefix of the file.
///
/// # Errors
///
/// [`FormatsError::Truncated`] with the bytes needed when `bytes` ends inside the header (read that many and call
/// again), [`FormatsError::TooLarge`] for a header above [`MAX_HEADER_BYTES`], and [`FormatsError::Malformed`] for
/// a header that is not valid JSON or whose tensors overlap, leave gaps or disagree with their shapes.
pub fn header(bytes: &[u8]) -> Result<Header, FormatsError> {
  let have = bytes.len() as u64;
  let Some(prefix) = bytes.first_chunk::<8>() else {
    return Err(FormatsError::Truncated {
      format: FORMAT,
      needed: 8,
      have,
    });
  };

  let len = u64::from_le_bytes(*prefix);
  if len > MAX_HEADER_BYTES {
    return Err(FormatsError::TooLarge {
      format: FORMAT,
      what: "the header",
      size: len,
      limit: MAX_HEADER_BYTES,
      why: "the limit of the reference implementation",
    });
  }

  let data_start = 8 + len;
  if have < data_start {
    return Err(FormatsError::Truncated {
      format: FORMAT,
      needed: data_start,
      have,
    });
  }

  // `data_start` is at most `bytes.len()`, so it fits a `usize`.
  let json = &bytes[8..usize::try_from(data_start).unwrap_or(bytes.len())];
  if json.first() != Some(&b'{') {
    return Err(FormatsError::malformed(FORMAT, "the header does not start with `{`"));
  }

  let entries: serde_json::Map<String, Value> =
    serde_json::from_slice(json).map_err(|error| FormatsError::malformed(FORMAT, format!("header JSON: {error}")))?;
  if entries.len() > MAX_TENSORS + 1 {
    return Err(FormatsError::malformed(
      FORMAT,
      format!("{} entries, above the limit of {MAX_TENSORS}", entries.len()),
    ));
  }

  let mut metadata = BTreeMap::new();
  let mut tensors = Vec::new();
  for (name, entry) in entries {
    if name == METADATA_KEY {
      metadata = parse_metadata(&entry)?;
    } else {
      tensors.push(parse_tensor(name, &entry)?);
    }
  }

  let data_len = check_layout(&mut tensors)?;
  if data_start.checked_add(data_len).is_none() {
    return Err(FormatsError::malformed(FORMAT, "the tensors lie past the largest file"));
  }

  // The data section's end fits a `u64`, so every tensor's start does too.
  for tensor in &mut tensors {
    tensor.offset += data_start;
  }

  Ok(Header {
    tensors,
    metadata,
    data_start,
    data_len,
  })
}

/// The `__metadata__` entry: an object of strings.
fn parse_metadata(entry: &Value) -> Result<BTreeMap<String, String>, FormatsError> {
  let Value::Object(map) = entry else {
    return Err(FormatsError::malformed(FORMAT, "`__metadata__` is not an object"));
  };

  map
    .iter()
    .map(|(key, value)| match value {
      Value::String(text) => Ok((key.clone(), text.clone())),
      _ => Err(FormatsError::malformed(
        FORMAT,
        format!("metadata `{key}` is not a string"),
      )),
    })
    .collect()
}

/// One tensor entry, with its offset still relative to the data section.
fn parse_tensor(name: String, entry: &Value) -> Result<TensorInfo, FormatsError> {
  let bad = |what: &str| FormatsError::malformed(FORMAT, format!("tensor `{name}`: {what}"));
  let Value::Object(fields) = entry else {
    return Err(bad("not an object"));
  };

  let dtype = fields
    .get("dtype")
    .and_then(Value::as_str)
    .ok_or_else(|| bad("no string `dtype`"))?;
  let bits = dtype_bits(dtype).ok_or_else(|| bad(&format!("unknown dtype `{dtype}`")))?;
  let shape = fields
    .get("shape")
    .and_then(Value::as_array)
    .ok_or_else(|| bad("no array `shape`"))?
    .iter()
    .map(Value::as_u64)
    .collect::<Option<Vec<u64>>>()
    .ok_or_else(|| bad("a dimension is not a non-negative integer"))?;
  let offsets = fields
    .get("data_offsets")
    .and_then(Value::as_array)
    .ok_or_else(|| bad("no array `data_offsets`"))?;
  let [Some(begin), Some(end)] = (match offsets.as_slice() {
    [begin, end] => [begin.as_u64(), end.as_u64()],
    _ => [None, None],
  }) else {
    return Err(bad("`data_offsets` is not two non-negative integers"));
  };

  if begin > end {
    return Err(bad("`data_offsets` end before they begin"));
  }

  let len = end - begin;
  let expected_bits = element_count(&shape).and_then(|numel| numel.checked_mul(bits));
  if expected_bits != len.checked_mul(8) {
    return Err(bad(&format!("{len} bytes for shape {shape:?} of {dtype}")));
  }

  // This crate's names are the format's, lowercased (`BOOL` -> `bool`, `BF16` -> `bf16`).
  Ok(TensorInfo {
    name,
    dtype: ElemType::from_name(&dtype.to_ascii_lowercase()),
    shape,
    offset: begin,
    len,
    param_id: None,
  })
}

/// Sorts `tensors` into file order and checks that they tile the data section from 0; returns its length.
fn check_layout(tensors: &mut [TensorInfo]) -> Result<u64, FormatsError> {
  tensors.sort_unstable_by(|a, b| (a.offset, a.len, &a.name).cmp(&(b.offset, b.len, &b.name)));

  let mut end = 0_u64;
  for tensor in tensors.iter() {
    if tensor.offset != end {
      return Err(FormatsError::malformed(
        FORMAT,
        format!(
          "tensor `{}` starts at {} where the one before ends at {end}",
          tensor.name, tensor.offset
        ),
      ));
    }

    end = tensor.offset + tensor.len;
  }

  Ok(end)
}

/// The bits per element of a safetensors dtype name, or `None` for a name the format does not define.
fn dtype_bits(name: &str) -> Option<u64> {
  Some(match name {
    "F4" => 4,
    "F6_E2M3" | "F6_E3M2" => 6,
    "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 8,
    "I16" | "U16" | "F16" | "BF16" => 16,
    "I32" | "U32" | "F32" => 32,
    "I64" | "U64" | "F64" | "C64" => 64,
    _ => return None,
  })
}

/// The safetensors name of a dtype.
pub(crate) const fn dtype_name(dtype: Dtype) -> &'static str {
  match dtype {
    Dtype::F64 => "F64",
    Dtype::F32 => "F32",
    Dtype::F16 => "F16",
    Dtype::Bf16 => "BF16",
    Dtype::I64 => "I64",
    Dtype::I32 => "I32",
    Dtype::I16 => "I16",
    Dtype::I8 => "I8",
    Dtype::U8 => "U8",
    Dtype::Bool => "BOOL",
  }
}

/// Views of `tensors` in `file`, whose offsets count from the file's start.
pub(crate) fn tensor_views<'a>(
  format: &'static str,
  tensors: &'a [TensorInfo],
  file: &'a [u8],
) -> Result<Vec<TensorView<'a>>, FormatsError> {
  tensors
    .iter()
    .map(|tensor| {
      let dtype = tensor
        .dtype
        .known()
        .ok_or_else(|| FormatsError::tensor(&tensor.name, format!("dtype `{}` has no view", tensor.dtype)))?;
      let end = tensor.offset.saturating_add(tensor.len);
      let range = usize::try_from(tensor.offset).ok().zip(usize::try_from(end).ok());
      let bytes = range
        .and_then(|(start, end)| file.get(start..end))
        .ok_or(FormatsError::Truncated {
          format,
          needed: end,
          have: file.len() as u64,
        })?;

      Ok(TensorView {
        name: &tensor.name,
        dtype,
        shape: &tensor.shape,
        bytes,
      })
    })
    .collect()
}
