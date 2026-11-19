//! The deterministic safetensors writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;

use super::{FORMAT, METADATA_KEY, dtype_name};
use crate::{FormatsError, TensorView};

/// Writes `tensors` and `metadata` as a safetensors file into `out`, and returns the bytes written.
///
/// The bytes depend only on the arguments' contents, not on their order or the process: the header lists tensors
/// and metadata sorted by name, and the data section holds the tensors widest type first, then by name, as the
/// reference implementation lays them out, so every tensor starts at a multiple of its element size. The header is
/// padded with spaces to a multiple of 8 bytes.
///
/// # Errors
///
/// [`FormatsError::Tensor`] for a tensor whose bytes disagree with its shape, a name used twice or the reserved
/// name `__metadata__`; [`FormatsError::Write`] when `out` fails.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
///
/// use the_formats::{Dtype, TensorView, safetensors};
///
/// # fn main() -> Result<(), the_formats::FormatsError> {
/// let (a, b) = ([1_u8, 0, 1], 7_i64.to_le_bytes());
/// let tensors = [
///   TensorView { name: "mask", dtype: Dtype::Bool, shape: &[3], bytes: &a },
///   TensorView { name: "step", dtype: Dtype::I64, shape: &[], bytes: &b },
/// ];
/// let metadata = BTreeMap::from([("producer".to_owned(), "doc".to_owned())]);
///
/// let (mut one, mut two) = (Vec::new(), Vec::new());
/// safetensors::write(&mut one, &tensors, &metadata)?;
/// safetensors::write(&mut two, &[tensors[1], tensors[0]], &metadata)?;
///
/// assert_eq!(one, two, "the order of the arguments does not reach the bytes");
/// # Ok(())
/// # }
/// ```
pub fn write<W: Write>(
  mut out: W,
  tensors: &[TensorView<'_>],
  metadata: &BTreeMap<String, String>,
) -> Result<u64, FormatsError> {
  crate::validate_all(tensors)?;
  if tensors.iter().any(|tensor| tensor.name == METADATA_KEY) {
    return Err(FormatsError::tensor(
      METADATA_KEY,
      "the name is reserved for the metadata map",
    ));
  }

  let mut by_name: Vec<&TensorView<'_>> = tensors.iter().collect();
  by_name.sort_unstable_by_key(|tensor| tensor.name);

  let mut layout = by_name.clone();
  layout.sort_by_key(|tensor| std::cmp::Reverse(tensor.dtype.size()));

  let mut offsets = BTreeMap::new();
  let mut data_len = 0_u64;
  for tensor in &layout {
    let len = tensor.bytes.len() as u64;
    offsets.insert(tensor.name, (data_len, data_len + len));
    data_len += len;
  }

  let header = header_json(&by_name, &offsets, metadata);
  let to_io = FormatsError::write(FORMAT);
  out.write_all(&(header.len() as u64).to_le_bytes()).map_err(&to_io)?;
  out.write_all(header.as_bytes()).map_err(&to_io)?;
  for tensor in &layout {
    out.write_all(tensor.bytes).map_err(&to_io)?;
  }

  out.flush().map_err(&to_io)?;

  Ok(8 + header.len() as u64 + data_len)
}

/// The header's JSON with a fixed key order, padded with spaces so the data section starts 8-aligned.
fn header_json(
  by_name: &[&TensorView<'_>],
  offsets: &BTreeMap<&str, (u64, u64)>,
  metadata: &BTreeMap<String, String>,
) -> String {
  let mut json = String::from("{");
  if !metadata.is_empty() {
    let _ = write!(json, "{}:{{", quoted(METADATA_KEY));
    for (index, (key, value)) in metadata.iter().enumerate() {
      let comma = if index == 0 { "" } else { "," };
      let _ = write!(json, "{comma}{}:{}", quoted(key), quoted(value));
    }

    json.push('}');
  }

  for (index, tensor) in by_name.iter().enumerate() {
    let comma = if index == 0 && metadata.is_empty() { "" } else { "," };
    let (begin, end) = offsets.get(tensor.name).copied().unwrap_or_default();
    let shape: Vec<String> = tensor.shape.iter().map(u64::to_string).collect();
    let _ = write!(
      json,
      "{comma}{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{begin},{end}]}}",
      quoted(tensor.name),
      dtype_name(tensor.dtype),
      shape.join(",")
    );
  }

  json.push('}');
  while !(8 + json.len()).is_multiple_of(8) {
    json.push(' ');
  }

  json
}

/// `text` as a JSON string literal.
fn quoted(text: &str) -> String {
  // Serialising a `str` cannot fail; the fallback is never taken.
  serde_json::to_string(text).unwrap_or_default()
}
