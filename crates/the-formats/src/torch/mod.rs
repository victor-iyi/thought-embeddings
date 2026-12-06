//! The `PyTorch` state-dict archive writer.
//!
//! The archive is what `torch.save` writes: a stored zip with every entry's data 64-byte aligned, holding
//! `archive/data.pkl` (a protocol-2 pickle of an `OrderedDict` of tensors), one `archive/data/<n>` of raw bytes per
//! tensor, and `version`, `byteorder`, `.format_version` and `.storage_alignment`. The pickle never names anything
//! `torch.load(weights_only=True)` refuses, so loading it runs no code. Reading a state dict is not done here: this
//! crate never interprets pickle opcodes, it only lists a zip's entries.

mod pickle;
pub(crate) mod zip;

use std::collections::BTreeMap;
use std::io::Write;

use pickle::Pickler;

use crate::{FormatsError, TensorView};

/// The container's name in errors.
const FORMAT: &str = "pytorch";

/// The largest archive written: zip64 is not, so every offset must fit a `u32`.
pub const MAX_BYTES: u64 = u32::MAX as u64;

/// The key of the state dict at the top level of an archive written with `extra`.
pub const STATE_DICT_KEY: &str = "model";

/// A plain value beside the tensors: what `torch.load(weights_only=True)` reads without running code.
#[derive(Clone, Debug, PartialEq)]
pub enum Plain {
  /// `None`.
  None,
  /// A boolean.
  Bool(bool),
  /// An integer.
  Int(i64),
  /// A float.
  Float(f64),
  /// A string.
  Str(String),
  /// A list.
  List(Vec<Plain>),
  /// A dict with string keys, written sorted by key.
  Dict(BTreeMap<String, Plain>),
}

impl Plain {
  /// The plain value of a JSON value: numbers become integers when they fit an `i64`, floats otherwise.
  #[must_use]
  pub fn from_json(value: &serde_json::Value) -> Self {
    match value {
      serde_json::Value::Null => Self::None,
      serde_json::Value::Bool(flag) => Self::Bool(*flag),
      serde_json::Value::Number(number) => number
        .as_i64()
        .map_or_else(|| Self::Float(number.as_f64().unwrap_or(f64::NAN)), Self::Int),
      serde_json::Value::String(text) => Self::Str(text.clone()),
      serde_json::Value::Array(items) => Self::List(items.iter().map(Self::from_json).collect()),
      serde_json::Value::Object(entries) => Self::Dict(
        entries
          .iter()
          .map(|(key, value)| (key.clone(), Self::from_json(value)))
          .collect(),
      ),
    }
  }
}

/// Writes `tensors` as a state-dict archive that `torch.load(weights_only=True)` accepts, and returns the bytes
/// written.
///
/// Without `extra` the pickle is the `OrderedDict` of the tensors, in the order given. With `extra`, which must be
/// a [`Plain::Dict`], it is a dict holding that `OrderedDict` under [`STATE_DICT_KEY`] and then `extra`'s entries,
/// the shape of a checkpoint (`torch.load(path)["model"]` is the state dict). The bytes depend only on the
/// arguments, so two processes write the same file; the archive's size is known before the first byte is written.
///
/// # Errors
///
/// [`FormatsError::Tensor`] for a tensor whose bytes disagree with its shape, or a name used twice;
/// [`FormatsError::Malformed`] when `extra` is not a dict or holds [`STATE_DICT_KEY`];
/// [`FormatsError::TooLarge`] when the archive would pass [`MAX_BYTES`], before anything is written;
/// [`FormatsError::Write`] when `out` fails.
///
/// # Examples
///
/// ```
/// use the_formats::{Dtype, TensorView, torch};
///
/// # fn main() -> Result<(), the_formats::FormatsError> {
/// let bytes = [0_u8; 24];
/// let weight = TensorView { name: "fc.weight", dtype: Dtype::F32, shape: &[2, 3], bytes: &bytes };
///
/// let mut file = Vec::new();
/// let written = torch::write_state_dict(&mut file, &[weight], None)?;
/// let contents = the_formats::inspect_bytes(&file)?;
///
/// assert_eq!(written, file.len() as u64);
/// assert!(contents.entries.iter().any(|entry| entry.name == "archive/data/0" && entry.offset % 64 == 0));
/// # Ok(())
/// # }
/// ```
pub fn write_state_dict<W: Write>(
  mut out: W,
  tensors: &[TensorView<'_>],
  extra: Option<&Plain>,
) -> Result<u64, FormatsError> {
  crate::validate_all(tensors)?;

  let mut pickler = Pickler::new();
  match extra {
    None => pickler.state_dict(tensors)?,
    Some(Plain::Dict(entries)) if entries.contains_key(STATE_DICT_KEY) => {
      return Err(FormatsError::malformed(
        FORMAT,
        format!("`extra` holds `{STATE_DICT_KEY}`, the state dict's key"),
      ));
    }
    Some(Plain::Dict(entries)) => pickler.dict_with(STATE_DICT_KEY, |p| p.state_dict(tensors), entries)?,
    Some(_) => return Err(FormatsError::malformed(FORMAT, "`extra` is not a dict")),
  }

  let (data_pkl, storages) = pickler.finish();
  let mut entries: Vec<(String, &[u8])> = vec![
    ("archive/data.pkl".into(), &data_pkl),
    ("archive/.format_version".into(), b"1"),
    ("archive/.storage_alignment".into(), b"64"),
    ("archive/byteorder".into(), b"little"),
  ];
  entries.extend(
    storages
      .iter()
      .enumerate()
      .map(|(index, bytes)| (format!("archive/data/{index}"), *bytes)),
  );
  entries.push(("archive/version".into(), b"3\n"));

  zip::write(&mut out, &entries)
}
