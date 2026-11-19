//! A summary of any weight container, read without a tensor library.
//!
//! The container is told by its first bytes: `NRUB` is burnpack, `PK\x03\x04` a `PyTorch` zip archive, a
//! little-endian length followed by `{` safetensors, and a protobuf `ModelProto` (or an `.onnx` name) ONNX. Only
//! headers are read for the first three; an ONNX file is read whole, since its tensors sit inside the protobuf.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use crate::onnx::GraphInfo;
use crate::{FormatsError, bpk, onnx, safetensors, torch};

/// The largest ONNX file read: a protobuf message cannot pass 2 GiB.
pub const MAX_ONNX_BYTES: u64 = 2 << 30;

/// The longest `version`, `byteorder` or similar entry of an archive whose text is read.
const SMALL_ENTRY_BYTES: u64 = 64;

/// The four containers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FormatKind {
  /// Burn's native burnpack (`.bpk`).
  Bpk,
  /// safetensors.
  Safetensors,
  /// A `PyTorch` zip archive (`.pt`, `.pth`, `.bin`).
  Torch,
  /// ONNX.
  Onnx,
}

impl FormatKind {
  /// The container's lowercase name.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Bpk => "bpk",
      Self::Safetensors => "safetensors",
      Self::Torch => "pytorch",
      Self::Onnx => "onnx",
    }
  }
}

/// One tensor a file describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
  /// Its path.
  pub name: String,
  /// Its element type in lowercase (`f32`, `bf16`, `bool`); a type with no [`Dtype`](crate::Dtype) keeps the
  /// container's own name, lowercased (`f8_e4m3`, `u32`).
  pub dtype: String,
  /// Its dimensions, outermost first.
  pub shape: Vec<u64>,
  /// Where its bytes start, from the start of the file.
  pub offset: u64,
  /// How many bytes it has.
  pub len: u64,
  /// Its Burn parameter id (burnpack only).
  pub param_id: Option<u64>,
}

/// One entry of a zip archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
  /// Its path in the archive.
  pub name: String,
  /// Where its data starts, from the start of the file.
  pub offset: u64,
  /// Its data's length in the file.
  pub len: u64,
  /// Whether the data is compressed (torch never compresses).
  pub compressed: bool,
}

/// What a weight file holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Contents {
  /// The container.
  pub format: FormatKind,
  /// The tensors, in file order. Empty for a `PyTorch` archive: their names live in the pickle, which is not read.
  pub tensors: Vec<TensorInfo>,
  /// The string metadata: safetensors' `__metadata__`, burnpack's map and its scalars (`scalar.<name>`), ONNX's
  /// metadata properties, and a `PyTorch` archive's `byteorder`, `version`, `.format_version` and
  /// `.storage_alignment` entries.
  pub metadata: BTreeMap<String, String>,
  /// The graph, for ONNX.
  pub graph: Option<GraphInfo>,
  /// The zip entries, for a `PyTorch` archive.
  pub entries: Vec<Entry>,
}

impl Contents {
  /// Contents with only a format and tensors.
  fn new(format: FormatKind, tensors: Vec<TensorInfo>, metadata: BTreeMap<String, String>) -> Self {
    Self {
      format,
      tensors,
      metadata,
      graph: None,
      entries: Vec::new(),
    }
  }
}

/// A seekable source of known length; every read is checked against that length before it allocates.
pub(crate) struct Source<R> {
  /// The bytes.
  reader: R,
  /// Their length.
  len: u64,
}

impl<R: Read + Seek> Source<R> {
  /// The source's length.
  pub(crate) const fn len(&self) -> u64 {
    self.len
  }

  /// `len` bytes at `offset`, or [`FormatsError::Truncated`] when the source ends first.
  pub(crate) fn read_at(&mut self, offset: u64, len: u64) -> Result<Vec<u8>, FormatsError> {
    let end = offset.saturating_add(len);
    if end > self.len {
      return Err(FormatsError::Truncated {
        format: "file",
        needed: end,
        have: self.len,
      });
    }

    // `len` was checked against the source's length above, so no header field sizes this alone.
    let mut bytes = vec![0; usize::try_from(len).unwrap_or(usize::MAX)];
    self
      .reader
      .seek(SeekFrom::Start(offset))
      .and_then(|_| self.reader.read_exact(&mut bytes))
      .map_err(|source| FormatsError::Read {
        path: "<source>".into(),
        source,
      })?;

    Ok(bytes)
  }
}

/// Reads what the weight file at `path` holds: its container, tensors, metadata, and graph or zip entries.
///
/// # Errors
///
/// [`FormatsError::Read`] when the file cannot be read, [`FormatsError::UnknownFormat`] when its first bytes name
/// no container, and the errors of the container's reader for a malformed file.
pub fn inspect(path: &Path) -> Result<Contents, FormatsError> {
  let opened = File::open(path).and_then(|file| Ok((file.metadata()?.len(), file)));
  let (len, file) = opened.map_err(|source| FormatsError::Read {
    path: path.to_owned(),
    source,
  })?;
  let onnx_name = path
    .extension()
    .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"));

  read(&mut Source { reader: file, len }, onnx_name).map_err(|error| match error {
    FormatsError::UnknownFormat { .. } => FormatsError::UnknownFormat { path: path.to_owned() },
    FormatsError::Read { source, .. } => FormatsError::Read {
      path: path.to_owned(),
      source,
    },
    other => other,
  })
}

/// Reads what the weight file in `bytes` holds, as [`inspect`] does for a file.
///
/// # Errors
///
/// [`FormatsError::UnknownFormat`] when the first bytes name no container, and the errors of the container's
/// reader for malformed bytes.
pub fn inspect_bytes(bytes: &[u8]) -> Result<Contents, FormatsError> {
  read(
    &mut Source {
      reader: Cursor::new(bytes),
      len: bytes.len() as u64,
    },
    false,
  )
}

/// Tells the container by its first bytes and reads it.
fn read<R: Read + Seek>(source: &mut Source<R>, onnx_name: bool) -> Result<Contents, FormatsError> {
  let start = source.read_at(0, source.len().min(16))?;

  if start.starts_with(&bpk::MAGIC.to_le_bytes()) {
    read_bpk(source)
  } else if start.starts_with(b"PK\x03\x04") {
    read_torch(source)
  } else if is_safetensors(&start, source.len()) {
    read_safetensors(source)
  } else if onnx_name || start.first() == Some(&0x08) {
    read_onnx(source)
  } else {
    Err(FormatsError::UnknownFormat { path: "<bytes>".into() })
  }
}

/// Whether `start` begins with a safetensors header length that fits the file, followed by `{`.
fn is_safetensors(start: &[u8], len: u64) -> bool {
  match (start.first_chunk::<8>(), start.get(8)) {
    (Some(prefix), Some(b'{')) => u64::from_le_bytes(*prefix) <= len - 8,
    _ => false,
  }
}

/// A safetensors file: its header, checked against the file's length.
fn read_safetensors<R: Read + Seek>(source: &mut Source<R>) -> Result<Contents, FormatsError> {
  let prefix = source.read_at(0, 8)?;
  let needed = prefix
    .first_chunk::<8>()
    .map_or(8, |prefix| 8_u64.saturating_add(u64::from_le_bytes(*prefix)));
  // A length above the limit or past the end is refused by `header` from the prefix alone, before any large read.
  let bytes = if needed <= 8 + safetensors::MAX_HEADER_BYTES && needed <= source.len() {
    source.read_at(0, needed)?
  } else {
    prefix
  };
  let header = safetensors::header(&bytes)?;

  if header.file_len() != source.len() {
    return Err(FormatsError::malformed(
      "safetensors",
      format!(
        "the file is {} bytes; its header describes {}",
        source.len(),
        header.file_len()
      ),
    ));
  }

  Ok(Contents::new(FormatKind::Safetensors, header.tensors, header.metadata))
}

/// A burnpack file: its header, checked against the file's length.
fn read_bpk<R: Read + Seek>(source: &mut Source<R>) -> Result<Contents, FormatsError> {
  let fixed = source.read_at(0, bpk::HEADER_BYTES.min(source.len()))?;
  let size = fixed
    .get(6..10)
    .and_then(|b| b.try_into().ok())
    .map_or(0, u32::from_le_bytes);
  let needed = bpk::HEADER_BYTES + u64::from(size);
  // As for safetensors: an oversized or truncated metadata length is refused from the fixed header alone.
  let bytes = if u64::from(size) <= bpk::MAX_METADATA_BYTES && needed <= source.len() {
    source.read_at(0, needed)?
  } else {
    fixed
  };
  let header = bpk::header(&bytes)?;

  let end = header.data_start.saturating_add(header.data_len);
  if end > source.len() {
    return Err(FormatsError::Truncated {
      format: "burnpack",
      needed: end,
      have: source.len(),
    });
  }

  let mut metadata = header.metadata;
  metadata.extend(
    header
      .scalars
      .into_iter()
      .map(|(name, value)| (format!("scalar.{name}"), value)),
  );

  Ok(Contents::new(FormatKind::Bpk, header.tensors, metadata))
}

/// A `PyTorch` zip archive: its entries and the text of its small marker entries; the pickle is not read.
fn read_torch<R: Read + Seek>(source: &mut Source<R>) -> Result<Contents, FormatsError> {
  let entries = torch::zip::directory(source)?;
  let Some(pickle) = entries.iter().find(|entry| entry.name.ends_with("data.pkl")) else {
    return Err(FormatsError::malformed("pytorch", "a zip archive with no `data.pkl`"));
  };

  let prefix = pickle.name.trim_end_matches("data.pkl").to_owned();
  let mut metadata = BTreeMap::new();
  for name in ["byteorder", "version", ".format_version", ".storage_alignment"] {
    let wanted = format!("{prefix}{name}");
    let Some(entry) = entries.iter().find(|entry| entry.name == wanted) else {
      continue;
    };
    if entry.compressed || entry.len > SMALL_ENTRY_BYTES {
      return Err(FormatsError::malformed(
        "pytorch",
        format!("`{wanted}` is compressed or longer than a marker"),
      ));
    }

    let text = source.read_at(entry.offset, entry.len)?;
    let text = String::from_utf8_lossy(&text).trim().to_owned();
    metadata.insert(name.to_owned(), text);
  }

  if metadata.get("byteorder").is_some_and(|order| order == "big") {
    return Err(FormatsError::BigEndian {
      format: "pytorch",
      what: "archive (its `byteorder` entry)",
    });
  }

  Ok(Contents {
    entries,
    ..Contents::new(FormatKind::Torch, Vec::new(), metadata)
  })
}

/// An ONNX file: read whole, then its graph, initializers and metadata properties.
fn read_onnx<R: Read + Seek>(source: &mut Source<R>) -> Result<Contents, FormatsError> {
  if source.len() > MAX_ONNX_BYTES {
    return Err(FormatsError::TooLarge {
      format: "onnx",
      what: "the file",
      size: source.len(),
      limit: MAX_ONNX_BYTES,
      why: "the largest protobuf message",
    });
  }

  onnx::contents(&source.read_at(0, source.len())?)
}
