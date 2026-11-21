//! The binary forms: the generic runs every binary file gets, and the strings the workspace's own readers decode
//! from the formats it reads (zip and npz members, MAT v5, HDF5, weight containers, pickles).

use std::collections::HashSet;
use std::io::Cursor;

use the::adapter::hdf5::{Dtype, Hdf5File, ObjectKind};
use the::adapter::mat::{MatFile, Value};
use the::formats::{FormatKind, inspect_bytes};
use the::verdict::{NpyData, Npz};

use crate::pickle::pickle_strings;

/// How far into a file a NUL marks it as binary.
pub(crate) const BINARY_PROBE: usize = 8000;

/// The shortest printable ASCII run a binary file is scanned for, as `strings -n 8` reads it.
const ASCII_RUN: usize = 8;

/// The shortest run of printable characters read as UTF-16 or UTF-32.
const WIDE_RUN: usize = 3;

/// The shortest and longest printable ASCII run read when a NUL sits right before and right after it.
const NUL_BOUNDED: std::ops::RangeInclusive<usize> = 3..=7;

/// The HDF5 signature, found at the start of a file or after MATLAB's 512-byte user block.
const HDF5_SIGNATURE: &[u8] = b"\x89HDF\r\n\x1a\n";

/// Where an HDF5 signature may sit.
const HDF5_OFFSETS: [usize; 2] = [0, 512];

/// The most HDF5 objects one file's walk visits: a forged file cannot make the walk endless.
const MAX_HDF5_OBJECTS: usize = 100_000;

/// How many archives deep a member is still opened: a zip inside a zip inside a zip, and no further.
const MAX_NESTING: usize = 3;

/// The magic that opens a `.npy` file.
const NPY_MAGIC: &[u8] = b"\x93NUMPY";

/// Whether `bytes` is a binary file: a NUL in its first [`BINARY_PROBE`] bytes.
pub(crate) fn is_binary(bytes: &[u8]) -> bool {
  bytes[..bytes.len().min(BINARY_PROBE)].contains(&0)
}

/// A run of printable characters in a binary file, as ASCII bytes, and where each character sits in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Run {
  /// The file offset of the run's first character.
  pub(crate) offset: usize,
  /// Bytes from one character to the next: 1 for ASCII, 2 for UTF-16, 4 for UTF-32.
  pub(crate) stride: usize,
  /// The characters, one ASCII byte each.
  pub(crate) text: Vec<u8>,
}

impl Run {
  /// The file range the characters `start..end` of the run cover.
  pub(crate) fn span(&self, start: usize, end: usize) -> std::ops::Range<usize> {
    self.offset + start * self.stride..self.offset + end * self.stride
  }
}

/// Whether `byte` is a printable ASCII character, tab included, as `strings` counts them.
fn printable(byte: u8) -> bool {
  (0x20..=0x7e).contains(&byte) || byte == b'\t'
}

/// The generic runs of a binary file, whatever its format: printable ASCII runs of at least [`ASCII_RUN`] bytes,
/// shorter ones with a NUL on each side, and printable runs decoded as UTF-16LE, UTF-16BE and UTF-32LE.
pub(crate) fn generic_runs(bytes: &[u8]) -> Vec<Run> {
  let mut runs = ascii_runs(bytes);

  // A wide character is one printable byte and the rest zero; `at` is the printable byte's place in the unit.
  for (stride, at) in [(2, 0), (2, 1), (4, 0)] {
    for alignment in 0..stride {
      runs.extend(wide_runs(bytes, stride, at, alignment));
    }
  }

  runs
}

/// The printable ASCII runs that are long enough, or short and bounded by NULs.
fn ascii_runs(bytes: &[u8]) -> Vec<Run> {
  let mut runs = Vec::new();
  let mut start = 0;

  while start < bytes.len() {
    if !printable(bytes[start]) {
      start += 1;
      continue;
    }

    let end = bytes[start..]
      .iter()
      .position(|&byte| !printable(byte))
      .map_or(bytes.len(), |len| start + len);
    let len = end - start;
    let bounded = start > 0 && bytes[start - 1] == 0 && bytes.get(end) == Some(&0);

    if len >= ASCII_RUN || (bounded && NUL_BOUNDED.contains(&len)) {
      runs.push(Run {
        offset: start,
        stride: 1,
        text: bytes[start..end].to_vec(),
      });
    }

    start = end;
  }

  runs
}

/// The runs of wide characters of `stride` bytes starting at `alignment`, whose printable byte sits at `at` and every
/// other byte of which is zero.
fn wide_runs(bytes: &[u8], stride: usize, at: usize, alignment: usize) -> Vec<Run> {
  let character = |unit: &[u8]| {
    let byte = unit[at];
    let rest_zero = unit.iter().enumerate().all(|(place, &other)| place == at || other == 0);

    (printable(byte) && rest_zero).then_some(byte)
  };

  let mut runs = Vec::new();
  let mut current: Option<Run> = None;
  let units = bytes.get(alignment..).unwrap_or_default().chunks_exact(stride);

  for (index, unit) in units.enumerate() {
    match (character(unit), current.as_mut()) {
      (Some(byte), Some(run)) => run.text.push(byte),
      (Some(byte), None) => {
        current = Some(Run {
          offset: alignment + index * stride,
          stride,
          text: vec![byte],
        });
      }
      (None, _) => runs.extend(current.take().filter(|run| run.text.len() >= WIDE_RUN)),
    }
  }

  runs.extend(current.filter(|run| run.text.len() >= WIDE_RUN));

  runs
}

/// What a reader of the workspace decoded from a binary file.
#[derive(Debug, Default)]
pub(crate) struct Decoded {
  /// The reader that opened the file; `None` when none did and the file was scanned only generically.
  pub(crate) route: Option<&'static str>,
  /// Every string it decoded.
  pub(crate) strings: Vec<Vec<u8>>,
  /// Whether an archive member could not be inflated, or sat in an archive nested past [`MAX_NESTING`], so its bytes
  /// had only the archive's generic scans.
  pub(crate) uninflated: bool,
}

impl Decoded {
  /// The strings of a file the reader `route` opened.
  fn by(route: &'static str, strings: Vec<Vec<u8>>) -> Self {
    Self {
      route: Some(route),
      strings,
      uninflated: false,
    }
  }
}

/// The strings of a binary file, through the workspace's reader of its format, told by its first bytes.
pub(crate) fn decode(bytes: &[u8]) -> Decoded {
  decode_nested(bytes, 0)
}

/// [`decode`] for bytes found `depth` archives deep.
fn decode_nested(bytes: &[u8], depth: usize) -> Decoded {
  if bytes.starts_with(b"PK\x03\x04") {
    let archive = Npz::from_bytes("<bytes>", bytes.to_vec()).ok();
    let mut decoded = weights(bytes)
      .or_else(|| archive.as_ref().map(|archive| Decoded::by("npz", npz(archive))))
      .unwrap_or_default();

    if let Some(archive) = &archive {
      let (strings, uninflated) = members(archive, depth);
      decoded.strings.extend(strings);
      decoded.uninflated |= uninflated;
    }

    return decoded;
  }

  let hdf5_signed = HDF5_OFFSETS
    .iter()
    .any(|&at| bytes.get(at..at + HDF5_SIGNATURE.len()) == Some(HDF5_SIGNATURE));
  if hdf5_signed {
    return hdf5(bytes).map_or_else(Decoded::default, |strings| Decoded::by("hdf5", strings));
  }

  if bytes.starts_with(b"MATLAB") {
    return mat(bytes).map_or_else(Decoded::default, |strings| Decoded::by("mat", strings));
  }

  let pickle = match bytes {
    [0x80, 2..=5, ..] => Some(bytes),
    _ if bytes.starts_with(NPY_MAGIC) => object_pickle(bytes),
    _ => None,
  };

  if let Some(pickle) = pickle {
    let (strings, complete) = pickle_strings(pickle);

    return Decoded {
      route: complete.then_some("pickle"),
      strings,
      uninflated: false,
    };
  }

  weights(bytes).unwrap_or_default()
}

/// The member names and string arrays of an `.npz`, deflated members included.
fn npz(archive: &Npz) -> Vec<Vec<u8>> {
  let mut strings = Vec::new();

  for name in archive.names() {
    strings.push(name.as_bytes().to_vec());

    // A member the reader cannot decode keeps its generic scans; the others are still read.
    let Ok(array) = archive.array(name) else {
      continue;
    };

    if matches!(array.data, NpyData::Str(_)) {
      strings.extend(
        array
          .to_strings()
          .unwrap_or_default()
          .into_iter()
          .map(String::into_bytes),
      );
    }
  }

  strings
}

/// What every member of a zip archive holds once the npz reader's zip layer has inflated it: a text member whole, a
/// binary member's generic runs and the strings its own reader decodes. A member the layer cannot inflate (another
/// compression method), or any member of an archive nested past [`MAX_NESTING`], keeps only the archive's generic
/// scans, and the flag returned beside the strings says so.
fn members(archive: &Npz, depth: usize) -> (Vec<Vec<u8>>, bool) {
  // An archive this deep is not opened: its members are not read, so the file counts as scanned only generically.
  if depth >= MAX_NESTING {
    return (Vec::new(), true);
  }

  let mut strings = Vec::new();
  let mut uninflated = false;

  for name in archive.names() {
    let Ok(member) = archive.member_bytes(name) else {
      uninflated = true;
      continue;
    };

    if is_binary(&member) {
      strings.extend(generic_runs(&member).into_iter().map(|run| run.text));

      let nested = decode_nested(&member, depth + 1);
      strings.extend(nested.strings);
      uninflated |= nested.uninflated;
    } else {
      strings.push(member.into_owned());
    }
  }

  (strings, uninflated)
}

/// The pickle an object-dtype `.npy` holds after its header (numpy writes an `|O` array as one pickle), if it has one.
fn object_pickle(bytes: &[u8]) -> Option<&[u8]> {
  let (width, at) = match bytes.get(NPY_MAGIC.len())? {
    1 => (2, 8),
    2 | 3 => (4, 8),
    _ => return None,
  };
  let mut wide = [0_u8; 4];
  wide[..width].copy_from_slice(bytes.get(at..at + width)?);

  let start = (at + width).checked_add(usize::try_from(u32::from_le_bytes(wide)).ok()?)?;
  let header = bytes.get(at + width..start)?;
  let object = header.windows(4).any(|window| window == b"'|O'" || window == b"\"|O\"");

  object.then(|| bytes.get(start..)).flatten()
}

/// Every variable name, struct field name and char array of a MAT v5 file, into cells and structs.
fn mat(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
  let mut file = MatFile::from_reader(Cursor::new(bytes)).ok()?;
  let mut strings = Vec::new();

  // A variable that does not read stops the walk; what was read before it is kept.
  while let Ok(Some(variable)) = file.next_variable() {
    strings.push(variable.name().as_bytes().to_vec());

    let Ok(value) = variable.read() else {
      break;
    };

    let mut stack = vec![value];
    while let Some(value) = stack.pop() {
      match value {
        Value::Char(text) => strings.push(text.text().into_bytes()),
        Value::Struct(record) => {
          strings.extend(record.fields.into_iter().map(String::into_bytes));
          stack.extend(record.values);
        }
        Value::Cell(cell) => stack.extend(cell.items),
        _ => {}
      }
    }
  }

  Some(strings)
}

/// Every group, link and attribute name of an HDF5 file, and every string or MATLAB char dataset or attribute value.
fn hdf5(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
  let mut file = Hdf5File::open(Cursor::new(bytes)).ok()?;
  let mut strings = Vec::new();
  let mut seen = HashSet::new();
  let mut stack = vec![file.root()];

  while let Some(address) = stack.pop() {
    if seen.len() >= MAX_HDF5_OBJECTS {
      break;
    }

    if !seen.insert(address) {
      continue;
    }

    // An object the reader refuses keeps its generic scans; the walk goes on with the others.
    let Ok(object) = file.object(address) else {
      continue;
    };

    for attribute in &object.attributes {
      strings.push(attribute.name().as_bytes().to_vec());
      strings.extend(attribute.text_bytes().map(<[u8]>::to_vec));

      if matches!(attribute.dtype, Dtype::VarLen { .. }) {
        strings.extend(file.sequences(attribute).unwrap_or_default());
      }
    }

    match &object.kind {
      ObjectKind::Group(group) => {
        for (name, member) in file.members(group).unwrap_or_default() {
          strings.push(name.into_bytes());
          stack.push(member);
        }
      }
      ObjectKind::Dataset(dataset) => {
        let char_class =
          object.attribute("MATLAB_class").and_then(|class| class.text_bytes()) == Some(b"char".as_slice());

        match dataset.dtype {
          Dtype::String { .. } => {
            let data = file.read(dataset).unwrap_or_default();
            strings.extend(data.split(|&byte| byte == 0).map(<[u8]>::to_vec));
          }
          Dtype::Int { size: 2, .. } if char_class => {
            let data = file.read(dataset).unwrap_or_default();
            let units: Vec<u16> = data
              .as_chunks::<2>()
              .0
              .iter()
              .map(|pair| u16::from_le_bytes(*pair))
              .collect();
            strings.push(String::from_utf16_lossy(&units).into_bytes());
          }
          _ => {}
        }
      }
    }
  }

  Some(strings)
}

/// The names and metadata of a safetensors, burnpack, ONNX or `PyTorch` file, and a `PyTorch` archive's pickle.
fn weights(bytes: &[u8]) -> Option<Decoded> {
  let contents = inspect_bytes(bytes).ok()?;
  let mut strings: Vec<Vec<u8>> = Vec::new();

  strings.extend(contents.tensors.iter().map(|tensor| tensor.name.as_bytes().to_vec()));

  for (key, value) in &contents.metadata {
    strings.push(key.as_bytes().to_vec());
    strings.push(value.as_bytes().to_vec());
  }

  if let Some(graph) = &contents.graph {
    strings.push(graph.producer.as_bytes().to_vec());
    strings.push(graph.name.as_bytes().to_vec());
    strings.extend(
      graph
        .inputs
        .iter()
        .chain(&graph.outputs)
        .map(|value| value.name.as_bytes().to_vec()),
    );
    strings.extend(graph.operators.keys().map(|operator| operator.as_bytes().to_vec()));
  }

  for entry in &contents.entries {
    strings.push(entry.name.as_bytes().to_vec());

    // Torch stores its entries uncompressed, so the pickle is read in place.
    if entry.name.ends_with("data.pkl") && !entry.compressed {
      let start = usize::try_from(entry.offset).ok()?;
      let end = start.checked_add(usize::try_from(entry.len).ok()?)?;

      strings.extend(pickle_strings(bytes.get(start..end)?).0);
    }
  }

  let route = match contents.format {
    FormatKind::Bpk => "bpk",
    FormatKind::Safetensors => "safetensors",
    FormatKind::Torch => "pytorch",
    FormatKind::Onnx => "onnx",
  };

  Some(Decoded::by(route, strings))
}
