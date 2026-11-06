//! NPY arrays: streamed out with their hash computed on the way, mapped back in without a copy.
//!
//! Files are NPY v1.0, little-endian, C order, with the data starting at 4096 bytes (one page; `numpy.load` accepts
//! any header padded to a multiple of 64). Python reads them with `numpy.load(path, mmap_mode='r')` alone.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};

use crate::error::{StoreError, io};
use crate::hashing::{HEADER_LEN, HeaderLastHasher};
use crate::manifest::{FileEntry, normalize};
use crate::mmap::Mapped;

#[cfg(target_endian = "big")]
compile_error!("NPY arrays are written and read by casting native memory, which is little-endian only");

const MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Bytes before the header text in a v1.0 file: magic, version, and a `u16` header length.
const PREAMBLE_V1: usize = 10;

/// An NPY boolean: one byte, `0` or `1` (`|b1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
#[repr(transparent)]
pub struct Bool(pub u8);

impl From<bool> for Bool {
  fn from(flag: bool) -> Self {
    Self(u8::from(flag))
  }
}

impl From<Bool> for bool {
  fn from(flag: Bool) -> Self {
    flag.0 != 0
  }
}

/// The element types an NPY file here may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
  /// `<f4`.
  F32,
  /// `<f8`.
  F64,
  /// `|u1`.
  U8,
  /// `<u2`.
  U16,
  /// `<u4`.
  U32,
  /// `<u8`.
  U64,
  /// `|i1`.
  I8,
  /// `<i2`.
  I16,
  /// `<i4`.
  I32,
  /// `<i8`.
  I64,
  /// `|b1`.
  Bool,
}

impl Dtype {
  const ALL: [Self; 11] = [
    Self::F32,
    Self::F64,
    Self::U8,
    Self::U16,
    Self::U32,
    Self::U64,
    Self::I8,
    Self::I16,
    Self::I32,
    Self::I64,
    Self::Bool,
  ];

  /// The numpy type string.
  #[must_use]
  pub const fn descr(self) -> &'static str {
    match self {
      Self::F32 => "<f4",
      Self::F64 => "<f8",
      Self::U8 => "|u1",
      Self::U16 => "<u2",
      Self::U32 => "<u4",
      Self::U64 => "<u8",
      Self::I8 => "|i1",
      Self::I16 => "<i2",
      Self::I32 => "<i4",
      Self::I64 => "<i8",
      Self::Bool => "|b1",
    }
  }

  /// Bytes per element.
  #[must_use]
  pub const fn size(self) -> usize {
    match self {
      Self::U8 | Self::I8 | Self::Bool => 1,
      Self::U16 | Self::I16 => 2,
      Self::F32 | Self::U32 | Self::I32 => 4,
      Self::F64 | Self::U64 | Self::I64 => 8,
    }
  }

  /// The dtype a numpy type string names, accepting the native-order spellings numpy also writes (`<u1`, `=f4`).
  #[must_use]
  pub fn from_descr(descr: &str) -> Option<Self> {
    let mut chars = descr.chars();
    let order = chars.next()?;
    let code = chars.as_str();
    if !matches!(order, '<' | '|' | '=') {
      return None;
    }
    Self::ALL.into_iter().find(|dtype| &dtype.descr()[1..] == code)
  }
}

mod sealed {
  pub trait Sealed {}
}

/// A Rust type that is the in-memory form of one [`Dtype`].
pub trait NpyDtype: Pod + sealed::Sealed {
  /// The matching dtype.
  const DTYPE: Dtype;
}

macro_rules! npy_dtype {
  ($($ty:ty => $dtype:ident),* $(,)?) => {$(
    impl sealed::Sealed for $ty {}
    impl NpyDtype for $ty {
      const DTYPE: Dtype = Dtype::$dtype;
    }
  )*};
}

npy_dtype!(
  f32 => F32, f64 => F64, u8 => U8, u16 => U16, u32 => U32, u64 => U64,
  i8 => I8, i16 => I16, i32 => I32, i64 => I64, Bool => Bool,
);

fn npy_error(path: &Path, reason: impl Into<String>) -> StoreError {
  StoreError::Npy {
    path: path.to_path_buf(),
    reason: reason.into(),
  }
}

/// The page-sized v1.0 header for `shape`, or `None` if it does not fit.
fn header(dtype: Dtype, shape: &[u64]) -> Option<[u8; HEADER_LEN]> {
  let dims: Vec<String> = shape.iter().map(u64::to_string).collect();
  let tuple = if dims.len() == 1 {
    format!("({},)", dims[0])
  } else {
    format!("({})", dims.join(", "))
  };
  let text = format!(
    "{{'descr': '{}', 'fortran_order': False, 'shape': {tuple}, }}",
    dtype.descr()
  );
  if PREAMBLE_V1 + text.len() + 1 > HEADER_LEN {
    return None;
  }
  let mut out = [b' '; HEADER_LEN];
  out[..6].copy_from_slice(MAGIC);
  out[6] = 1;
  out[7] = 0;
  let text_len = u16::try_from(HEADER_LEN - PREAMBLE_V1).ok()?;
  out[8..10].copy_from_slice(&text_len.to_le_bytes());
  out[PREAMBLE_V1..PREAMBLE_V1 + text.len()].copy_from_slice(text.as_bytes());
  out[HEADER_LEN - 1] = b'\n';
  Some(out)
}

/// Streams a C-order array of `T` into an NPY file, rows of shape `row_shape` at a time; the leading dimension is
/// counted and written into the header at [`finish`](Self::finish), which also returns the file's [`FileEntry`].
#[derive(Debug)]
pub struct NpyWriter<T: NpyDtype> {
  file: BufWriter<File>,
  path: PathBuf,
  relative: String,
  row_shape: Vec<u64>,
  row_len: u64,
  elements: u64,
  hasher: HeaderLastHasher,
  element: PhantomData<T>,
}

impl<T: NpyDtype> NpyWriter<T> {
  /// Creates `dir/relative` (and its parent directories). `row_shape` is every dimension after the first; it may be
  /// empty for a one-dimensional array but may not contain a zero.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a refused `relative`, [`StoreError::Npy`] if
  /// `row_shape` holds a zero, has too many dimensions or overflows, and [`StoreError::Io`] if the file cannot be
  /// created.
  pub fn create(dir: &Path, relative: &str, row_shape: &[u64]) -> Result<Self, StoreError> {
    let relative = normalize(relative)?;
    let path = dir.join(&relative);
    if row_shape.contains(&0) {
      return Err(npy_error(
        &path,
        "a zero in the row shape leaves the leading dimension unknowable",
      ));
    }
    let mut widest = vec![u64::MAX];
    widest.extend_from_slice(row_shape);
    let placeholder = header(T::DTYPE, &widest).ok_or_else(|| npy_error(&path, "too many dimensions"))?;
    let row_len = row_shape
      .iter()
      .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim))
      .ok_or_else(|| npy_error(&path, "row shape overflows"))?;
    if let Some(parent) = path.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }
    let mut file = BufWriter::with_capacity(1 << 20, File::create(&path).map_err(io(&path))?);
    file.write_all(&placeholder).map_err(io(&path))?;
    Ok(Self {
      file,
      path,
      relative,
      row_shape: row_shape.to_vec(),
      row_len,
      elements: 0,
      hasher: HeaderLastHasher::new(),
      element: PhantomData,
    })
  }

  /// Writes a whole array of known `shape` in one call.
  ///
  /// # Errors
  ///
  /// As [`NpyWriter::create`], [`NpyWriter::write`] and [`NpyWriter::finish`], plus [`StoreError::Npy`] if `shape` is
  /// zero-dimensional or does not hold `data.len()` elements.
  pub fn write_array(dir: &Path, relative: &str, shape: &[u64], data: &[T]) -> Result<FileEntry, StoreError> {
    let Some((&rows, row_shape)) = shape.split_first() else {
      return Err(npy_error(
        &dir.join(relative),
        "a zero-dimensional array is not supported",
      ));
    };
    let mut writer = Self::create(dir, relative, row_shape)?;
    writer.write(data)?;
    if writer.rows() != Some(rows) {
      return Err(npy_error(
        &writer.path,
        format!("shape {shape:?} does not hold {} elements", data.len()),
      ));
    }
    writer.finish()
  }

  /// Appends elements in C order. They need not be whole rows until [`finish`](Self::finish).
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the write fails.
  pub fn write(&mut self, data: &[T]) -> Result<(), StoreError> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    self.hasher.update(bytes);
    self.file.write_all(bytes).map_err(io(&self.path))?;
    self.elements += data.len() as u64;
    Ok(())
  }

  /// Rows written so far, if they are whole.
  #[must_use]
  pub fn rows(&self) -> Option<u64> {
    self
      .elements
      .is_multiple_of(self.row_len)
      .then(|| self.elements / self.row_len)
  }

  /// Writes the header with the final shape and returns the file's entry, hashed while it was written.
  ///
  /// # Errors
  ///
  /// [`StoreError::Npy`] if the elements written do not make whole rows, and [`StoreError::Io`] if the header
  /// cannot be written.
  pub fn finish(self) -> Result<FileEntry, StoreError> {
    let Some(rows) = self.rows() else {
      return Err(npy_error(&self.path, "the elements written do not make whole rows"));
    };
    let mut shape = vec![rows];
    shape.extend_from_slice(&self.row_shape);
    let header = header(T::DTYPE, &shape).ok_or_else(|| npy_error(&self.path, "too many dimensions"))?;
    let path = self.path;
    let mut file = self.file.into_inner().map_err(|error| io(&path)(error.into_error()))?;
    file.seek(SeekFrom::Start(0)).map_err(io(&path))?;
    file.write_all(&header).map_err(io(&path))?;
    Ok(FileEntry {
      path: self.relative,
      bytes: HEADER_LEN as u64 + self.elements * T::DTYPE.size() as u64,
      blake3: self.hasher.finish(&header),
    })
  }
}

/// A minimal reader for the Python-literal header dictionary numpy writes.
struct HeaderParser<'a> {
  text: &'a [u8],
  at: usize,
}

/// One value in the header dictionary.
enum Literal {
  Text(String),
  Flag(bool),
  Tuple(Vec<u64>),
}

impl HeaderParser<'_> {
  fn skip_space(&mut self) {
    while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
      self.at += 1;
    }
  }

  fn eat(&mut self, byte: u8) -> bool {
    self.skip_space();
    if self.text.get(self.at) == Some(&byte) {
      self.at += 1;
      true
    } else {
      false
    }
  }

  fn string(&mut self) -> Option<String> {
    self.skip_space();
    let quote = *self.text.get(self.at).filter(|&&q| q == b'\'' || q == b'"')?;
    let start = self.at + 1;
    let length = self.text.get(start..)?.iter().position(|&b| b == quote)?;
    self.at = start + length + 1;
    String::from_utf8(self.text[start..start + length].to_vec()).ok()
  }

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
  fn dictionary(mut self) -> Option<(String, bool, Vec<u64>)> {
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

/// A memory-mapped NPY array, validated on open: magic, version, dtype, C order, and a size that matches the shape.
#[derive(Debug)]
pub struct Npy {
  map: Mapped,
  path: PathBuf,
  dtype: Dtype,
  shape: Vec<u64>,
  data_start: usize,
}

impl Npy {
  // Soundness contract: the mapped bytes back a live `&[u8]`, so nothing may truncate or rewrite the file while this
  // value lives. Store files meet it by construction (written once in staging, renamed into place, removed only by
  // rename or unlink); prefer `Artifact::npy`, and use this directly only on such a file or on one's own staging.
  /// Maps and validates an NPY file that nothing rewrites or truncates while it is mapped (a store file).
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or mapped, and [`StoreError::Npy`] if it is not a well-formed NPY
  /// file of a supported dtype.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
    let path = path.as_ref();
    let map = Mapped::open(path)?;
    let bytes = map.bytes();
    if bytes.len() < PREAMBLE_V1 || &bytes[..6] != MAGIC {
      return Err(npy_error(path, "not an NPY file"));
    }
    let (text_len, preamble) = match bytes[6] {
      1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), PREAMBLE_V1),
      2 | 3 if bytes.len() >= 12 => {
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        (
          usize::try_from(len).map_err(|_| npy_error(path, "header too long"))?,
          12,
        )
      }
      major => return Err(npy_error(path, format!("unsupported NPY version {major}"))),
    };
    let data_start = preamble + text_len;
    let text = bytes
      .get(preamble..data_start)
      .ok_or_else(|| npy_error(path, "truncated header"))?;
    let (descr, fortran, shape) = HeaderParser { text, at: 0 }
      .dictionary()
      .ok_or_else(|| npy_error(path, "unreadable header dictionary"))?;
    let dtype = Dtype::from_descr(&descr).ok_or_else(|| npy_error(path, format!("unsupported dtype {descr:?}")))?;
    if fortran && shape.len() > 1 {
      return Err(npy_error(path, "Fortran-order arrays are not supported"));
    }
    let expected = shape
      .iter()
      .try_fold(dtype.size() as u64, |acc, &dim| acc.checked_mul(dim))
      .ok_or_else(|| npy_error(path, "shape overflows"))?;
    let actual = (bytes.len() - data_start) as u64;
    if actual != expected {
      return Err(npy_error(
        path,
        format!("{actual} data bytes, but the shape needs {expected}"),
      ));
    }
    Ok(Self {
      map,
      path: path.to_path_buf(),
      dtype,
      shape,
      data_start,
    })
  }

  /// The element type.
  #[must_use]
  pub fn dtype(&self) -> Dtype {
    self.dtype
  }

  /// The shape, leading dimension first.
  #[must_use]
  pub fn shape(&self) -> &[u64] {
    &self.shape
  }

  /// Number of elements.
  #[must_use]
  pub fn len(&self) -> usize {
    self.data().len() / self.dtype.size()
  }

  /// Whether the array has no elements.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.data().is_empty()
  }

  /// The raw little-endian data bytes, in C order.
  #[must_use]
  pub fn data(&self) -> &[u8] {
    &self.map.bytes()[self.data_start..]
  }

  /// The elements as `T`, without a copy. Fails if `T` is not the file's dtype or the data is misaligned for it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Npy`] if `T` is not the file's dtype or the data is misaligned for it.
  pub fn as_slice<T: NpyDtype>(&self) -> Result<&[T], StoreError> {
    if T::DTYPE != self.dtype {
      return Err(npy_error(
        &self.path,
        format!("holds {}, not {}", self.dtype.descr(), T::DTYPE.descr()),
      ));
    }
    bytemuck::try_cast_slice(self.data()).map_err(|error| npy_error(&self.path, format!("{error:?}")))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_header_is_numpy_v1_padded_to_a_page() -> Result<(), &'static str> {
    let bytes = header(Dtype::F32, &[3, 105]).ok_or("no header")?;
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 4086);
    let text = b"{'descr': '<f4', 'fortran_order': False, 'shape': (3, 105), }";
    assert_eq!(&bytes[10..10 + text.len()], text);
    assert!(bytes[10 + text.len()..HEADER_LEN - 1].iter().all(|&b| b == b' '));
    assert_eq!(bytes[HEADER_LEN - 1], b'\n');
    let one = header(Dtype::Bool, &[7]).ok_or("no header")?;
    assert!(one[10..].starts_with(b"{'descr': '|b1', 'fortran_order': False, 'shape': (7,), }"));
    Ok(())
  }

  #[test]
  fn numpy_written_headers_parse() {
    let text = b"{'descr': '<i8', 'fortran_order': False, 'shape': (2, 3), }      \n";
    let parsed = HeaderParser { text, at: 0 }.dictionary();
    assert_eq!(parsed, Some(("<i8".to_owned(), false, vec![2, 3])));
    let scalar = HeaderParser {
      text: b"{'descr': '<f8', 'fortran_order': True, 'shape': (), }",
      at: 0,
    };
    assert_eq!(scalar.dictionary(), Some(("<f8".to_owned(), true, vec![])));
    let extra = HeaderParser {
      text: b"{'descr': '<f8', 'fortran_order': True, 'shape': (), 'x': 1}",
      at: 0,
    };
    assert!(extra.dictionary().is_none());
  }

  #[test]
  fn descr_spellings_map_to_one_dtype() {
    assert_eq!(Dtype::from_descr("<u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("|u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("=f4"), Some(Dtype::F32));
    assert_eq!(Dtype::from_descr(">f4"), None);
    assert_eq!(Dtype::from_descr("<c8"), None);
  }
}
