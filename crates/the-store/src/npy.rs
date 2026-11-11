//! NPY arrays: streamed out with their hash computed on the way, mapped back in without a copy.
//!
//! Files are NPY v1.0, little-endian, C order, with the data starting at 4096 bytes (one page; `numpy.load` accepts
//! any header padded to a multiple of 64). Python reads them with `numpy.load(path, mmap_mode='r')` alone.
//!
//! [`NpyWriter`] streams rows out and hashes them on the way, so its [`FileEntry`] needs no reread; [`Npy`] maps a
//! file back and hands out its elements as a slice without copying. [`NpyDtype`] ties each supported Rust element
//! type to its [`Dtype`].
//!
//! ```
//! use the_store::{Npy, NpyWriter};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let mut writer = NpyWriter::<f32>::create(dir.path(), "samples/eeg.npy", &[3])?;
//! writer.write(&[1.0, 2.0, 3.0])?;
//! writer.write(&[4.0, 5.0, 6.0])?;
//! let entry = writer.finish()?;
//! assert_eq!(entry.bytes, 4096 + 6 * 4);
//!
//! let array = Npy::open(dir.path().join("samples/eeg.npy"))?;
//! assert_eq!(array.shape(), [2, 3]);
//! assert_eq!(array.as_slice::<f32>()?, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
//! # Ok(())
//! # }
//! ```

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

/// The six bytes every NPY file starts with.
const MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Bytes before the header text in a v1.0 file: magic, version, and a `u16` header length.
const PREAMBLE_V1: usize = 10;

/// An NPY boolean: one byte, `0` or `1` (`|b1`).
///
/// A plain `bool` cannot be cast from mapped bytes (any byte but 0 and 1 would be undefined behaviour), so arrays of
/// booleans use this. Any nonzero byte reads as `true`.
///
/// # Examples
///
/// ```
/// use the_store::Bool;
///
/// assert_eq!(Bool::from(true), Bool(1));
/// assert!(bool::from(Bool(7)), "any nonzero byte is true");
/// assert!(!bool::from(Bool::default()));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
#[repr(transparent)]
pub struct Bool(
  /// The stored byte: `0` for false, `1` (or any nonzero value read from elsewhere) for true.
  pub u8,
);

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

/// The element types an NPY file here may hold: little-endian numbers and one-byte booleans.
///
/// Each variant's documentation is the numpy type string it is written as.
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
  /// Every dtype, for lookups by type string.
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

  /// The numpy type string this crate writes, for example `<f4`.
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_store::Dtype::F32.descr(), "<f4");
  /// assert_eq!(the_store::Dtype::Bool.descr(), "|b1");
  /// ```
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
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_store::Dtype::I64.size(), 8);
  /// ```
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
  ///
  /// `None` for big-endian (`>`) strings and for types this crate does not support (complex, strings, objects).
  ///
  /// # Arguments
  ///
  /// * `descr` - the `descr` value of an NPY header.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::Dtype;
  ///
  /// assert_eq!(Dtype::from_descr("<u1"), Some(Dtype::U8));
  /// assert_eq!(Dtype::from_descr("=f8"), Some(Dtype::F64));
  /// assert_eq!(Dtype::from_descr(">f8"), None);
  /// ```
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

// Sealed: a foreign implementation could pair a type with the wrong dtype and read garbage through `as_slice`.
/// Keeps [`NpyDtype`] implemented only here.
mod sealed {
  /// Implemented exactly for the types [`super::NpyDtype`] is.
  pub trait Sealed {}
}

/// A Rust type that is the in-memory form of one [`Dtype`]: `f32`, `f64`, the eight fixed-width integers and
/// [`Bool`]. Sealed: no other type can implement it.
///
/// # Examples
///
/// ```
/// use the_store::{Dtype, NpyDtype};
///
/// fn dtype_of<T: NpyDtype>() -> Dtype {
///   T::DTYPE
/// }
/// assert_eq!(dtype_of::<u16>(), Dtype::U16);
/// ```
pub trait NpyDtype: Pod + sealed::Sealed {
  /// The matching dtype.
  const DTYPE: Dtype;
}

/// Implements [`NpyDtype`] (and the seal) for each `type => Dtype variant` pair.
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

/// A [`StoreError::Npy`] for `path`.
///
/// # Arguments
///
/// * `path` - the NPY file concerned.
/// * `reason` - what is wrong with it, as a short phrase.
fn npy_error(path: &Path, reason: impl Into<String>) -> StoreError {
  StoreError::Npy {
    path: path.to_path_buf(),
    reason: reason.into(),
  }
}

/// The page-sized v1.0 header for `shape`, or `None` if it does not fit.
///
/// # Arguments
///
/// * `dtype` - the element type.
/// * `shape` - every dimension, leading first; a one-element shape is written as Python's `(n,)`.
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

// On 1 GiB in 1.05 MB pieces (the `npy_throughput` example), hashing then writing took 0.32 s; hashing while the
// write runs on another core, 0.16 s. A small write is only a copy into the buffer, cheaper than handing work off.
/// Bytes in one [`NpyWriter::write`] call from which hashing and writing run at the same time.
const OVERLAP_MIN: usize = 256 << 10;

/// Streams a C-order array of `T` into an NPY file, rows of shape `row_shape` at a time; the leading dimension is
/// counted and written into the header at [`finish`](Self::finish), which also returns the file's [`FileEntry`].
///
/// The file starts with a placeholder header sized for the largest possible leading dimension, so the final header
/// always fits in the same page. A writer dropped without `finish` leaves that placeholder (which numpy refuses) in
/// staging, where the store removes it.
///
/// # Examples
///
/// ```
/// use the_store::NpyWriter;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let mut writer = NpyWriter::<u16>::create(dir.path(), "pairs.npy", &[2])?;
/// writer.write(&[1, 2, 3])?;
/// assert_eq!(writer.rows(), None, "half a row is pending");
/// writer.write(&[4])?;
/// assert_eq!(writer.rows(), Some(2));
/// let entry = writer.finish()?;
/// assert_eq!(entry.blake3, the_store::Key::from(blake3::hash(&std::fs::read(dir.path().join("pairs.npy"))?)));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct NpyWriter<T: NpyDtype> {
  /// The open file, positioned after the placeholder header and the data written so far.
  file: BufWriter<File>,
  /// Absolute path of the file, for error messages.
  path: PathBuf,
  /// The path relative to the artifact directory, `/`-separated, as the entry records it.
  relative: String,
  /// Every dimension after the leading one.
  row_shape: Vec<u64>,
  /// Elements per row: the product of `row_shape`, 1 for a one-dimensional array; never zero.
  row_len: u64,
  /// Elements written so far.
  elements: u64,
  /// Hashes the body as it is written; the final header is merged in at `finish`.
  hasher: HeaderLastHasher,
  /// The element type, carried at the type level only.
  element: PhantomData<T>,
}

impl<T: NpyDtype> NpyWriter<T> {
  /// Creates `dir/relative` (and its parent directories). `row_shape` is every dimension after the first; it may be
  /// empty for a one-dimensional array but may not contain a zero.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory the artifact's files live in: normally the staging directory a producer was given.
  /// * `relative` - the file's path inside `dir`, as the manifest will list it.
  /// * `row_shape` - the shape of one row (every dimension but the leading one, which is counted as rows arrive).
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
  /// # Arguments
  ///
  /// * `dir` - the directory the artifact's files live in.
  /// * `relative` - the file's path inside `dir`.
  /// * `shape` - the full shape, leading dimension first; its product must equal `data.len()`.
  /// * `data` - the elements in C order.
  ///
  /// # Errors
  ///
  /// As [`NpyWriter::create`], [`NpyWriter::write`] and [`NpyWriter::finish`], plus [`StoreError::Npy`] if `shape` is
  /// zero-dimensional or does not hold `data.len()` elements.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let entry = the_store::NpyWriter::write_array(dir.path(), "grid.npy", &[2, 2], &[1_i32, 2, 3, 4])?;
  /// assert_eq!(the_store::Npy::open(dir.path().join(&entry.path))?.shape(), [2, 2]);
  /// assert!(the_store::NpyWriter::write_array(dir.path(), "bad.npy", &[3, 2], &[1_i32; 5]).is_err());
  /// # Ok(())
  /// # }
  /// ```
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
  /// A call of 256 KiB or more hashes on other cores while the bytes are written; smaller ones hash, then write.
  ///
  /// # Arguments
  ///
  /// * `data` - the next elements, any number of them.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the write fails.
  pub fn write(&mut self, data: &[T]) -> Result<(), StoreError> {
    let bytes: &[u8] = bytemuck::cast_slice(data);

    if bytes.len() >= OVERLAP_MIN {
      let (hasher, file) = (&mut self.hasher, &mut self.file);
      let ((), written) = rayon::join(|| hasher.update(bytes), || file.write_all(bytes));
      written.map_err(io(&self.path))?;
    } else {
      self.hasher.update(bytes);
      self.file.write_all(bytes).map_err(io(&self.path))?;
    }

    self.elements += data.len() as u64;

    Ok(())
  }

  /// Rows written so far, or `None` while a row is only partly written.
  #[must_use]
  pub fn rows(&self) -> Option<u64> {
    self
      .elements
      .is_multiple_of(self.row_len)
      .then(|| self.elements / self.row_len)
  }

  /// Writes the header with the final shape and returns the file's entry, hashed while it was written.
  ///
  /// The file is flushed to the operating system, not synced; the store syncs it when it publishes.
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
  /// The header text: from just after the preamble to the start of the data.
  text: &'a [u8],
  /// Index of the next unread byte in `text`.
  at: usize,
}

/// One value in the header dictionary.
enum Literal {
  /// A quoted string: the `descr`.
  Text(String),
  /// `True` or `False`: `fortran_order`.
  Flag(bool),
  /// A tuple of non-negative integers: `shape`.
  Tuple(Vec<u64>),
}

impl HeaderParser<'_> {
  /// Moves past ASCII whitespace.
  fn skip_space(&mut self) {
    while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
      self.at += 1;
    }
  }

  /// Skips whitespace, then consumes `byte` if it is next; whether it was.
  ///
  /// # Arguments
  ///
  /// * `byte` - the punctuation expected: `{`, `}`, `:`, `,`, `(` or `)`.
  fn eat(&mut self, byte: u8) -> bool {
    self.skip_space();

    if self.text.get(self.at) == Some(&byte) {
      self.at += 1;
      true
    } else {
      false
    }
  }

  /// A single- or double-quoted string, without escapes (numpy writes none); `None` if there is none or it is not
  /// UTF-8.
  fn string(&mut self) -> Option<String> {
    self.skip_space();

    let quote = *self.text.get(self.at).filter(|&&q| q == b'\'' || q == b'"')?;
    let start = self.at + 1;
    let length = self.text.get(start..)?.iter().position(|&b| b == quote)?;
    self.at = start + length + 1;

    String::from_utf8(self.text[start..start + length].to_vec()).ok()
  }

  /// The next value: a string, a tuple of integers or a boolean; `None` for anything else.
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
  ///
  /// A repeated key keeps its last value, as Python's own parser would.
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
///
/// Opens files this crate wrote and files numpy wrote (versions 1.0 to 3.0, little-endian, of a supported dtype).
#[derive(Debug)]
pub struct Npy {
  /// The whole file, mapped.
  map: Mapped,
  /// The file's path, for error messages.
  path: PathBuf,
  /// The element type.
  dtype: Dtype,
  /// The shape, leading dimension first; empty for a zero-dimensional array.
  shape: Vec<u64>,
  /// Offset of the first data byte in the file.
  data_start: usize,
}

impl Npy {
  // Soundness contract: the mapped bytes back a live `&[u8]`, so nothing may truncate or rewrite the file while this
  // value lives. Store files meet it by construction (written once in staging, renamed into place, removed only by
  // rename or unlink); prefer `Artifact::npy`, and use this directly only on such a file or on one's own staging.
  /// Maps and validates an NPY file that nothing rewrites or truncates while it is mapped (a store file).
  ///
  /// # Arguments
  ///
  /// * `path` - a file in the store (prefer [`Artifact::npy`](crate::Artifact::npy)) or in one's own staging.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or mapped, and [`StoreError::Npy`] if it is not a well-formed NPY
  /// file of a supported dtype.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("not.npy"), b"PK\x03\x04")?;
  /// assert!(matches!(the_store::Npy::open(dir.path().join("not.npy")), Err(the_store::StoreError::Npy { .. })));
  /// # Ok(())
  /// # }
  /// ```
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

  /// Number of elements: the product of the shape.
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
  /// Files this crate writes start their data on a page boundary, so they are aligned for every dtype; a numpy file
  /// starts it on a multiple of 64, which is too.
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

  fn parse(text: &[u8]) -> Option<(String, bool, Vec<u64>)> {
    HeaderParser { text, at: 0 }.dictionary()
  }

  #[test]
  fn the_parser_takes_numpy_spellings_and_refuses_anything_else() {
    assert_eq!(
      parse(b"{\"descr\":\"|u1\",\"fortran_order\":False,\"shape\":(4,)}"),
      Some(("|u1".to_owned(), false, vec![4])),
      "double quotes, no spaces, a one-tuple"
    );

    assert_eq!(
      parse(b"{'shape': (1, 2, 3), 'descr': '<u2', 'fortran_order': False}"),
      Some(("<u2".to_owned(), false, vec![1, 2, 3])),
      "any key order, no trailing comma"
    );

    assert_eq!(
      parse(b"{'descr': '<u2', 'descr': '<f4', 'fortran_order': False, 'shape': (2,)}").map(|parsed| parsed.0),
      Some("<f4".to_owned()),
      "a repeated key keeps its last value"
    );

    for bad in [
      &b""[..],
      b"[]",
      b"{'descr' '<f4', 'fortran_order': False, 'shape': (1,)}",
      b"{'descr': '<f4, 'fortran_order': False, 'shape': (1,)}",
      b"{'descr': '<f4', 'fortran_order': false, 'shape': (1,)}",
      b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,}",
      b"{'descr': '<f4', 'fortran_order': False, 'shape': (-1,)}",
      b"{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999,)}",
      b"{'descr': '<f4', 'fortran_order': False, 'shape': (1 2)}",
      b"{'descr': '<f4', 'fortran_order': False}",
      b"{'descr': 4, 'fortran_order': False, 'shape': (1,)}",
      b"{'descr': '\xff', 'fortran_order': False, 'shape': (1,)}",
      b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,)",
    ] {
      assert_eq!(parse(bad), None, "{}", String::from_utf8_lossy(bad));
    }
  }

  #[test]
  fn a_header_too_long_for_one_page_is_refused() {
    assert!(header(Dtype::U8, &[u64::MAX; 100]).is_some());
    assert!(header(Dtype::U8, &[u64::MAX; 300]).is_none());
  }

  #[test]
  fn descr_spellings_map_to_one_dtype() {
    assert_eq!(Dtype::from_descr("<u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("|u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("=f4"), Some(Dtype::F32));
    assert_eq!(Dtype::from_descr(">f4"), None);
    assert_eq!(Dtype::from_descr("<c8"), None);
    assert_eq!(Dtype::from_descr(""), None);

    for dtype in Dtype::ALL {
      assert_eq!(Dtype::from_descr(dtype.descr()), Some(dtype), "{dtype:?}");

      let code: usize = dtype.descr()[2..].parse().unwrap_or_default();
      assert_eq!(dtype.size(), code, "{dtype:?}: size matches the type string");
    }
  }

  #[test]
  fn bool_converts_both_ways_and_any_nonzero_byte_is_true() {
    assert_eq!(Bool::from(false), Bool(0));
    assert_eq!(Bool::from(true), Bool(1));
    assert!(bool::from(Bool(255)));
    assert!(!bool::from(Bool(0)));
  }
}
