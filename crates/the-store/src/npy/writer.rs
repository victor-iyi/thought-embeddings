//! [`NpyWriter`]: streams an array into an NPY file and hashes it on the way.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use super::dtype::NpyDtype;
use super::header::{compact_header, header};
use super::npy_error;
use crate::error::{StoreError, io};
use crate::hashing::{HEADER_LEN, HeaderLastHasher, create_file, write_parts};
use crate::manifest::{FileEntry, normalize};

/// Streams a C-order array of `T` into an NPY file, rows of shape `row_shape` at a time.
///
/// The leading dimension is counted as rows arrive and written into the header at [`finish`](Self::finish), which
/// also returns the file's [`FileEntry`]. To write an array that is already whole in memory, use
/// [`write_array`](Self::write_array), [`write_rows`](Self::write_rows) or [`write_vec`](Self::write_vec).
///
/// The writer holds at most 1 MiB of the array at a time. The header's 4,096 bytes are left empty until `finish`, so
/// a writer dropped without it leaves a file numpy refuses, in staging, where the store removes it.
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
#[must_use = "an NPY file has no header until `finish` writes it"]
pub struct NpyWriter<T: NpyDtype> {
  /// The open file, positioned after the header's place and the data written so far.
  file: File,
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
  /// Hashes the body on its way to the file, and holds what is short of a step; the final header is merged in at
  /// `finish`.
  hasher: HeaderLastHasher,
  /// The element type, carried at the type level only.
  element: PhantomData<T>,
}

impl<T: NpyDtype> NpyWriter<T> {
  /// Elements in one row of `row_shape`, after checking that a header can describe any number of such rows.
  ///
  /// # Errors
  ///
  /// [`StoreError::Npy`] if `row_shape` holds a zero, has too many dimensions or overflows.
  fn row_len(path: &Path, row_shape: &[u64]) -> Result<u64, StoreError> {
    if row_shape.contains(&0) {
      return Err(npy_error(
        path,
        "a zero in the row shape leaves the leading dimension unknowable",
      ));
    }

    // The widest header these rows can need: if it fits, the final one fits too.
    let mut widest = vec![u64::MAX];
    widest.extend_from_slice(row_shape);
    header(T::DTYPE, &widest).ok_or_else(|| npy_error(path, "too many dimensions"))?;

    row_shape
      .iter()
      .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim))
      .ok_or_else(|| npy_error(path, "row shape overflows"))
  }

  /// Creates `dir/relative`, and any parent directories it needs, ready for rows of shape `row_shape`.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory the artifact's files live in: normally the staging directory a producer was given.
  /// * `relative` - the file's path inside `dir`, as the manifest will list it; it must pass
  ///   [`Manifest::check_path`](crate::Manifest::check_path).
  /// * `row_shape` - the shape of one row: every dimension but the leading one, which is counted as rows arrive. It
  ///   is empty for a one-dimensional array, and may not contain a zero.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a refused `relative`, [`StoreError::Npy`] if
  /// `row_shape` holds a zero, has too many dimensions or overflows, and [`StoreError::Io`] if the file cannot be
  /// created.
  pub fn create(dir: &Path, relative: &str, row_shape: &[u64]) -> Result<Self, StoreError> {
    let relative = normalize(relative)?;
    let path = dir.join(&relative);
    let row_len = Self::row_len(&path, row_shape)?;

    // The body starts after the header's place; the header itself is written last, by `finish`.
    let mut file = create_file(&path)?;
    file.seek(SeekFrom::Start(HEADER_LEN as u64)).map_err(io(&path))?;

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

  // The whole array is at hand, so nothing is streamed: the final header and the data go straight to the hasher and
  // to the file, with no buffer in between and no header to come back to. The entry is the one the streaming writer
  // gives for the same elements.
  /// Writes a whole array of known `shape` in one call.
  ///
  /// `shape` is the full shape, leading dimension first, and `data` the elements in C order. The product of `shape`
  /// must equal `data.len()`. `dir` and `relative` are as for [`NpyWriter::create`].
  ///
  /// # Errors
  ///
  /// As [`NpyWriter::create`], plus [`StoreError::Npy`] if `shape` is zero-dimensional or does not hold `data.len()`
  /// elements (no file is created then), and [`StoreError::Io`] if the file cannot be written.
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

    let relative = normalize(relative)?;
    let path = dir.join(&relative);
    let row_len = Self::row_len(&path, row_shape)?;

    if rows.checked_mul(row_len) != Some(data.len() as u64) {
      return Err(npy_error(
        &path,
        format!("shape {shape:?} does not hold {} elements", data.len()),
      ));
    }

    let header = header(T::DTYPE, shape).ok_or_else(|| npy_error(&path, "too many dimensions"))?;
    let (bytes, blake3) = write_parts(&path, &[&header, bytemuck::cast_slice(data)])?;

    Ok(FileEntry {
      path: relative,
      bytes,
      blake3,
    })
  }

  /// Writes a table of `rows.len()` rows of `W` elements in one call: an array of shape `(rows.len(), W)`.
  ///
  /// [`Npy::rows`](super::Npy::rows) reads it back as the same rows.
  ///
  /// # Errors
  ///
  /// As [`NpyWriter::write_array`]; a table of zero-width rows (`W` = 0) is refused with [`StoreError::Npy`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Npy, NpyWriter};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let spans = [[0_i64, 4], [4, 9], [9, 10]];
  /// NpyWriter::write_rows(dir.path(), "spans.npy", &spans)?;
  ///
  /// let table = Npy::open(dir.path().join("spans.npy"))?;
  /// assert_eq!(table.shape(), [3, 2]);
  /// assert_eq!(table.rows::<i64, 2>()?, spans);
  /// # Ok(())
  /// # }
  /// ```
  pub fn write_rows<const W: usize>(dir: &Path, relative: &str, rows: &[[T; W]]) -> Result<FileEntry, StoreError> {
    Self::write_array(dir, relative, &[rows.len() as u64, W as u64], rows.as_flattened())
  }

  /// Writes a one-dimensional array in one call: shape `(data.len(),)`.
  ///
  /// # Errors
  ///
  /// As [`NpyWriter::write_array`].
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// the_store::NpyWriter::write_vec(dir.path(), "onsets.npy", &[0.5_f64, 1.25, 4.0])?;
  /// assert_eq!(the_store::Npy::open(dir.path().join("onsets.npy"))?.shape(), [3]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn write_vec(dir: &Path, relative: &str, data: &[T]) -> Result<FileEntry, StoreError> {
    Self::write_array(dir, relative, &[data.len() as u64], data)
  }

  /// Appends elements in C order. They need not be whole rows until [`finish`](Self::finish).
  ///
  /// Call it with pieces of any size. Whole 1 MiB steps are hashed on every core while they are written to the
  /// file; what is short of a step is copied once and waits for the rest of its step.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the write fails. The writer is then of no more use: every later call fails too.
  pub fn write(&mut self, data: &[T]) -> Result<(), StoreError> {
    self
      .hasher
      .update_through(bytemuck::cast_slice(data), &mut self.file)
      .map_err(io(&self.path))?;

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
  /// [`StoreError::Npy`] if the elements written do not make whole rows, and [`StoreError::Io`] if the last of the
  /// data or the header cannot be written.
  pub fn finish(mut self) -> Result<FileEntry, StoreError> {
    let Some(rows) = self.rows() else {
      return Err(npy_error(&self.path, "the elements written do not make whole rows"));
    };

    let mut shape = vec![rows];
    shape.extend_from_slice(&self.row_shape);

    let header = header(T::DTYPE, &shape).ok_or_else(|| npy_error(&self.path, "too many dimensions"))?;
    let blake3 = self.hasher.finish(&header, &mut self.file).map_err(io(&self.path))?;
    self.file.seek(SeekFrom::Start(0)).map_err(io(&self.path))?;
    self.file.write_all(&header).map_err(io(&self.path))?;

    Ok(FileEntry {
      path: self.relative,
      bytes: HEADER_LEN as u64 + self.elements * T::DTYPE.size() as u64,
      blake3,
    })
  }
}

/// A whole array as the bytes of an NPY file, with a header padded to a multiple of 64 bytes as numpy writes it.
///
/// Use it for a small array that travels inside a larger artifact, where the 4,096-byte header of [`NpyWriter`]
/// would dwarf the data. Use [`NpyWriter`] for a file of its own, or one too big to hold in memory twice: its
/// header is fixed so the store can hash the file without a second pass.
///
/// # Errors
///
/// [`StoreError::Npy`] if `shape` is empty, does not hold `data.len()` elements, or has too many dimensions for a
/// header.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bytes = the_store::npy_bytes(&[2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// assert_eq!(bytes.len(), 128 + 48, "a 128-byte header, then six f64");
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("small.npy"), &bytes)?;
///
/// let npy = the_store::Npy::open(dir.path().join("small.npy"))?;
/// assert_eq!(npy.shape(), [2, 3]);
/// assert_eq!(npy.as_slice::<f64>()?, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// # Ok(())
/// # }
/// ```
pub fn npy_bytes<T: NpyDtype>(shape: &[u64], data: &[T]) -> Result<Vec<u8>, StoreError> {
  // There is no file: the error names the array instead.
  let place = Path::new("<in memory>");

  if shape.is_empty() {
    return Err(npy_error(place, "a zero-dimensional array is not supported"));
  }

  let held = shape.iter().try_fold(1_u64, |acc, &dim| acc.checked_mul(dim));

  if held != Some(data.len() as u64) {
    return Err(npy_error(
      place,
      format!("shape {shape:?} does not hold {} elements", data.len()),
    ));
  }

  let mut bytes = compact_header(T::DTYPE, shape).ok_or_else(|| npy_error(place, "too many dimensions"))?;
  bytes.extend_from_slice(bytemuck::cast_slice(data));

  Ok(bytes)
}
