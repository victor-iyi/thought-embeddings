//! [`Npy`]: a memory-mapped NPY file, validated when it is opened.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use super::dtype::{Dtype, NpyDtype};
use super::header::HeaderParser;
use super::{MAGIC, PREAMBLE_V1, PREAMBLE_V2, npy_error};
use crate::error::StoreError;
use crate::mmap::Mapped;

/// A memory-mapped NPY array, validated on open: magic, version, dtype, C order, and a size that matches the shape.
///
/// Opens files this crate wrote and files numpy wrote (versions 1.0 to 3.0, little-endian, of a supported dtype).
/// Nothing is copied: [`Npy::as_slice`] and [`Npy::rows`] hand out the mapped bytes as typed elements. Get one from
/// [`Artifact::npy`](crate::Artifact::npy).
///
/// # Examples
///
/// ```
/// use the_store::{Dtype, Npy, NpyWriter};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let mut writer = NpyWriter::<f32>::create(dir.path(), "samples/eeg.npy", &[3])?;
/// writer.write(&[1.0, 2.0, 3.0])?;
/// writer.write(&[4.0, 5.0, 6.0])?;
/// writer.finish()?;
///
/// let array = Npy::open(dir.path().join("samples/eeg.npy"))?;
/// assert_eq!((array.dtype(), array.shape(), array.len()), (Dtype::F32, &[2_u64, 3][..], 6));
/// assert_eq!(array.data().len(), 6 * 4, "the raw bytes, without the header");
///
/// // The same mapped bytes as elements, and as rows of three.
/// assert_eq!(array.as_slice::<f32>()?, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// assert_eq!(array.rows::<f32, 3>()?, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
/// # Ok(())
/// # }
/// ```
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
  /// For a file in the store, prefer [`Artifact::npy`](crate::Artifact::npy). Use this directly on a file in one's
  /// own staging, or on any file that is written once and never changed.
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
      2 | 3 if bytes.len() >= PREAMBLE_V2 => {
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);

        (
          usize::try_from(len).map_err(|_| npy_error(path, "header too long"))?,
          PREAMBLE_V2,
        )
      }
      // The version is one this reader knows; the file ends before its header length does.
      2 | 3 => return Err(npy_error(path, "truncated header")),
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

  /// Where the data starts in the file, in bytes: the length of the NPY header before it.
  ///
  /// A caller that reads the data through a file handle of its own (in ranges, on several threads) seeks here.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Npy, NpyWriter};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// NpyWriter::<f32>::write_vec(dir.path(), "samples.npy", &[1.0, 2.0])?;
  ///
  /// let path = dir.path().join("samples.npy");
  /// let npy = Npy::open(&path)?;
  /// let file = std::fs::read(&path)?;
  ///
  /// assert_eq!(&file[usize::try_from(npy.data_start())?..], npy.data());
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn data_start(&self) -> u64 {
    self.data_start as u64
  }

  /// The elements as `T`, without a copy. Fails if `T` is not the file's dtype or the data is misaligned for it.
  ///
  /// Files this crate writes start their data 4,096 bytes into the map, so they are aligned for every dtype; a numpy
  /// file starts it on a multiple of 64, which is too.
  ///
  /// # Errors
  ///
  /// [`StoreError::Npy`] if `T` is not the file's dtype or the data is misaligned for it.
  ///
  /// # Examples
  ///
  /// The element type is checked, never assumed:
  ///
  /// ```
  /// use the_store::{Npy, NpyWriter, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// NpyWriter::write_vec(dir.path(), "counts.npy", &[3_u32, 1, 2])?;
  ///
  /// let counts = Npy::open(dir.path().join("counts.npy"))?;
  /// assert_eq!(counts.as_slice::<u32>()?, [3, 1, 2]);
  /// assert!(matches!(counts.as_slice::<f32>(), Err(StoreError::Npy { .. })), "the same width is not the same type");
  /// # Ok(())
  /// # }
  /// ```
  pub fn as_slice<T: NpyDtype>(&self) -> Result<&[T], StoreError> {
    if T::DTYPE != self.dtype {
      return Err(npy_error(
        &self.path,
        format!("holds {}, not {}", self.dtype.descr(), T::DTYPE.descr()),
      ));
    }

    bytemuck::try_cast_slice(self.data()).map_err(|error| npy_error(&self.path, format!("{error:?}")))
  }

  /// The array as rows of `W` elements of `T`, without a copy: a table of shape `(n, W)`, or `(n,)` when `W` is 1.
  ///
  /// `W` = 0 does not compile, since a row holds at least one element:
  ///
  /// ```compile_fail
  /// # fn main() -> Result<(), the_store::StoreError> {
  /// the_store::Npy::open("table.npy")?.rows::<u8, 0>()?;
  /// # Ok(())
  /// # }
  /// ```
  ///
  /// # Errors
  ///
  /// [`StoreError::Npy`] if the shape is not `(n, W)` (the message names both shapes), and as
  /// [`Npy::as_slice`] if `T` is not the file's dtype.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Npy, NpyWriter, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// NpyWriter::write_rows(dir.path(), "spans.npy", &[[0_i64, 4], [4, 9]])?;
  ///
  /// let spans = Npy::open(dir.path().join("spans.npy"))?;
  /// assert_eq!(spans.rows::<i64, 2>()?, [[0, 4], [4, 9]]);
  /// assert!(matches!(spans.rows::<i64, 4>(), Err(StoreError::Npy { .. })), "four values are not rows of four");
  /// # Ok(())
  /// # }
  /// ```
  pub fn rows<T: NpyDtype, const W: usize>(&self) -> Result<&[[T; W]], StoreError> {
    const { assert!(W > 0, "a row holds at least one element") };

    let fits = match *self.shape.as_slice() {
      [_, width] => width == W as u64,
      [_] => W == 1,
      _ => false,
    };

    if !fits {
      return Err(npy_error(
        &self.path,
        format!("shape {:?} is not rows of {W} elements, (n, {W})", self.shape),
      ));
    }

    Ok(self.as_slice::<T>()?.as_chunks::<W>().0)
  }

  /// Checks once that the array is `(n, W)` rows of `T` and keeps that in the type, so [`NpyTable::rows`] cannot
  /// fail.
  ///
  /// # Errors
  ///
  /// As [`Npy::rows`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Npy, NpyTable, NpyWriter};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// NpyWriter::write_rows(dir.path(), "units.npy", &[[7_u32, 0, 2], [7, 2, 5]])?;
  ///
  /// let units: NpyTable<u32, 3> = Npy::open(dir.path().join("units.npy"))?.into_table()?;
  /// assert_eq!(units.len(), 2);
  /// assert_eq!(units.rows()[1], [7, 2, 5]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn into_table<T: NpyDtype, const W: usize>(self) -> Result<NpyTable<T, W>, StoreError> {
    self.rows::<T, W>()?;

    Ok(NpyTable {
      npy: self,
      element: PhantomData,
    })
  }
}

/// A mapped NPY table known to be `(n, W)` rows of `T` (or `(n,)` when `W` is 1).
///
/// [`Npy::into_table`] makes one, checking the shape and the element type once. Keep one in a struct instead of an
/// [`Npy`] when every read wants the rows: [`NpyTable::rows`] returns them without a `Result`.
///
/// # Examples
///
/// ```
/// use the_store::{Npy, NpyTable, NpyWriter};
///
/// /// The words of a text: where each starts and ends.
/// struct Words {
///   spans: NpyTable<i64, 2>,
/// }
///
/// impl Words {
///   fn longest(&self) -> i64 {
///     self.spans.rows().iter().map(|[start, end]| end - start).max().unwrap_or(0)
///   }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// NpyWriter::write_rows(dir.path(), "spans.npy", &[[0_i64, 4], [4, 9], [9, 10]])?;
///
/// let words = Words { spans: Npy::open(dir.path().join("spans.npy"))?.into_table()? };
/// assert_eq!(words.longest(), 5);
/// # Ok(())
/// # }
/// ```
pub struct NpyTable<T: NpyDtype, const W: usize> {
  /// The mapped file, already checked to hold rows of `W` elements of `T`.
  npy: Npy,
  /// The element type, carried at the type level only.
  element: PhantomData<T>,
}

impl<T: NpyDtype, const W: usize> NpyTable<T, W> {
  /// The rows, without a copy.
  #[must_use]
  pub fn rows(&self) -> &[[T; W]] {
    // Checked when the table was made, and a map neither moves nor changes: the fallback is never taken.
    self.npy.rows::<T, W>().unwrap_or(&[])
  }

  /// Number of rows.
  #[must_use]
  pub fn len(&self) -> usize {
    self.rows().len()
  }

  /// Whether the table has no rows.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.npy.is_empty()
  }

  /// The mapped file underneath, for its shape, dtype or raw bytes.
  #[must_use]
  pub fn npy(&self) -> &Npy {
    &self.npy
  }
}

impl<T: NpyDtype, const W: usize> std::fmt::Debug for NpyTable<T, W> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("NpyTable")
      .field("path", &self.npy.path)
      .field("dtype", &self.npy.dtype)
      .field("rows", &self.len())
      .field("width", &W)
      .finish()
  }
}
