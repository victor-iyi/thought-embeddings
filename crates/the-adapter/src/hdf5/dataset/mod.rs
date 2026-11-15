//! Reading a dataset's raw data, whether compact, contiguous or chunked, into one buffer.

mod chunked;
mod inflate;
mod unfilter;

use std::io::{Read, Seek};

pub(super) use chunked::ChunkEntry;

use super::error::{Hdf5Error, Result};
use super::file::Hdf5File;
use super::io::{Cursor, to_usize};
use super::message::{Dtype, Layout};
use super::object::Dataset;
use super::scratch::KEPT_LEAVES;
use crate::mat::Element;

// A deflate bomb inside a chunk, or a forged shape, is refused before it allocates more than this.
/// The largest dataset this reader decodes, in bytes.
///
/// # Examples
///
/// ```
/// use the_adapter::hdf5::MAX_DATASET_BYTES;
///
/// // 4 GiB: half a billion doubles in one dataset.
/// assert_eq!(MAX_DATASET_BYTES / 8, 1 << 29);
/// ```
pub const MAX_DATASET_BYTES: u64 = 4 << 30;

// zlib's documented limit. A dataset's chunks cannot inflate to more than this many times their stored bytes, so a
// forged shape or chunk size is refused before a buffer of that size is made.
/// The most bytes one stored byte of a deflated chunk can inflate to.
const DEFLATE_MAX_RATIO: u64 = 1032;

impl<R: Read + Seek> Hdf5File<R> {
  /// The raw data of `dataset`, decompressed, in HDF5 order (slowest dimension first), little-endian.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if a chunk does not inflate to its size, the data does not fill the dataset exactly,
  /// or it exceeds [`MAX_DATASET_BYTES`]; [`Hdf5Error::Unsupported`] for data never written (a fill value) or a
  /// variable-length dataset; [`Hdf5Error::Io`] if it cannot be read.
  ///
  /// # Examples
  ///
  /// MATLAB stores an array column by column and HDF5 lists its dimensions the other way round, so the bytes of a
  /// dataset are the MATLAB array's values in MATLAB's own order:
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Data, Numeric, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// // A 2 x 3 matrix, given column by column: [1 3 5; 2 4 6].
  /// let value = Value::Numeric(Numeric::new([2, 3], Data::U16(vec![1, 2, 3, 4, 5, 6])));
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &value)], WriteOptions::default())?))?;
  /// let root = file.object(file.root())?;
  /// let v = file.child(root.as_group().expect("the root is a group"), "v")?.expect("the file holds it");
  /// let v = file.object(v)?;
  /// let dataset = v.as_dataset().expect("a matrix is a dataset");
  ///
  /// assert_eq!(dataset.space.shape, [3, 2]);
  /// assert_eq!(file.read(dataset)?, [1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0], "little-endian, as MATLAB lists them");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn read(&mut self, dataset: &Dataset) -> Result<Vec<u8>> {
    self.read_as(dataset)
  }

  /// The object addresses a dataset of object references holds, in HDF5 order.
  ///
  /// This is [`Hdf5File::read`] followed by [`Hdf5File::references`]; when a reference is 8 bytes (as in every file
  /// MATLAB writes) the addresses are decoded straight into the vector returned.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::read`], and [`Hdf5Error::Malformed`] if the dataset's elements are not object references.
  ///
  /// # Examples
  ///
  /// A MATLAB cell is a dataset of references, one per item:
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Cell, Char, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let items = vec![Value::Char(Char::from_text("a")), Value::Char(Char::from_text("b"))];
  /// let cell = Value::Cell(Cell { dims: [1, 2].into(), items });
  /// let bytes = write_mat73(&[("c", &cell)], WriteOptions::default())?;
  ///
  /// let mut file = Hdf5File::open(Cursor::new(bytes))?;
  /// let root = file.object(file.root())?;
  /// let c = file.child(root.as_group().expect("the root is a group"), "c")?.expect("the file holds it");
  /// let c = file.object(c)?;
  /// let references = file.read_references(c.as_dataset().expect("a cell is a dataset"))?;
  ///
  /// assert_eq!(references.len(), 2);
  /// assert_eq!(file.object(references[1])?.attribute("MATLAB_class").and_then(|a| a.text()).as_deref(), Some("char"));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn read_references(&mut self, dataset: &Dataset) -> Result<Vec<u64>> {
    if !matches!(dataset.dtype, Dtype::Reference { .. }) {
      return Err(Hdf5Error::malformed(
        dataset.at,
        format!("a dataset of {:?} holds no object references", dataset.dtype),
      ));
    }

    // An address as wide as a `u64` is its own little-endian bytes.
    if self.offsets == 8 && dataset.dtype.size(8) == 8 {
      return self.read_as::<u64>(dataset);
    }

    let data = self.read(dataset)?;

    self.references(&data, dataset.at)
  }

  /// The data of `dataset` as `T`s, decoded straight into the vector returned: no copy beyond inflating.
  ///
  /// The caller checks `T` is the dataset's element type; the data must be a whole number of `T`s.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::read`], and [`Hdf5Error::Malformed`] if the data is not a whole number of `T`s.
  pub(crate) fn read_as<T: Element>(&mut self, dataset: &Dataset) -> Result<Vec<T>> {
    // The list is kept empty between reads: only its room is reused.
    let mut leaves = std::mem::take(&mut self.scratch.leaves);
    let read = self.read_with(dataset, &mut leaves);

    leaves.clear();
    leaves.shrink_to(KEPT_LEAVES);
    self.scratch.leaves = leaves;

    read
  }

  /// [`Hdf5File::read_as`], with `leaves` (empty) as the room for the dataset's chunk list.
  fn read_with<T: Element>(&mut self, dataset: &Dataset, leaves: &mut Vec<ChunkEntry>) -> Result<Vec<T>> {
    let total = self.plan(dataset, leaves)?;
    let size = size_of::<T>();

    if !total.is_multiple_of(size as u64) {
      return Err(Hdf5Error::malformed(
        dataset.at,
        format!("{total} bytes are no whole number of {size}-byte values"),
      ));
    }

    let mut out = vec![T::zeroed(); to_usize(total) / size];
    self.fill(dataset, leaves, bytemuck::cast_slice_mut(&mut out))?;

    // The file's numbers are little-endian (the datatype parser refuses others).
    if cfg!(target_endian = "big") && size > 1 {
      for value in &mut out {
        *value = value.swap();
      }
    }

    Ok(out)
  }

  /// Checks `dataset` can be read and returns its size in bytes, with its chunks (for a chunked one) in `leaves`.
  fn plan(&mut self, dataset: &Dataset, leaves: &mut Vec<ChunkEntry>) -> Result<u64> {
    let at = dataset.at;

    if matches!(dataset.dtype, Dtype::VarLen { .. }) {
      return Err(Hdf5Error::unsupported(at, "a variable-length dataset"));
    }

    let esize = dataset.dtype.size(self.offsets) as u64;

    let numel = dataset
      .space
      .numel()
      .ok_or_else(|| Hdf5Error::malformed(at, "dataspace overflows"))?;

    // A dataset's bytes are bounded by what holds them: its compact bytes, its contiguous run, or its chunks' stored
    // bytes inflated as far as deflate can; a forged shape is refused before its buffer is allocated.
    if let Layout::Chunked { btree: Some(btree), .. } = &dataset.layout {
      self.chunk_leaves(*btree, dataset.space.shape.len(), leaves)?;
    }

    let bound = match &dataset.layout {
      Layout::Compact { size, .. } | Layout::Contiguous { size, .. } => *size,
      Layout::Chunked { .. } => {
        let stored: u64 = leaves.iter().map(|leaf| leaf.bytes).sum();

        stored.saturating_mul(DEFLATE_MAX_RATIO)
      }
    };

    let fits = |t: &u64| *t == 0 || *t <= bound.min(MAX_DATASET_BYTES);

    numel.checked_mul(esize).filter(fits).ok_or_else(|| {
      Hdf5Error::malformed(
        at,
        format!("{numel} elements of {esize} bytes exceed the reader's bound"),
      )
    })
  }

  /// Fills `out`, exactly the size [`Hdf5File::plan`] returned, with the data of `dataset` (chunks `leaves`).
  fn fill(&mut self, dataset: &Dataset, leaves: &[ChunkEntry], out: &mut [u8]) -> Result<()> {
    let at = dataset.at;
    let total = out.len() as u64;

    match &dataset.layout {
      Layout::Compact { at: from, .. } => out.copy_from_slice(self.reader.bytes_ref(*from, total)?),
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } if total > 0 => {
        return Err(Hdf5Error::unsupported(at, "data never written (a fill value)"));
      }
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } => {}
      Layout::Contiguous {
        address: Some(address), ..
      } => {
        let from = self.absolute(*address, at)?;
        self.reader.read_into(from, out)?;
      }
      Layout::Chunked {
        btree: Some(_),
        chunk,
        element,
      } => {
        let esize = dataset.dtype.size(self.offsets) as u64;

        if *element != esize {
          return Err(Hdf5Error::malformed(
            at,
            format!("chunks of {element}-byte elements for a {esize}-byte type"),
          ));
        }

        self.read_chunked(dataset, leaves, chunk, esize, out)?;
      }
    }

    Ok(())
  }

  /// The object addresses in `data`, the raw data of a dataset of object references (as [`Hdf5File::read`] returns it).
  ///
  /// [`Hdf5File::read_references`] does both steps.
  ///
  /// # Arguments
  ///
  /// * `data` - References back to back, each [`Hdf5File::address_size`] bytes.
  /// * `at` - The file offset an error should name: where `data` came from, or 0 when that is not known.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the data is not a whole number of references.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::Value;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &Value::Empty)], WriteOptions::default())?))?;
  ///
  /// // Two 8-byte addresses, little-endian.
  /// let data = [96_u64.to_le_bytes(), 4096_u64.to_le_bytes()].concat();
  /// assert_eq!(file.references(&data, 0)?, [96, 4096]);
  /// assert!(file.references(&data[..12], 0).is_err(), "one and a half references");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn references(&self, data: &[u8], at: u64) -> Result<Vec<u64>> {
    let size = usize::from(self.offsets);

    if !data.len().is_multiple_of(size) {
      return Err(Hdf5Error::malformed(
        at,
        format!("{} bytes are no whole number of references", data.len()),
      ));
    }

    data
      .chunks_exact(size)
      .map(|r| Cursor::new(r, at).uint(self.offsets))
      .collect()
  }
}

#[cfg(test)]
mod tests;
