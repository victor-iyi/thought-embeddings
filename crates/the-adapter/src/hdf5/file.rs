//! The open file, [`Hdf5File`], and reading its superblock.
//!
//! Its other methods are in the files beside this one, grouped by what they read.

use std::io::{Read, Seek};

use super::error::{Hdf5Error, Result};
use super::heap::Heaps;
use super::io::{Cursor, Reader};
use super::scratch::Scratch;

/// The superblock signature.
const SIGNATURE: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

/// An open HDF5 file read through a bounded metadata cache.
///
/// Start at [`Hdf5File::root`]: [`Hdf5File::object`] reads the object at an address, [`Hdf5File::members`] and
/// [`Hdf5File::child`] list and search a group, and [`Hdf5File::read`] decodes a dataset. The module's example walks
/// a file this way.
pub struct Hdf5File<R> {
  /// The source.
  pub(super) reader: Reader<R>,
  /// The absolute offset every address is relative to (the superblock's base address).
  pub(super) base: u64,
  /// Bytes per address.
  pub(super) offsets: u8,
  /// Bytes per length.
  pub(super) lengths: u8,
  /// The root group's object header (relative address).
  root: u64,
  /// The global heap collections read last, kept decoded.
  pub(super) heaps: Heaps,
  /// Reused across reads, so a parse allocates its working buffers once.
  pub(super) scratch: Scratch,
  /// Object headers read so far: tests hold a parse to one read per object with it.
  #[cfg(test)]
  pub(crate) headers: u64,
}

/// The absolute file offset of relative address `address` in a file whose base is `base`.
///
/// An offset that overflows is a [`Hdf5Error::Malformed`] at `at`.
pub(super) fn absolute(base: u64, address: u64, at: u64) -> Result<u64> {
  base
    .checked_add(address)
    .ok_or_else(|| Hdf5Error::malformed(at, format!("address {address} overflows")))
}

impl<R: Read + Seek> Hdf5File<R> {
  /// Opens an HDF5 file: finds its superblock (at 0, 512, 1024, ...) and reads it.
  ///
  /// Only what the parse needs is read, as [`Hdf5File::open_with`] with `in_order = false` reads it.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::NotHdf5`] if no superblock signature is found, [`Hdf5Error::Unsupported`] for a superblock version
  /// other than 0 or 1, [`Hdf5Error::Io`] or [`Hdf5Error::Malformed`] if it cannot be read.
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
  /// let bytes = write_mat73(&[("v", &Value::Empty)], WriteOptions::default())?;
  /// let len = bytes.len() as u64;
  ///
  /// let file = Hdf5File::open(Cursor::new(bytes))?;
  /// assert_eq!(file.len(), len);
  /// assert_eq!(file.address_size(), 8);
  /// assert_eq!(file.user_block_len(), 512, "MATLAB's text header sits before the superblock");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn open(source: R) -> Result<Self> {
    Self::open_with(source, false)
  }

  /// Opens an HDF5 file as [`Hdf5File::open`] does, choosing whether the source is read in order.
  ///
  /// # Arguments
  ///
  /// * `in_order` - Whether every read past the bytes read so far first reads the gap before it, so a source that
  ///   fingerprints its bytes while they are read in order (the engine's hashing [`crate::Source`]) has seen every
  ///   byte up to the last one the parse reached. Pass `false` when nothing fingerprints the source: the parse then
  ///   reads only what it needs, about half what an in-order parse reads. The values read are the same either way.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::open`].
  ///
  /// # Examples
  ///
  /// The values read are the same either way; the order of the reads is not:
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Data, Numeric, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let value = Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0, 2.0, 3.0])));
  /// let bytes = write_mat73(&[("v", &value)], WriteOptions::default())?;
  ///
  /// let mut read = |in_order: bool| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  ///   // `true` for a source that fingerprints its bytes as they pass; `false` for any other.
  ///   let mut file = Hdf5File::open_with(Cursor::new(&bytes), in_order)?;
  ///   let root = file.object(file.root())?;
  ///   let v = file.child(root.as_group().expect("the root is a group"), "v")?.expect("the file holds it");
  ///   let v = file.object(v)?;
  ///
  ///   Ok(file.read(v.as_dataset().expect("a matrix is a dataset"))?)
  /// };
  ///
  /// assert_eq!(read(true)?, read(false)?);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn open_with(source: R, in_order: bool) -> Result<Self> {
    let mut reader = Reader::new(source, in_order)?;
    let mut at = 0;

    let found = loop {
      if at + 8 > reader.len() {
        return Err(Hdf5Error::NotHdf5 { searched: reader.len() });
      }

      if reader.array::<8>(at)? == SIGNATURE {
        break at;
      }

      at = if at == 0 { 512 } else { at * 2 };
    };

    let head = reader.bytes_ref(found, 24.min(reader.len() - found))?;
    let mut c = Cursor::new(head, found);
    c.skip(8)?;

    let version = c.u8()?;

    if version > 1 {
      return Err(Hdf5Error::unsupported(found, format!("superblock version {version}")));
    }

    c.skip(4)?;

    let (offsets, lengths) = (c.u8()?, c.u8()?);

    if !(2..=8).contains(&offsets) || !(2..=8).contains(&lengths) {
      return Err(Hdf5Error::unsupported(
        found,
        format!("{offsets}-byte addresses, {lengths}-byte lengths"),
      ));
    }

    // Group K values and consistency flags, then (version 1 only) the indexed-storage K and padding.
    let fixed = 24 + if version == 1 { 4 } else { 0 };
    let rest = 4 * u64::from(offsets) + u64::from(offsets) + u64::from(offsets) + 24;
    let body = reader.bytes_ref(found + fixed, rest)?;
    let mut c = Cursor::new(body, found + fixed);
    let base = c.uint(offsets)?;
    let _free_space = c.uint(offsets)?;
    let _end_of_file = c.uint(offsets)?;
    let _driver = c.uint(offsets)?;
    let _root_name = c.uint(offsets)?;
    let root = c.uint(offsets)?;

    Ok(Self {
      reader,
      base,
      offsets,
      lengths,
      root,
      heaps: Heaps::default(),
      scratch: Scratch::default(),
      #[cfg(test)]
      headers: 0,
    })
  }

  /// The root group's address.
  #[must_use]
  pub fn root(&self) -> u64 {
    self.root
  }

  /// The file's length in bytes.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.reader.len()
  }

  /// Whether the file is empty (it never is: an empty file has no superblock).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.reader.len() == 0
  }

  /// Bytes per address: the size of one object reference.
  #[must_use]
  pub fn address_size(&self) -> u8 {
    self.offsets
  }

  /// How many bytes come before the superblock: the user block, where MATLAB writes its text header.
  #[must_use]
  pub fn user_block_len(&self) -> u64 {
    self.base.min(self.reader.len())
  }

  /// The whole user block, however long the file says it is.
  ///
  /// To read a header of known size from its start, ask [`Hdf5File::user_block_prefix`] for those bytes only.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Io`] if it cannot be read.
  pub fn user_block(&mut self) -> Result<Vec<u8>> {
    self.user_block_prefix(u64::MAX)
  }

  /// The first `len` bytes of the user block, or all of it if it is shorter.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Io`] if they cannot be read.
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
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &Value::Empty)], WriteOptions::default())?))?;
  ///
  /// assert_eq!(file.user_block_prefix(19)?, b"MATLAB 7.3 MAT-file");
  /// assert_eq!(file.user_block_prefix(u64::MAX)?.len(), 512, "never more than the block holds");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn user_block_prefix(&mut self, len: u64) -> Result<Vec<u8>> {
    let len = len.min(self.user_block_len());

    self.reader.bytes(0, len)
  }

  /// The absolute file offset of relative address `address`, or a [`Hdf5Error::Malformed`] if it overflows.
  pub(super) fn absolute(&self, address: u64, at: u64) -> Result<u64> {
    absolute(self.base, address, at)
  }
}
