//! Opening a MAT v7.3 file, listing its variables and reading one whole.

use std::io::{Read, Seek};

use super::MAGIC;
use super::error::{Mat73Error, Result, malformed};
use crate::Source;
use crate::hdf5::Hdf5File;
use crate::mat::Value;

/// Bytes of text a MAT header starts with; the rest of the 512-byte user block is flags and padding.
const HEADER_TEXT: u64 = 116;

/// An open MAT v7.3 file.
pub struct Mat73File<R> {
  /// The HDF5 layer.
  pub(super) h5: Hdf5File<R>,
  /// The header text, trailing spaces and NULs removed.
  header: String,
  /// The root group's members, hidden ones included, by name and address: read once, when the file is opened.
  members: Vec<(String, u64)>,
  /// Values left to decode before the file is refused as forged.
  pub(super) budget: u64,
  /// The address of the shared `canonical empty` object, once one reference to it has been decoded.
  pub(super) canonical_empty: Option<u64>,
}

// References may share objects (every unset field points at one `canonical empty`), so a forged file could make a few
// objects decode as exponentially many values. Almost every value MATLAB writes is an object of its own, tens of
// bytes at least, so one value per 16 bytes of file, and no fewer than a million, refuses only forgeries.
/// The values a file of `len` bytes may decode.
fn budget(len: u64) -> u64 {
  (len / 16).max(1 << 20)
}

impl<R: Read + Seek> Mat73File<R> {
  /// Opens a MAT v7.3 file, checks its header and reads the list of its variables.
  ///
  /// # Errors
  ///
  /// [`Mat73Error::Hdf5`] if it is not a readable HDF5 file, [`Mat73Error::NotMat73`] if its header does not start
  /// with [`MAGIC`], [`Mat73Error::Malformed`] if its root is not a group.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::{Data, Numeric, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  /// use the_adapter::mat73::{Mat73Error, Mat73File};
  ///
  /// let rate = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![500.0])));
  /// let bytes = write_mat73(&[("rate", &rate)], WriteOptions::default())?;
  /// let len = bytes.len() as u64;
  ///
  /// let mut file = Mat73File::open(Cursor::new(bytes))?;
  /// assert!(file.header().starts_with("MATLAB 7.3 MAT-file"));
  /// assert_eq!(file.len(), len);
  /// assert_eq!(file.list()?, ["rate"]);
  /// assert_eq!(file.read("rate")?, Some(rate));
  /// assert_eq!(file.read("missing")?, None);
  ///
  /// // Any other file is refused when it is opened, not when it is read.
  /// let not_hdf5 = Mat73File::open(Cursor::new(vec![0_u8; 1024]));
  /// assert!(matches!(not_hdf5, Err(Mat73Error::Hdf5(_))));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn open(source: R) -> Result<Self> {
    Self::open_with(source, false)
  }

  /// Opens a MAT v7.3 file as [`Mat73File::open`] does, choosing whether the source is read in order.
  ///
  /// # Arguments
  ///
  /// * `in_order` - As for [`Hdf5File::open_with`]: `true` when the source fingerprints the bytes it reads in order
  ///   (pass [`crate::Source::is_hashing`], or open the source with [`Mat73File::from_source`]), `false` to read only
  ///   what the parse needs. The values are the same.
  ///
  /// # Errors
  ///
  /// As [`Mat73File::open`].
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::{Char, Value};
  /// use the_adapter::mat73::Mat73File;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let text = Value::Char(Char::from_text("the same either way"));
  /// let bytes = write_mat73(&[("text", &text)], WriteOptions::default())?;
  ///
  /// // Nothing fingerprints a `Cursor`, so `false` is the right choice here; `true` only costs more reads.
  /// let in_order = Mat73File::open_with(Cursor::new(&bytes), true)?.read("text")?;
  /// let as_needed = Mat73File::open_with(Cursor::new(&bytes), false)?.read("text")?;
  ///
  /// assert_eq!(in_order, as_needed);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn open_with(source: R, in_order: bool) -> Result<Self> {
    let mut h5 = Hdf5File::open_with(source, in_order)?;
    let text = h5.user_block_prefix(HEADER_TEXT)?;
    let header = String::from_utf8_lossy(&text).trim_end_matches(['\0', ' ']).to_owned();

    if !header.starts_with(MAGIC) {
      return Err(Mat73Error::NotMat73 {
        header: header.chars().take(40).collect(),
      });
    }

    let root = h5.object(h5.root())?;

    let Some(group) = root.as_group() else {
      return Err(malformed("the root is not a group"));
    };

    let members = h5.members(group)?;
    let budget = budget(h5.len());

    Ok(Self {
      h5,
      header,
      members,
      budget,
      canonical_empty: None,
    })
  }

  /// The file's length in bytes.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.h5.len()
  }

  /// Whether the file is empty (it never is: an empty file has no header).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.h5.is_empty()
  }

  /// The header text (platform, creation date).
  #[must_use]
  pub fn header(&self) -> &str {
    &self.header
  }

  /// The names of the variables, in name order.
  ///
  /// The root group's members, without MATLAB's hidden `#refs#` and `#subsystem#`.
  ///
  /// The names were read when the file was opened: this reads nothing and copies nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::{Cell, Value};
  /// use the_adapter::mat73::Mat73File;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// // A cell's items live in the hidden `#refs#` group, which is no variable.
  /// let cell = Value::Cell(Cell { dims: [1, 1].into(), items: vec![Value::Empty] });
  /// let bytes = write_mat73(&[("b", &cell), ("a", &Value::Empty)], WriteOptions::default())?;
  /// let file = Mat73File::open(Cursor::new(bytes))?;
  ///
  /// assert_eq!(file.variables().collect::<Vec<_>>(), ["a", "b"]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn variables(&self) -> impl Iterator<Item = &str> {
    self
      .members
      .iter()
      .map(|(name, _)| name.as_str())
      .filter(|name| !name.starts_with('#'))
  }

  /// The names [`Mat73File::variables`] yields, as owned strings.
  ///
  /// # Errors
  ///
  /// None: the names are read when the file is opened.
  pub fn list(&self) -> Result<Vec<String>> {
    Ok(self.variables().map(str::to_owned).collect())
  }

  /// The address of variable `name`, if the file has it.
  pub(super) fn variable(&self, name: &str) -> Option<u64> {
    self.members.iter().find(|(n, _)| n == name).map(|&(_, a)| a)
  }

  /// Reads variable `name` whole, or `None` if the file has no such variable.
  ///
  /// To read a long struct array without holding all of it, stream it with [`Mat73File::struct_array`].
  ///
  /// # Errors
  ///
  /// [`Mat73Error::Unsupported`] for a value this reader does not decode and [`Mat73Error::Malformed`] for one whose
  /// objects do not hold together, each naming the value by its MATLAB path; [`Mat73Error::Hdf5`] if an object
  /// cannot be read.
  pub fn read(&mut self, name: &str) -> Result<Option<Value>> {
    let Some(address) = self.variable(name) else {
      return Ok(None);
    };

    self.value(address, 0).map(Some).map_err(|e| e.within(name))
  }
}

impl<'a> Mat73File<&'a mut Source> {
  /// Opens the file behind a unit's [`Source`], reading it the way the source needs.
  ///
  /// A source that fingerprints its bytes as they are read ([`Source::is_hashing`]) is read in order, so the
  /// fingerprint follows the parse; any other source is read only where the parse needs it. This is
  /// [`Mat73File::open_with`] with that choice made, so an adapter cannot get it wrong.
  ///
  /// # Errors
  ///
  /// As [`Mat73File::open`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::Source;
  /// use the_adapter::mat::{Data, Numeric, Value};
  /// use the_adapter::mat73::Mat73File;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let dir = tempfile::tempdir()?;
  /// let path = dir.path().join("results.mat");
  /// let rate = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![500.0])));
  /// std::fs::write(&path, write_mat73(&[("rate", &rate)], WriteOptions::default())?)?;
  ///
  /// let mut source = Source::plain(&path)?;
  /// let mut file = Mat73File::from_source(&mut source)?;
  ///
  /// assert_eq!(file.read("rate")?, Some(rate));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn from_source(source: &'a mut Source) -> Result<Self> {
    let in_order = source.is_hashing();

    Self::open_with(source, in_order)
  }
}
