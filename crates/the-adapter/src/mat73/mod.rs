//! A reader for MAT v7.3 files (MATLAB `-v7.3`, HDF5 underneath).
//!
//! It yields the same [`Value`] trees as the MAT v5 reader, so everything downstream of a [`Value`] reads either
//! format.
//!
//! MATLAB lays a v7.3 file out as an HDF5 file after a 512-byte text header: each variable is a root member whose
//! `MATLAB_class` attribute names its class; a numeric, char or logical array is a dataset whose HDF5 shape lists
//! MATLAB's dims in reverse (so its bytes are already column-major); a cell is a dataset of object references; a
//! `1 x 1` struct is a group holding its fields, a struct array a group whose every field is a dataset of
//! references (one per element); `MATLAB_fields` gives the field order; an empty array is a dataset marked
//! `MATLAB_empty` holding its dims, and a never-assigned value is the shared `canonical empty`, read as
//! [`Value::Empty`] (the v5 reader's zero-byte `[]`). Referenced objects live in the hidden `#refs#` group.
//!
//! What a v7.3 file cannot say, [`Value`] gets by rule: each array's storage type is its class's own (a v7.3 file
//! never narrows storage), and a char's storage is `miUINT16` (HDF5 holds its UTF-16 code units as `uint16`).
//! Complex, sparse, object, function-handle and `MATLAB_object_decode` values are refused as
//! [`Mat73Error::Unsupported`].
//!
//! [`Mat73File::struct_array`] streams a struct array element by element: the field references are read once, and
//! each element's values only when it is asked for, so memory stays bounded by one element. The array is an
//! iterator, so [`ahead`](crate::ahead()) can decode the next element while the caller works on the current one.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::{Char, Dims, Struct, Value};
//! use the_adapter::mat73::Mat73File;
//! use the_adapter::mat73::testing::{WriteOptions, write_mat73};
//!
//! let trials = Value::Struct(Struct {
//!   dims: Dims::row(2),
//!   fields: vec!["content".into()],
//!   values: vec![Value::Char(Char::from_text("first")), Value::Char(Char::from_text("second"))],
//! });
//! let bytes = write_mat73(&[("trials", &trials)], WriteOptions::default())?;
//!
//! let mut file = Mat73File::open(Cursor::new(bytes))?;
//! assert_eq!(file.list()?, ["trials"]);
//! let mut array = file.struct_array("trials")?.expect("the file holds it");
//! assert_eq!(array.dims().as_slice(), &[1, 2]);
//! let mut texts = Vec::new();
//! while let Some(element) = array.next_element()? {
//!   texts.push(element.get("content").and_then(Value::as_char).map(Char::text));
//! }
//! assert_eq!(texts, [Some("first".to_owned()), Some("second".to_owned())]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`Value`]: crate::mat::Value
//! [`Value::Empty`]: crate::mat::Value::Empty

mod class;
mod error;
mod file;
mod structs;
#[cfg(feature = "testing")]
pub mod testing;
#[cfg(test)]
mod tests;
mod value;

pub use error::{Mat73Error, Result};
pub use file::Mat73File;
pub use structs::StructArray;

/// The text every v7.3 header starts with.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::Value;
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
/// use the_adapter::mat73::{MAGIC, Mat73File};
///
/// let bytes = write_mat73(&[("v", &Value::Empty)], WriteOptions::default())?;
/// assert!(bytes.starts_with(MAGIC.as_bytes()));
/// assert!(Mat73File::open(Cursor::new(bytes))?.header().starts_with(MAGIC));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const MAGIC: &str = "MATLAB 7.3 MAT-file";

/// The class MATLAB gives a value never assigned (a struct field left unset): the v5 reader's zero-byte `[]`.
///
/// Every such value in a file refers to one shared object of this class, and reads as
/// [`Value::Empty`](crate::mat::Value::Empty).
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::hdf5::Hdf5File;
/// use the_adapter::mat::{Cell, Value};
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
/// use the_adapter::mat73::{CANONICAL_EMPTY, Mat73File};
///
/// let unset = Value::Cell(Cell { dims: [1, 2].into(), items: vec![Value::Empty, Value::Empty] });
/// let bytes = write_mat73(&[("unset", &unset)], WriteOptions::default())?;
///
/// assert_eq!(Mat73File::open(Cursor::new(&bytes))?.read("unset")?, Some(unset));
///
/// // Underneath, both items are references to the same object.
/// let mut file = Hdf5File::open(Cursor::new(&bytes))?;
/// let root = file.object(file.root())?;
/// let cell = file.child(root.as_group().expect("the root is a group"), "unset")?.expect("the file holds it");
/// let cell = file.object(cell)?;
/// let items = file.read_references(cell.as_dataset().expect("a cell is a dataset"))?;
///
/// assert_eq!(items[0], items[1]);
/// assert_eq!(
///   file.object(items[0])?.attribute("MATLAB_class").and_then(|a| a.text()).as_deref(),
///   Some(CANONICAL_EMPTY)
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const CANONICAL_EMPTY: &str = "canonical empty";
