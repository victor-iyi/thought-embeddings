//! A reader for the subset of HDF5 that MATLAB's `-v7.3` MAT files use, with no C library.
//!
//! MATLAB writes its v7.3 files with HDF5 1.8's default ("earliest") format: a version 0 superblock after a 512-byte
//! user block, version 1 object headers, groups as symbol tables (a version 1 B-tree of symbol nodes and a local heap
//! of names), datasets compact, contiguous or chunked (a version 1 B-tree of chunks, deflated and optionally
//! shuffled), little-endian integers and IEEE floats, object references, and attributes whose variable-length
//! strings live in the global heap. [`Hdf5File`] reads exactly that; any other well-formed structure is a typed
//! [`Hdf5Error::Unsupported`], never a guess, and every length is checked against its block and the file.
//!
//! [`crate::mat73`] builds MATLAB values on top of it.
//!
//! One file is read through one reader, on the thread that calls it. The one step that spreads over threads is
//! inflating the chunks of a large dataset. It runs on the caller's rayon pool, or, when that pool has one thread,
//! on one small pool that every reader in the process shares. What the reader returns does not depend on how many
//! threads there are.
//!
//! # Examples
//!
//! A MAT v7.3 file written in memory by the `testing` writer, read at the HDF5 level:
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::hdf5::{Hdf5File, ObjectKind};
//! use the_adapter::mat::{Data, Numeric, Value};
//! use the_adapter::mat73::testing::{WriteOptions, write_mat73};
//!
//! let value = Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0, 2.0, 3.0])));
//! let bytes = write_mat73(&[("v", &value)], WriteOptions::default())?;
//!
//! let mut file = Hdf5File::open(Cursor::new(bytes))?;
//! let root = file.object(file.root())?;
//! assert!(matches!(root.kind, ObjectKind::Group(_)));
//!
//! let group = root.as_group().expect("the root is a group");
//! let members = file.members(group)?;
//! assert_eq!(members.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["v"]);
//!
//! let v = file.object(members[0].1)?;
//! assert_eq!(v.attribute("MATLAB_class").and_then(|a| a.text()).as_deref(), Some("double"));
//!
//! let dataset = v.as_dataset().expect("v is a dataset");
//! assert_eq!(dataset.space.shape, [3, 1], "HDF5 lists MATLAB's dims in reverse");
//! assert_eq!(file.read(dataset)?.len(), 24);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod btree;
mod dataset;
mod error;
mod file;
mod group;
mod heap;
mod io;
mod message;
mod object;
mod scratch;

pub use dataset::MAX_DATASET_BYTES;
pub use error::{Hdf5Error, Result};
pub use file::Hdf5File;
pub use message::{Attribute, Dtype, Filter, Layout, Shape, Space};
pub use object::{Dataset, Group, Object, ObjectKind};
