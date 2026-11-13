//! A streaming reader for MAT v5 files (MATLAB `-v5`, `-v6` and `-v7`; not `-v7.3`, which is HDF5).
//!
//! [`MatFile`] yields top-level variables one at a time; [`Variable::read`] decodes one into a [`Value`] tree, and
//! [`Variable::into_struct_array`] streams a large struct array element by element, so memory stays bounded by one
//! element. Compressed elements are inflated as they are parsed, never whole. Every error carries the byte offset and
//! the MATLAB path (such as `trials(17).channel(3).samples{2}`) it occurred at ([`Location`]).
//!
//! The reader is lossless: each value keeps the storage type it was read from ([`Numeric::storage`],
//! [`Char::storage`]), floating values compare bit for bit (a class conversion refuses a NaN whose payload would not
//! survive it), and a zero-byte `[]` ([`Value::Empty`]) stays distinct from a typed `0x0` array. Forged lengths,
//! dimensions and nesting are bounded: a length longer than its parent element is refused before it is read, nesting
//! stops at [`MAX_DEPTH`], an empty struct array at [`MAX_FIELDLESS_ELEMENTS`] elements, and a forged length inside a
//! compressed element (whose inflated size the file controls) costs at most one 64 MiB allocation before the input
//! runs out.
//!
//! A compressed variable is one zlib stream. It is inflated front to back on one thread: a zlib stream cannot be
//! split. What can run beside the inflater is the code that uses the decoded values, one struct element behind it
//! ([`ahead`](crate::ahead()) with [`StructArrayReader::positioned`]). A variable that is read to its end
//! ([`Variable::read`], or a struct array streamed to its last element) is also read to the end of its stream, which
//! is where zlib checks the stream's checksum: altered bytes are [`MatError::Corrupt`], and more than 1 MiB after
//! the matrix is [`Malformed::TrailingData`]. A variable that is skipped is not inflated, so it is not checked.
//!
//! [`census`] records what is at each path pattern, and the `testing` feature adds the `testing` module, a writer
//! for building edge-case files (the examples here use it).
//!
//! # Examples
//!
//! Streaming a struct array element by element:
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::testing::{WriteOptions, write_mat};
//! use the_adapter::mat::{Char, Dims, MatFile, Struct, Value};
//!
//! let trials = Value::Struct(Struct {
//!   dims: Dims::row(2),
//!   fields: vec!["content".into()],
//!   values: vec![Value::Char(Char::from_text("first")), Value::Char(Char::from_text("second"))],
//! });
//! let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;
//!
//! let mut file = MatFile::from_reader(Cursor::new(bytes))?;
//! let variable = file.find("trials")?.expect("the file holds it");
//! let mut texts = Vec::new();
//! for element in variable.into_struct_array()? {
//!   let element = element?;
//!   texts.push(element.get("content").and_then(Value::as_char).map(Char::text));
//! }
//! assert_eq!(texts, [Some("first".to_owned()), Some("second".to_owned())]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! On a file on disk, [`MatFile::open`] buffers the reads:
//!
//! ```no_run
//! use the_adapter::mat::MatFile;
//!
//! let mut file = MatFile::open("results.mat")?;
//! for header in file.list()? {
//!   println!("{} {:?} {}", header.name, header.class, header.dims);
//! }
//! # Ok::<(), the_adapter::mat::MatError>(())
//! ```

pub mod census;
mod error;
mod file;
mod parse;
mod stream;
mod types;
mod value;

#[cfg(feature = "testing")]
pub mod testing;

pub use census::{CELL, Census, DimsRange, PathStats};
pub use error::{Location, Malformed, MatError, Result};
pub use file::{
  FILE_BUFFER, HEADER_LEN, Header, MatFile, Position, STREAM_BUFFER, StructArrayReader, StructElement, Variable,
  VariableHeader,
};
pub use parse::{MAX_DEPTH, MAX_FIELDLESS_ELEMENTS};
pub(crate) use stream::Element;
pub use types::{ArrayClass, ArrayFlags, ByteOrder, DataType, Dims, NumericClass};
pub use value::{Cell, Char, Data, Logical, Numeric, Struct, Value, decode_utf16_le};
