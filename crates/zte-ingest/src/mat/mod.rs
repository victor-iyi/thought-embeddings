//! A streaming reader for MAT v5 files (MATLAB `-v5`, `-v6` and `-v7`; not `-v7.3`, which is HDF5).
//!
//! [`MatFile`] yields top-level variables one at a time; [`Variable::read`] decodes one into a [`Value`] tree, and
//! [`Variable::into_struct_array`] streams a large struct array element by element, so memory stays bounded by one
//! element. Compressed elements are inflated as they are parsed, never whole. Every error carries the byte offset and
//! the MATLAB path (such as `sentenceData(17).word(3).rawEEG{2}`) it occurred at.
//!
//! ```no_run
//! use zte_ingest::mat::MatFile;
//!
//! let mut file = MatFile::open("results.mat")?;
//! if let Some(variable) = file.find("sentenceData")? {
//!   for element in variable.into_struct_array()? {
//!     let element = element?;
//!     let _content = element.get("content");
//!   }
//! }
//! # Ok::<(), zte_ingest::mat::MatError>(())
//! ```

mod error;
mod file;
mod parse;
mod stream;
mod types;
mod value;

#[cfg(feature = "testing")]
pub mod testing;

pub use error::{Location, Malformed, MatError, Result};
pub use file::{HEADER_LEN, Header, MatFile, Position, StructArrayReader, StructElement, Variable, VariableHeader};
pub use parse::{MAX_DEPTH, MAX_FIELDLESS_ELEMENTS};
pub use types::{ArrayClass, ArrayFlags, ByteOrder, DataType, Dims, NumericClass};
pub use value::{Cell, Char, Data, Logical, Numeric, Struct, Value};
