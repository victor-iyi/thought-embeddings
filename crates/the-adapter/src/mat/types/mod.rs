//! The MAT v5 vocabulary: byte order, data types, array classes, flags and dimensions.
//!
//! Each type converts to and from its code in the file ([`DataType::from_code`], [`ArrayClass::from_code`],
//! [`ArrayFlags::from_byte`]) and names itself as the format or MATLAB does.
//!
//! # Examples
//!
//! ```
//! use the_adapter::mat::{ArrayClass, DataType, Dims, NumericClass};
//!
//! assert_eq!(DataType::from_code(9), Some(DataType::Double));
//! assert_eq!(ArrayClass::from_code(6), Some(ArrayClass::Numeric(NumericClass::Double)));
//! assert_eq!(Dims::new(&[2, 3]).to_string(), "2x3");
//! ```

mod class;
mod data_type;
mod dims;
mod order;

pub use class::{ArrayClass, ArrayFlags, NumericClass};
pub use data_type::DataType;
pub use dims::Dims;
pub use order::ByteOrder;
