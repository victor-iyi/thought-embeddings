//! The object-header messages a MATLAB v7.3 file uses.
//!
//! Dataspace, datatype, data layout, filter pipeline and attribute.
//!
//! Each parser reads one message's body; anything well formed that it does not decode is a
//! [`Hdf5Error::Unsupported`], never a guess.
//!
//! [`Hdf5Error::Unsupported`]: crate::hdf5::Hdf5Error::Unsupported

mod attribute;
mod dtype;
mod filters;
mod layout;
mod space;

pub use attribute::Attribute;
pub use dtype::Dtype;
pub use filters::Filter;
pub use layout::Layout;
pub use space::{Shape, Space};

pub(crate) use attribute::attribute;
pub(crate) use dtype::dtype;
pub(crate) use filters::filters;
pub(crate) use layout::layout;
pub(crate) use space::space;
