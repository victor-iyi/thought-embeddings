//! Rust values as plain Python objects: serde records as `dict`/`list` trees, and values as Python spells them.
//!
//! The Rust crates already define the shape of every record they return (a source index, a fetch summary, a MAT
//! schema), so the bindings serialise it with serde and hand Python the tree, rather than mirroring each struct as a
//! class that would have to be kept in step. [`plain`] builds the Python objects straight from the serde calls.

mod compound;
mod error;
mod key;
mod serializer;
mod value;

use pyo3::prelude::*;
use serde::Serialize;

pub(crate) use value::{quoted, repr, to_python};

use serializer::ToPython;

/// `value` as `None`, `bool`, `int`, `float`, `str`, `list` and `dict` objects, built as it serialises.
///
/// Keys of every `dict` come sorted, a repeated key keeps its last value, and a number that is not finite is `None`.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if the value cannot be serialised; any `PyErr` Python raises
/// while building an object (in practice only `MemoryError`) comes back as it is.
pub(crate) fn plain<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
  value.serialize(ToPython { py }).map_err(PyErr::from)
}
