//! The vectors an encoder makes, as a typed NumPy array, and what the loop is handed back.
//!
//! # Examples
//!
//! Shown in use by `tests/models/test_handles.py::test_an_encoder_gives_what_encode_gives`.

use std::convert::Infallible;

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;

use super::open::Encoded;
use crate::task::Deliver;
use crate::view::{NdArray, array};

// The stubs name the vectors by the package's own alias, which names NumPy lazily: a module rendered from a stub then
// imports the alias, and importing the package never imports NumPy.
/// `thought_embeddings.text.Vectors`, in a type hint.
const VECTORS: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name {
    id: "thought_embeddings.text",
  },
  attr: "Vectors",
};

/// The vectors an encoder made, as a read-only `float32` array typed `text.Vectors` in the stubs.
pub(crate) struct Vectors<'py>(NdArray<'py, f32>);

impl<'py> IntoPyObject<'py> for Vectors<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = VECTORS;

  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    self.0.into_pyobject(py)
  }
}

/// The vectors as a read-only `(texts, dim)` array that owns them.
///
/// # Errors
///
/// Whatever `numpy.asarray` raises.
pub(in crate::text) fn vectors_of<'py>(py: Python<'py>, (vectors, dim): &Encoded) -> PyResult<Vectors<'py>> {
  array(py, vectors, |vectors| Ok(vectors.as_slice()), &[*dim]).map(Vectors)
}

/// The vectors handed to the loop as the array `encode` returns.
pub(in crate::text) fn delivered_vectors(encoded: Encoded) -> Deliver {
  Box::new(move |py| {
    let Ok(made) = vectors_of(py, &encoded)?.into_pyobject(py);

    Ok(made.unbind())
  })
}

/// The token ids handed to the loop as the lists `tokenize` returns.
pub(in crate::text) fn delivered_ids(ids: Vec<Vec<u32>>) -> Deliver {
  Box::new(move |py| Ok(ids.into_pyobject(py)?.unbind()))
}
