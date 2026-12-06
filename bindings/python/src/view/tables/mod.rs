//! The index views as Python classes: [`PyEpochs`] (`Epochs`), [`PyNan`] (`Nan`), [`PyMasks`] (`Masks`) and
//! [`PySplits`] (`Splits`). Each table is a read-only NumPy array over the mapped artifact.

mod epochs;
mod masks;
mod nan;
mod splits;

pub(crate) use epochs::PyEpochs;
pub(crate) use masks::PyMasks;
pub(crate) use nan::PyNan;
pub(crate) use splits::PySplits;

/// The first eight characters of a hex key: enough to tell artifacts apart in a `repr`.
pub(super) fn short(key: &str) -> &str {
  key.get(..8).unwrap_or(key)
}
