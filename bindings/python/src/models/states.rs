//! `models.status_many`: the state of several models, the registry found once.

use pyo3::prelude::*;
use the::hub::ModelEntry;

use super::{StatesHint, find_registry, to_py_model};
use crate::convert::plain;
use crate::store::PyStore;
use crate::view::Typed;

/// What the store holds of several models' files, with no network: one registry lookup for every name.
///
/// Args:
///     store: The store the models' files are artifacts of.
///     names: The models' names; a name may repeat.
///
/// Returns:
///     One record per name, in order, as `status` returns it.
///
/// Raises:
///     ModelError: The registry has no model of one of the names; nothing is read then.
///
/// Example:
///     >>> [state['name'] for state in _native.models.status_many(store, ['tiny-bert'])]
///     ['tiny-bert']
#[pyfunction]
#[pyo3(signature = (store, names: "typing.Sequence[str]"))]
pub(crate) fn status_many<'py>(
  py: Python<'py>,
  store: &PyStore,
  names: Vec<String>,
) -> PyResult<Typed<'py, StatesHint>> {
  let store = store.inner.clone();

  let states = py.detach(move || -> PyResult<_> {
    // The registry is found once; every name is looked up in it before any file is read.
    let registry = find_registry()?;
    let entries = names
      .iter()
      .map(|name| registry.get(name))
      .collect::<Result<Vec<&ModelEntry>, _>>()
      .map_err(to_py_model)?;

    the::hub::status_many(&store, &entries).map_err(to_py_model)
  })?;

  Ok(Typed::new(plain(py, &states)?))
}
