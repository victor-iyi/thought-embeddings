//! `models.pin`: asks the Hub for a model's commit and files, and optionally writes the answer into the registry.

use pyo3::prelude::*;
use the::hub::registry::{workspace, write_entry};
use the::hub::{HubError as Error, HubOptions, Registry};
use the::store::{Cancel, Store};

use super::to_py_model;
use crate::cancel::run_cancellable;

/// Asks the Hub which commit a revision is and what it holds, and returns the registry entry for it.
///
/// The entry comes back with every size and SHA-256 filled in.
///
/// The owner runs this: it is the one call, with `fetch`, that uses the network, and it makes a few small requests.
/// The header of each safetensors file is checked against the shapes the loader needs before anything is written.
/// Nothing changes unless `write` is true.
///
/// Args:
///     name: The model's name.
///     revision: The branch, tag or commit to pin; the commit it resolves to is what the entry records.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None.
///     write: Replace the model's table in `models/registry.toml` with the result. The file must still read as a
///         registry afterwards, or nothing is written.
///
/// Returns:
///     The entry's `[[model]]` table as TOML text.
///
/// Raises:
///     ModelError: The model is unknown, the Hub's answer lacks what is needed, a header fails the shape check, or
///         the registry cannot be rewritten.
///     StoreError: The scratch space in the store failed.
///     KeyboardInterrupt: The requests were interrupted.
///
/// Example:
///     >>> print(_native.models.pin('e5-base-v2').splitlines()[0])
///     [[model]]
#[pyfunction]
#[pyo3(signature = (name, *, revision = "main", token = None, write = false) -> "str")]
pub(crate) fn pin(py: Python<'_>, name: &str, revision: &str, token: Option<String>, write: bool) -> PyResult<String> {
  let (name, revision) = (name.to_owned(), revision.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  crate::anchor_workspace();

  run_cancellable(py, "pin", &cancel, to_py_model, move || {
    let registry = Registry::find()?;
    let entry = registry.get(&name)?;
    let store = Store::open(the::store::default_root()?)?;

    let mut options = HubOptions::from_env();

    if token.is_some() {
      options.token = token;
    }

    let block = the::hub::pin(&store, entry, &revision, &options, Some(&the::text::Shapes), &watch)?;

    if write {
      write_entry(&workspace()?, &name, &block)?;
    }

    Ok::<String, Error>(block)
  })
}
