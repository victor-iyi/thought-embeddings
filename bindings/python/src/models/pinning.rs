//! `models.pin`: asks the Hub for a model's commit and files, and optionally writes the answer into the registry.

use pyo3::prelude::*;
use the::hub::registry::{workspace, write_entry};
use the::hub::{HubError as Error, Registry};
use the::store::{Cancel, Store};

use super::{hub_options, to_py_model};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};

/// The body of `pin` and `start_pin`: the Hub asked, the headers checked, and the registry rewritten if asked.
fn pinning(
  name: String,
  revision: String,
  token: Option<String>,
  write: bool,
) -> impl FnOnce(&Cancel) -> Result<String, Error> + Send + 'static {
  move |cancel: &Cancel| {
    let registry = Registry::find()?;
    let entry = registry.get(&name)?;
    let store = Store::open(the::store::default_root()?)?;

    let block = the::hub::pin(
      &store,
      entry,
      &revision,
      &hub_options(token),
      Some(&the::text::Shapes),
      cancel,
    )?;

    if write {
      write_entry(&workspace()?, &name, &block)?;
    }

    Ok(block)
  }
}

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
///     cancel: Stops the requests when fired; Ctrl-C fires only the call's own child of it.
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
#[pyo3(signature = (name, *, revision = "main", token = None, write = false, cancel = None) -> "str")]
pub(crate) fn pin(
  py: Python<'_>,
  name: &str,
  revision: &str,
  token: Option<String>,
  write: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<String> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    pinning(name.to_owned(), revision.to_owned(), token, write),
    cancel.clone(),
  );

  crate::anchor_workspace();

  run_cancellable(py, "pin", &cancel, to_py_model, move || body(&watch))
}

/// Starts `pin` and returns its `Task` at once: the requests run on a Task thread.
///
/// It takes `pin`'s arguments and its result is `pin`'s, from the running loop.
///
/// Args:
///     name: The model's name.
///     revision: The branch, tag or commit to pin.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None.
///     write: Replace the model's table in `models/registry.toml` with the result.
///     cancel: Stops the requests when fired.
///
/// Returns:
///     The Task, whose result is the TOML text `pin` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (name, *, revision = "main", token = None, write = false, cancel = None))]
pub(crate) fn start_pin(
  py: Python<'_>,
  name: &str,
  revision: &str,
  token: Option<String>,
  write: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = pinning(name.to_owned(), revision.to_owned(), token, write);

  crate::anchor_workspace();

  start_thread(py, "pin", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let block = body(cancel).map_err(to_py_model)?;

    Ok(Box::new(move |py| Ok(block.into_pyobject(py)?.into_any().unbind())))
  })
}
