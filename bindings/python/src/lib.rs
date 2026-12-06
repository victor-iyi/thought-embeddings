//! Python bindings: the native module `thought_embeddings._native`, re-exported by the package `thought_embeddings`.
//!
//! The native module has one submodule per area, each re-exported by the matching Python subpackage (the names below
//! are the Python ones; this crate exports nothing to Rust):
//!
//! - `store`: the content-addressed store (`Store`, `Artifact`, `StoreError`, `StoreStatus`), also importable from
//!   `thought_embeddings` itself.
//! - `ingest`: the dataset-agnostic engine (`build`, `fetch`, `verify`, `source_index`, `probe`,
//!   `require_verified`) and the ids of the implemented datasets.
//! - `ir`: THE-IR records (`open_recording`, `open_dataset`, `dataset_index`), content ids, the requirement check
//!   (`unmet`) and the layout constants the NumPy readers index by.
//! - `view`: views over THE-IR for any dataset (`View`, `Epochs`, `Nan`, `Masks`, `Splits`, `Frame`, `Fitted`,
//!   `Batch`), every table a read-only NumPy array without a copy, and `synthetic` datasets to try them on.
//! - `verdict`: embeddings scored on a gallery (`Embeddings`, `Readings`, `score`, `loso`, `floors`), every metric a
//!   `Metric` that carries its interval, chance level, basis and floors, and the statistics beneath (`bootstrap`,
//!   `binomial_tail`).
//! - `compute`: the devices this build can open (`devices`, `resolve`), a device warmed for an experiment (`warm`), and
//!   the backends and precisions by name.
//! - `models`: the model registry and each model's Hub files as store artifacts (`registry`, `entry`, `status`,
//!   `fetch`, `add`, `verify`, `pin`, `parity`).
//! - `text`: text targets, piece counts, embeddings and token ids of a registry model (`targets`, `pieces`, `encode`,
//!   `tokenize`).
//! - `nn`: what a recipe's model costs in closed form (`describe`, `cost`), a run's held-out embeddings (`embed`), and
//!   the tests' private `_train_demo`.
//! - `weights`: the weight containers (`formats`, `inspect`, `load`, `export`).
//! - `train`: the parts a recipe is made of (`parts`), recipes (`Recipe`), the catalogue (`catalog`), plans (`plan`),
//!   scratch runs (`scratch`), one run (`run`) and the run matrix (`matrix`), training on a thread of the extension.
//! - `runs`: the runs a store knows (`ls`, `open`, `verify`, `summary`), each a `Run` read afresh, steered by
//!   requests, awaited, with its events, series, validation scorecards and held-out report; `Run.read` holds one
//!   reading of its log as a `RunLog`.
//! - `dash`: the dashboard served from this process (`serve`), a snapshot of it as one file (`snapshot`), and the kit
//!   the notebook rendering of runs, plans and scorecards draws with.
//! - `zuco`: the layout constants of the native (L2) artifacts ZuCo 1.0 and ZuCo 2.0 share.
//!
//! The root holds `Cancel`, `Task`, `demo_workspace` and `start_demo_workspace`, `obtain` and `start_obtain`,
//! `init_logging` and its `LogLevel`, `AWAITABLES` (the list `the.aio` is rendered from), `CHOICES` (every closed set's
//! alias), `__version__` and the private `_dotenv_values`.
//!
//! Every function is a thin wrapper over a library crate, so the Python API and the `the` command line never diverge.
//! Calls that touch the disk release the interpreter (`Python::detach`), so other Python threads keep running, and the
//! module declares itself safe for free-threaded Python (`gil_used = false`). Long jobs (the engine calls, the
//! index lookups and the view builds) run on a worker thread and stop cleanly on Ctrl-C or when the `Cancel` passed as
//! `cancel=` fires. Their `start_<name>` forms return a `Task` at once, whose result arrives on the running asyncio
//! loop (see `task`); the package's `the.aio` awaits them.
//!
//! The crate is a `cdylib`, so rustdoc runs no doctests here; the examples are Python, and the package's pytest suite
//! runs the same calls:
//!
//! ```python
//! import tempfile
//! import thought_embeddings
//!
//! store = thought_embeddings.Store(tempfile.mkdtemp())
//! key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')
//! assert outcome == 'created'
//! assert store.put_bytes('demo.note', 'note.txt', b'hello') == (key, 'hit')
//! ```
//!
//! Doc comments on exported items (`#[pyclass]`, `#[pyfunction]`, `#[pymethods]`, `#[pymodule]`) are those objects'
//! Python docstrings, in Google style; `tools/stub-gen` copies them into the `.pyi` stubs and adds each argument's
//! type. Private helpers use rustdoc.

#![expect(
  unsafe_code,
  reason = "PyO3's attribute macros expand to unsafe FFI glue inside this crate"
)]
// Doc comments here are Python docstrings in Google style (`Raises:` / `StoreError: ...`), read by Python tools, not
// rustdoc; backticking every Python name, or every `record['files']` in an example, would break that format.
#![expect(
  clippy::doc_markdown,
  clippy::doc_link_with_quotes,
  reason = "the doc comments here are Python docstrings in Google style, read by Python tools"
)]

mod aio;
mod arrays;
mod cancel;
mod choice;
mod compute;
mod convert;
mod dash;
mod error;
mod ingest;
mod ir;
mod logging;
mod models;
mod modules;
mod nn;
mod obtain;
mod root;
mod runs;
mod store;
mod task;
mod text;
mod train;
mod verdict;
mod view;
mod weights;

use std::path::PathBuf;

use pyo3::prelude::*;

// Python's executable is the interpreter, which may resolve outside the workspace (a uv or Homebrew Python), so the
// current directory and the executable alone would miss the workspace's `res/` when Python starts elsewhere. Called at
// each default-path lookup rather than in a module init, which would hide the module's exports from `the-stub-gen`.
/// Registers this crate's folder, inside the workspace the package was built from, as where the default store, data and
/// parity folders are searched from; idempotent.
pub(crate) fn anchor_workspace() {
  the::store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
}

/// `given`, or else the default path, searched for from the workspace this package was built in.
///
/// `default` names the fallback: the store's root, a dataset's source folder or its reference digests. It runs only
/// when no path was given.
///
/// # Errors
///
/// `default`'s error when no path was given and there is no default to name.
pub(crate) fn or_default<E>(
  given: Option<PathBuf>,
  default: impl FnOnce() -> Result<PathBuf, E>,
) -> Result<PathBuf, E> {
  if let Some(path) = given {
    return Ok(path);
  }

  anchor_workspace();

  default()
}

/// thought_embeddings: thought embeddings from brain recordings, built natively in Rust.
// The Cargo lib is `_native`, the module's Python name inside the `thought_embeddings` package, so it cannot clash
// with the `thought_embeddings` facade crate it depends on. Declarative, so every export is recorded in the library for
// `tools/stub-gen` to read back.
#[pymodule(gil_used = false)]
mod _native {
  #[pymodule_export]
  use super::cancel::PyCancel;
  #[pymodule_export]
  use super::logging::init_logging;
  #[pymodule_export]
  use super::obtain::{obtain, start_obtain};
  #[pymodule_export]
  use super::root::{demo_workspace, dotenv_values, start_demo_workspace};
  #[pymodule_export]
  use super::task::PyTask;

  /// Every long call with an awaitable form: `(module, name, sync, native, form)`, `form` being `core`, `thread` or
  /// `either`; what `the.aio` is rendered from.
  #[pymodule_export]
  const AWAITABLES: [(&str, &str, &str, &str, &str); crate::aio::AWAITABLES.len()] = crate::aio::EXPORTED;

  /// Every closed set with a type alias: `(module, alias, names)`, `module` dotted from the native module (`_native.view`).
  #[pymodule_export]
  const CHOICES: [(&str, &str, &[&str]); crate::choice::CHOICES.len()] = crate::choice::CHOICES;

  /// A level `init_logging` takes.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const LogLevel: crate::choice::Alias<crate::logging::LogLevel> = crate::choice::Alias::NEW;

  /// The package version.
  #[expect(non_upper_case_globals, reason = "Python's name for a module's version")]
  #[pymodule_export]
  const __version__: &str = env!("CARGO_PKG_VERSION");

  // One submodule per area, each declared in its own file under `modules`.
  #[pymodule_export]
  use crate::modules::compute::compute;
  #[pymodule_export]
  use crate::modules::dash::dash;
  #[pymodule_export]
  use crate::modules::ingest::ingest;
  #[pymodule_export]
  use crate::modules::ir::ir;
  #[pymodule_export]
  use crate::modules::models::models;
  #[pymodule_export]
  use crate::modules::nn::nn;
  #[pymodule_export]
  use crate::modules::runs::runs;
  #[pymodule_export]
  use crate::modules::store::store;
  #[pymodule_export]
  use crate::modules::text::text;
  #[pymodule_export]
  use crate::modules::train::train;
  #[pymodule_export]
  use crate::modules::verdict::verdict;
  #[pymodule_export]
  use crate::modules::view::view;
  #[pymodule_export]
  use crate::modules::weights::weights;
  #[pymodule_export]
  use crate::modules::zuco::zuco;
}
