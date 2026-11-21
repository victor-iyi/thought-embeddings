//! The list `the.aio` is rendered from: every long call with an awaitable form, the sync name it mirrors and the
//! native call whose `start_` twin it awaits; and the error a wait on the async runtime gives.
//!
//! `bindings/python/tools/aio-gen` reads [`AWAITABLES`] from the built extension (as `_native.AWAITABLES`) and writes
//! one module of `the.aio` per area from it, copying each sync wrapper's body with its native call replaced by an
//! await of the `start_` twin. A new awaitable call is one entry here, its `start_` twin and its `cancel=`, then
//! `uv run python tools/aio-gen/aio_gen.py --write`.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::io::IoError;
use the::store::StoreError;

/// How a `start_` twin runs its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
  /// On the async runtime, holding no thread while it waits.
  Core,
  /// On a Task thread.
  Thread,
  /// The native picks by its arguments (a build that fetches runs on the runtime, one that does not on a thread).
  Either,
}

impl Form {
  /// The form's name in `_native.AWAITABLES`.
  const fn name(self) -> &'static str {
    match self {
      Self::Core => "core",
      Self::Thread => "thread",
      Self::Either => "either",
    }
  }
}

/// One awaitable call of `the.aio`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Awaitable {
  /// The area of `the.aio` it belongs to; `""` is the package's top level.
  pub module: &'static str,
  /// Its name in `the.aio`.
  pub name: &'static str,
  /// The sync name it mirrors: `"fetch"`, or `"Class.method"` for a method.
  pub sync: &'static str,
  /// The native call inside the sync name; the rendered form awaits `start_<native>` in its place.
  pub native: &'static str,
  /// How its `start_` twin runs.
  pub form: Form,
}

/// Shorthand for one entry of [`AWAITABLES`].
const fn entry(
  module: &'static str,
  name: &'static str,
  sync: &'static str,
  native: &'static str,
  form: Form,
) -> Awaitable {
  Awaitable {
    module,
    name,
    sync,
    native,
    form,
  }
}

/// Every long call with an awaitable form, by area.
pub(crate) const AWAITABLES: &[Awaitable] = &[
  entry("", "demo_workspace", "demo_workspace", "demo_workspace", Form::Thread),
  entry("", "obtain", "obtain", "obtain", Form::Core),
  entry("compute", "warm", "warm", "warm", Form::Thread),
  entry("dash", "serve", "serve", "serve", Form::Thread),
  entry("dash", "snapshot", "snapshot", "snapshot", Form::Thread),
  entry("ingest", "build", "build", "build", Form::Either),
  entry("ingest", "fetch", "fetch", "fetch", Form::Core),
  entry("ingest", "source", "source", "source_index", Form::Thread),
  entry("ingest", "verify", "verify", "verify", Form::Thread),
  entry("ir", "dataset", "dataset", "dataset_index", Form::Thread),
  entry("models", "add", "add", "add", Form::Thread),
  entry("models", "fetch", "fetch", "fetch", Form::Core),
  entry("models", "parity", "parity", "parity", Form::Thread),
  entry("models", "pin", "pin", "pin", Form::Thread),
  entry("models", "verify", "verify", "verify", Form::Thread),
  entry("nn", "embed", "embed", "embed", Form::Thread),
  entry("runs", "read", "Run.read", "read", Form::Thread),
  entry("runs", "summary", "summary", "summary", Form::Thread),
  entry("store", "put_many", "Store.put_many", "put_many", Form::Thread),
  entry("store", "verify_many", "Store.verify_many", "verify_many", Form::Thread),
  entry("text", "encode", "encode", "encode", Form::Thread),
  entry("text", "encode_with", "Encoder.encode", "encode", Form::Thread),
  entry("text", "open_encoder", "open_encoder", "open_encoder", Form::Thread),
  entry(
    "text",
    "open_tokenizer",
    "open_tokenizer",
    "open_tokenizer",
    Form::Thread,
  ),
  entry("text", "piece_table", "piece_table", "piece_table", Form::Thread),
  entry("text", "pieces", "pieces", "piece_table", Form::Thread),
  entry("text", "targets", "targets", "targets", Form::Thread),
  entry("text", "tokenize", "tokenize", "tokenize", Form::Thread),
  entry("text", "tokenize_with", "Tokenizer.tokenize", "tokenize", Form::Thread),
  entry("train", "plan", "plan", "plan", Form::Thread),
  entry("verdict", "floors", "floors", "floors", Form::Thread),
  entry("verdict", "floors_over", "floors_over", "floors_over", Form::Thread),
  entry("verdict", "loso", "loso", "loso", Form::Thread),
  entry(
    "verdict",
    "plan_summaries",
    "plan_summaries",
    "plan_summaries",
    Form::Thread,
  ),
  entry("verdict", "readings", "Readings.from_frame", "from_frame", Form::Thread),
  entry("verdict", "score", "score", "score", Form::Thread),
  entry("view", "band_power", "Frame.band_power", "band_power", Form::Thread),
  entry("view", "epochs", "View.epochs", "epochs", Form::Thread),
  entry("view", "fit", "Frame.fit", "fit", Form::Thread),
  entry("view", "fold", "Frame.fold", "fold", Form::Thread),
  entry("view", "folds", "Frame.folds", "folds", Form::Thread),
  entry("view", "frame", "View.frame", "frame", Form::Thread),
  entry("view", "masks", "View.masks", "masks", Form::Thread),
  entry("view", "nan", "View.nan", "nan", Form::Thread),
  entry("view", "prepare", "View.prepare", "prepare", Form::Thread),
  entry("view", "splits", "View.splits", "splits", Form::Thread),
  entry("weights", "export", "export", "export", Form::Thread),
];

/// One entry as Python reads it: `(module, name, sync, native, form)`.
type Exported = (&'static str, &'static str, &'static str, &'static str, &'static str);

/// [`AWAITABLES`] as tuples, for `_native.AWAITABLES`.
pub(crate) const EXPORTED: [Exported; AWAITABLES.len()] = {
  let mut rows = [("", "", "", "", ""); AWAITABLES.len()];
  let mut at = 0;

  while at < AWAITABLES.len() {
    let awaitable = AWAITABLES[at];
    rows[at] = (
      awaitable.module,
      awaitable.name,
      awaitable.sync,
      awaitable.native,
      awaitable.form.name(),
    );
    at += 1;
  }

  rows
};

/// A wait on the async runtime that did not give a value, as a Python exception: a cancel is the store's.
pub(crate) fn to_py_io(error: IoError) -> PyErr {
  match error {
    IoError::Cancelled => crate::store::to_py(StoreError::Cancelled),
    other => PyRuntimeError::new_err(other.to_string()),
  }
}
