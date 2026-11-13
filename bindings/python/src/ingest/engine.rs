//! The engine calls: `fetch`, `verify` and `build`, each run on a worker thread so Ctrl-C cancels it, and `probe`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use pyo3::prelude::*;
use the::ingest::Options;
use the::store::{Cancel, Key};

use super::adapter;
use super::error::to_py_ingest;
use super::index::{source_record, source_record_at};
use crate::cancel::run_cancellable;
use crate::convert::to_python;
use crate::ir::dataset_record_at;
use crate::store::{PyStore, to_py};

/// Engine options for one call: `jobs` units and `downloads` files at once, cancelled through `cancel`.
///
/// `None` means the engine's default, and `Some(0)` counts as one. The options hold a clone of `cancel`, the token
/// [`run_cancellable`] fires on Ctrl-C.
fn options(jobs: Option<usize>, downloads: Option<usize>, cancel: &Cancel) -> Options {
  Options::new(cancel.clone()).with_jobs(jobs).with_downloads(downloads)
}

/// Downloads a dataset's published files into its source folder.
///
/// Downloads run in parallel and resume a partial file. Each file is checked against its published checksum and
/// fingerprinted as it streams in, so a later build never reads it twice. The download runs on a worker thread;
/// Ctrl-C cancels it as `build` describes, and a rerun resumes partial files.
///
/// Args:
///     store: The store whose source-fingerprint cache records each download.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: Where the files go. Defaults to `<id>` under an absolute `$THE_DATA`, else under `res/data` in the
///         thought-embeddings workspace.
///     downloads: Downloads at once (at most 6, which is the default); 0 counts as 1.
///
/// Returns:
///     What the fetch did: `root`, `downloaded` (bytes added to the folder), `transferred` (bytes received from the
///     hosts), `seconds`, `files`, each with `path`, `bytes` and `outcome` (`'present'`, `'downloaded'` or
///     `'resumed'`), and `leftovers`: partial downloads no fetched file will complete, left in place.
///
/// Raises:
///     IngestError: The dataset has no adapter or names no remote source, a download fails or does not match its
///         checksum, or a file exists at another size than the published one.
///     StoreError: The store failed.
///     KeyboardInterrupt: The fetch was interrupted and cancelled.
///
/// Example:
///     >>> fetch(store, 'zuco1')['files'][0]['outcome']
///     'present'
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", source = None, downloads = None) -> "dict[str, object]")]
pub(crate) fn fetch(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  downloads: Option<usize>,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;
  let root = crate::or_default(source, || the::ingest::source_dir(dataset)).map_err(to_py_ingest)?;

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(None, downloads, &cancel);

  let summary = run_cancellable(py, "fetch", &cancel, to_py_ingest, move || {
    the::ingest::fetch(&store, adapter, &root, &options)
  })?;

  let record = serde_json::json!({
    "root": summary.root,
    "downloaded": summary.downloaded,
    "transferred": summary.transferred,
    "seconds": summary.elapsed.as_secs_f64(),
    "files": summary.files.iter().map(|f| serde_json::json!({
      "path": f.path, "bytes": f.bytes, "outcome": f.outcome.name(),
    })).collect::<Vec<_>>(),
    "leftovers": summary.leftovers,
  });

  Ok(to_python(py, &record)?.unbind())
}

/// Compares every unit's native digest with an independent reader's reference digest (`<stem>.json`).
///
/// The digests are computed on every core. The source and dataset indexes are republished, verified only if every
/// unit passed. The comparisons that ran are recorded before the check is refused: a check is refused when a unit's
/// parity failed, now or in an earlier run, or when a unit has no reference and `allow_missing` is not set.
///
/// Args:
///     store: The store holding the built dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///     references: The reference-digest folder. Defaults to `<id>` under an absolute `$THE_PARITY`, else under
///         `res/parity` in the thought-embeddings workspace.
///     jobs: Units digested at once (default: the available cores, fewer on a small-memory machine); 0 counts as 1.
///     allow_missing: Accept a folder without a reference for some units (the dataset then stays unverified).
///
/// Returns:
///     `source` (the new source index key), `verified`, `checked`, `failed`, `missing` (units with no reference)
///     and `source_index`: the republished source index as `source_index` returns it, taken from this run rather
///     than read back through the pin.
///
/// Raises:
///     IngestError: The dataset has no independent reader or was never built, the folder is missing or holds no
///         reference for any unit, a reference was computed from another source file, some unit has no reference
///         (unless `allow_missing`), or some unit's parity failed; the message names every unit of both kinds.
///     StoreError: The store failed.
///     KeyboardInterrupt: The check was interrupted and cancelled.
///
/// Example:
///     >>> verify(store, 'zuco1')['verified']
///     True
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset = "zuco1",
  references = None,
  jobs = None,
  *,
  allow_missing = false,
) -> "dict[str, object]")]
pub(crate) fn verify(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  references: Option<PathBuf>,
  jobs: Option<usize>,
  allow_missing: bool,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;
  let references = crate::or_default(references, || the::ingest::default_parity(dataset)).map_err(to_py_ingest)?;

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(jobs, None, &cancel);

  let record = run_cancellable(py, "verify", &cancel, std::convert::identity, move || {
    let summary = the::ingest::verify(&store, adapter, &references, &options).map_err(to_py_ingest)?;

    // The engine's one rule, shared with the command line. The comparisons are already recorded and pinned.
    summary.require(allow_missing).map_err(to_py_ingest)?;

    // The index this run just published: handing it back spares the caller a read through the pin and a second
    // decode of the index. Each native artifact is still located and checked again here, since a check's summary
    // does not carry their directories; the engine's own check has just refreshed their stamps, so this is cheap. An
    // interrupt no longer stops this: the index is pinned, so the job ends as finished and the caller is told so.
    let source_index = source_record(&store, summary.source_key, &summary.source, &Cancel::new())?;

    Ok(serde_json::json!({
      "source": summary.source_key.to_hex(),
      "verified": summary.source.verified,
      "checked": summary.checked(),
      "failed": summary.failed(),
      "missing": summary.missing(),
      "source_index": source_index,
    }))
  })?;

  Ok(to_python(py, &record)?.unbind())
}

/// Dumps any MAT v5 file's schema: every path pattern with its classes, storage types, dims and counts.
///
/// Struct arrays are read one element at a time, so memory stays bounded by one element however large the file.
///
/// Args:
///     path: The `.mat` file.
///
/// Returns:
///     `header`, `bytes` and `variables`; each variable has `name`, `class`, `dims`, `compressed`, `stored_bytes`,
///     `paths` (one record per path pattern) and `field_sets`.
///
/// Raises:
///     IngestError: The file is not a MAT v5 file or is malformed.
///
/// Example:
///     >>> schema = probe('resultsZAB_NR.mat')
///     >>> schema['variables'][0]['name']
///     'sentenceData'
#[pyfunction]
#[pyo3(signature = (path) -> "dict[str, object]")]
pub(crate) fn probe(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
  // Serialising needs no interpreter either, so it stays in the released section with the parse.
  let record = py.detach(move || {
    let probe = the::ingest::probe(path).map_err(to_py_ingest)?;

    serde_json::to_value(&probe).map_err(to_py)
  })?;

  Ok(to_python(py, &record)?.unbind())
}

/// Builds a dataset into the store, once.
///
/// A build is every unit's native parse (each source byte read once), its lowering to THE-IR, the source and
/// dataset indexes, and the pins `source.<dataset>` and `dataset.<dataset>`. Every stage is a store artifact, so a
/// rerun on an unchanged source does no work. The build runs on a worker thread while this call waits, checking for
/// Ctrl-C every 150 ms; on `KeyboardInterrupt` units in flight stop and leave nothing behind, finished units stay
/// published, and the interrupt is re-raised (a second Ctrl-C stops waiting).
/// `thought_embeddings.ingest.build` wraps this and returns the dataset as `thought_embeddings.ir.Dataset`.
///
/// Args:
///     store: The store to build into.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: The dataset's folder. Defaults to `<id>` under an absolute `$THE_DATA`, else under `res/data` in the
///         thought-embeddings workspace.
///     jobs: Units run at once (default: the available cores, fewer on a small-memory machine); 0 counts as 1.
///     fetch: Download whatever the source folder lacks first, as `fetch` does.
///     downloads: With `fetch`, downloads at once (at most 6, which is the default); 0 counts as 1.
///     dataset_index: Also return the dataset index this build pinned, each recording located in the store.
///     source_index: Also return the source index this build pinned, each unit's native artifact located.
///
/// Returns:
///     What the build did: `dataset`, `key` (the dataset index), `source` (the source index), `parsed` and
///     `lowered` (units done by this run), `raced` (parses and lowerings done twice, because another run published
///     the same artifact first), `nothing_done`, `capabilities`, and `unmet`: capabilities
///     `datasets/registry.toml` expects that the lowered data does not give. When asked for, also `dataset_index`
///     (as the `ir` module's `dataset_index` returns it) and `source_index` (as `source_index` returns it), both
///     taken from this run rather than read back through the pins.
///
/// Raises:
///     IngestError: The dataset has no adapter, its source is missing, a download fails, or a file cannot be read;
///         with `source_index`, a native artifact the build just published is gone from the store.
///     IrError: With `dataset_index`, a recording the build just published is gone from the store.
///     StoreError: The store failed.
///     KeyboardInterrupt: The build was interrupted and cancelled.
///
/// Example:
///     >>> build(store, 'zuco1')['nothing_done']
///     True
#[expect(
  clippy::too_many_arguments,
  reason = "each is one argument of the Python call, besides the interpreter"
)]
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset = "zuco1",
  source = None,
  jobs = None,
  fetch = false,
  *,
  downloads = None,
  dataset_index = false,
  source_index = false,
) -> "dict[str, object]")]
pub(crate) fn build(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  jobs: Option<usize>,
  fetch: bool,
  downloads: Option<usize>,
  dataset_index: bool,
  source_index: bool,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;

  // With `fetch` the folder may not exist yet, so it is named, not looked for.
  let source = crate::or_default(source, || {
    if fetch {
      the::ingest::source_dir(dataset)
    } else {
      the::ingest::default_source(dataset)
    }
  })
  .map_err(to_py_ingest)?;

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(jobs, downloads, &cancel);

  let record = run_cancellable(py, "build", &cancel, std::convert::identity, move || {
    if fetch {
      the::ingest::fetch(&store, adapter, &source, &options).map_err(to_py_ingest)?;
    }

    let summary = the::ingest::build(&store, adapter, &source, &options).map_err(to_py_ingest)?;
    let unmet = the::data::registry::unmet(&summary.dataset, summary.capabilities()).map_err(to_py_ingest)?;

    let mut record = serde_json::json!({
      "dataset": summary.dataset,
      "key": summary.key.to_hex(),
      "source": summary.source_key.to_hex(),
      "parsed": summary.parsed(),
      "lowered": summary.lowered(),
      "raced": summary.raced(),
      "nothing_done": summary.nothing_done(),
      "capabilities": summary.capabilities(),
      "unmet": unmet,
    });

    // The indexes this run just published: handing them back spares the caller a read through the pins and a second
    // decode of each index. Every directory comes from the build's own summary, which holds where the store put each
    // artifact, so nothing is looked up or checked a second time.
    if dataset_index {
      let recordings: HashMap<Key, &Path> = summary
        .units
        .iter()
        .map(|unit| (unit.recording, unit.recording_dir.as_path()))
        .collect();

      record["dataset_index"] = dataset_record_at(summary.key, &summary.index, &summary.dir, |entry| {
        recordings.get(&entry.key).map(|dir| dir.to_path_buf())
      })?;
    }

    if source_index {
      let natives: HashMap<&str, &Path> = summary
        .units
        .iter()
        .filter_map(|unit| Some((unit.name.as_str(), unit.native_dir.as_deref()?)))
        .collect();

      record["source_index"] = source_record_at(summary.source_key, &summary.source, |unit| {
        natives.get(unit.name.as_str()).map(|dir| dir.to_path_buf())
      })?;
    }

    Ok(record)
  })?;

  Ok(to_python(py, &record)?.unbind())
}
