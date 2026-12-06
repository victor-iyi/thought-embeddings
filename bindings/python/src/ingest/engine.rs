//! The engine calls: `fetch`, `verify` and `build`, each run on a worker thread so Ctrl-C cancels it, the bodies and
//! records their `start_` forms share, and `probe`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use pyo3::prelude::*;
use the::ingest::{Adapter, BuildSummary, FetchSummary, Options};
use the::store::{Cancel, Key, Store};

use super::adapter;
use super::error::to_py_ingest;
use super::index::{source_record, source_record_at};
use crate::cancel::{PyCancel, job_cancel};
use crate::convert::to_python;
use crate::ir::dataset_record_at;
use crate::store::{PyStore, to_py};
use crate::task::{Deliver, json, run_body};
use crate::view::{Typed, record_hint};

record_hint!(FetchHint, "thought_embeddings.ingest.source", "FetchRecord");
record_hint!(VerifyHint, "thought_embeddings.ingest.source", "VerifyRecord");
record_hint!(BuildHint, "thought_embeddings.ingest.build", "BuildRecord");
record_hint!(ProbeHint, "thought_embeddings.ingest.schema", "Probe");

/// Engine options for one call: `jobs` units and `downloads` files at once, listing again when `refresh`, cancelled
/// through `cancel`.
///
/// `None` means the engine's default, and `Some(0)` counts as one. The options hold a clone of `cancel`, the token
/// the call's Ctrl-C or its caller's `Cancel` fires.
pub(super) fn options(jobs: Option<usize>, downloads: Option<usize>, refresh: bool, cancel: &Cancel) -> Options {
  Options::new(cancel.clone())
    .with_jobs(jobs)
    .with_downloads(downloads)
    .with_refresh(refresh)
}

/// The record `ingest.fetch` returns for `summary`.
pub(crate) fn fetch_record(summary: &FetchSummary) -> serde_json::Value {
  serde_json::json!({
    "root": summary.root,
    "downloaded": summary.downloaded,
    "transferred": summary.transferred,
    "seconds": summary.elapsed.as_secs_f64(),
    "files": summary.files.iter().map(|f| serde_json::json!({
      "path": f.path, "bytes": f.bytes, "outcome": f.outcome.name(),
    })).collect::<Vec<_>>(),
    "leftovers": summary.leftovers,
  })
}

/// What a fetch reads: the store, the dataset's adapter and its source folder.
pub(super) struct Fetching {
  /// The store whose fingerprint cache records each download.
  pub(super) store: Store,
  /// The dataset's adapter.
  pub(super) adapter: &'static dyn Adapter,
  /// Where the files go.
  pub(super) root: PathBuf,
}

/// Looks up what `fetch` and `start_fetch` read, on the calling thread.
///
/// # Errors
///
/// `IngestError` for an unknown dataset, or when no default source folder can be named.
pub(super) fn fetching(store: &PyStore, dataset: &str, source: Option<PathBuf>) -> PyResult<Fetching> {
  let adapter = adapter(dataset)?;
  let root = crate::or_default(source, || the::ingest::source_dir(dataset)).map_err(to_py_ingest)?;

  Ok(Fetching {
    store: store.inner.clone(),
    adapter,
    root,
  })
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
///     refresh: List the dataset's remote again even when the pinned source index covers every file.
///     cancel: Stops the fetch when fired; Ctrl-C fires only the call's own child of it.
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
#[pyo3(signature = (
  store, dataset = "zuco1", source = None, downloads = None, *, refresh = false, cancel = None
))]
pub(crate) fn fetch<'py>(
  py: Python<'py>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  downloads: Option<usize>,
  refresh: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, FetchHint>> {
  let Fetching { store, adapter, root } = fetching(store.get(), dataset, source)?;
  let cancel = job_cancel(cancel.map(Bound::get));

  let record = run_body(py, "fetch", &cancel, move |cancel| {
    let summary =
      the::ingest::fetch(&store, adapter, &root, &options(None, downloads, refresh, cancel)).map_err(to_py_ingest)?;

    Ok(json(fetch_record(&summary)))
  })?;

  Ok(Typed::new(record.into_bound(py)))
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
///     cancel: Stops the check when fired; Ctrl-C fires only the call's own child of it.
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
  cancel = None,
))]
pub(crate) fn verify<'py>(
  py: Python<'py>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  references: Option<PathBuf>,
  jobs: Option<usize>,
  allow_missing: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, VerifyHint>> {
  let body = verifying(store.get(), dataset, references, jobs, allow_missing)?;

  Ok(Typed::new(
    run_body(py, "verify", &job_cancel(cancel.map(Bound::get)), body)?.into_bound(py),
  ))
}

/// The body of `verify` and `start_verify`, its inputs looked up on the calling thread.
///
/// # Errors
///
/// `IngestError` for an unknown dataset, or when no default reference folder can be named.
pub(super) fn verifying(
  store: &PyStore,
  dataset: &str,
  references: Option<PathBuf>,
  jobs: Option<usize>,
  allow_missing: bool,
) -> PyResult<impl FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static> {
  let adapter = adapter(dataset)?;
  let references = crate::or_default(references, || the::ingest::default_parity(dataset)).map_err(to_py_ingest)?;
  let store = store.inner.clone();

  Ok(move |cancel: &Cancel| -> PyResult<Deliver> {
    let options = options(jobs, None, false, cancel);
    let summary = the::ingest::verify(&store, adapter, &references, &options).map_err(to_py_ingest)?;

    // The engine's one rule, shared with the command line. The comparisons are already recorded and pinned.
    summary.require(allow_missing).map_err(to_py_ingest)?;

    // The index this run just published: handing it back spares the caller a read through the pin and a second
    // decode of the index. Each native artifact is still located and checked again here, since a check's summary
    // does not carry their directories; the engine's own check has just refreshed their stamps, so this is cheap. An
    // interrupt no longer stops this: the index is pinned, so the job ends as finished and the caller is told so.
    let source_index = source_record(&store, summary.source_key, &summary.source, &Cancel::new())?;

    Ok(json(serde_json::json!({
      "source": summary.source_key.to_hex(),
      "verified": summary.source.verified,
      "checked": summary.checked(),
      "failed": summary.failed(),
      "missing": summary.missing(),
      "source_index": source_index,
    })))
  })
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
pub(crate) fn probe(py: Python<'_>, path: PathBuf) -> PyResult<Typed<'_, ProbeHint>> {
  // Serialising needs no interpreter either, so it stays in the released section with the parse.
  let record = py.detach(move || {
    let probe = the::ingest::probe(path).map_err(to_py_ingest)?;

    serde_json::to_value(&probe).map_err(to_py)
  })?;

  Ok(Typed::new(to_python(py, &record)?))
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
///     refresh: With `fetch`, list the dataset's remote again even when the pinned source index covers every file.
///     dataset_index: Also return the dataset index this build pinned, each recording located in the store.
///     source_index: Also return the source index this build pinned, each unit's native artifact located.
///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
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
  clippy::fn_params_excessive_bools,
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
  refresh = false,
  dataset_index = false,
  source_index = false,
  cancel = None,
))]
pub(crate) fn build<'py>(
  py: Python<'py>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  jobs: Option<usize>,
  fetch: bool,
  downloads: Option<usize>,
  refresh: bool,
  dataset_index: bool,
  source_index: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, BuildHint>> {
  let building = building(store.get(), dataset, source, fetch)?;
  let asked = Asked {
    jobs,
    downloads,
    refresh,
    dataset_index,
    source_index,
  };

  let record = run_body(py, "build", &job_cancel(cancel.map(Bound::get)), move |cancel| {
    building.blocking(&asked, cancel)
  })?;

  Ok(Typed::new(record.into_bound(py)))
}

/// The options a build call was given beside its dataset and source.
pub(super) struct Asked {
  /// Units at once.
  pub(super) jobs: Option<usize>,
  /// Downloads at once, for a build that fetches.
  pub(super) downloads: Option<usize>,
  /// List the remote again, for a build that fetches.
  pub(super) refresh: bool,
  /// Return the dataset index too.
  pub(super) dataset_index: bool,
  /// Return the source index too.
  pub(super) source_index: bool,
}

/// What a build reads: the store, the dataset's adapter, its source folder, and whether it fetches first.
pub(super) struct Building {
  /// The store to build into.
  pub(super) store: Store,
  /// The dataset's adapter.
  pub(super) adapter: &'static dyn Adapter,
  /// The dataset's folder.
  pub(super) source: PathBuf,
  /// Whether the build downloads what the folder lacks first.
  pub(super) fetch: bool,
}

/// Looks up what `build` and `start_build` read, on the calling thread.
///
/// # Errors
///
/// `IngestError` for an unknown dataset, or when no default source folder can be named.
pub(super) fn building(store: &PyStore, dataset: &str, source: Option<PathBuf>, fetch: bool) -> PyResult<Building> {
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

  Ok(Building {
    store: store.inner.clone(),
    adapter,
    source,
    fetch,
  })
}

impl Building {
  /// The build on this thread: with `fetch`, each unit built as its files land; the record `build` returns.
  ///
  /// # Errors
  ///
  /// The engine's error, as `build` raises it.
  pub(super) fn blocking(&self, asked: &Asked, cancel: &Cancel) -> PyResult<Deliver> {
    let options = options(asked.jobs, asked.downloads, asked.refresh, cancel);

    let summary = if self.fetch {
      the::ingest::fetch_and_build_blocking(&self.store, self.adapter, &self.source, &options)
        .map_err(to_py_ingest)?
        .1
    } else {
      the::ingest::build(&self.store, self.adapter, &self.source, &options).map_err(to_py_ingest)?
    };

    Ok(json(build_record(&summary, asked.dataset_index, asked.source_index)?))
  }
}

/// The record `ingest.build` returns for `summary`, with the dataset and source indexes when asked.
///
/// # Errors
///
/// `IngestError` if the registry cannot be read or a native artifact the build published has no directory; `IrError`
/// if a recording it published has none.
pub(crate) fn build_record(
  summary: &BuildSummary,
  dataset_index: bool,
  source_index: bool,
) -> PyResult<serde_json::Value> {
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
}
