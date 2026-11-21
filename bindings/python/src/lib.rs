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
//! The root holds `Cancel`, `Task`, `crates`, `demo_workspace` and `start_demo_workspace`, `obtain` and
//! `start_obtain`, `init_logging`, `AWAITABLES` (the list `the.aio` is rendered from), `__version__` and the private
//! `_dotenv_values`.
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

/// The names of every value of a closed enumeration, in code order, as a constant array.
///
/// `$kind` must have `const ALL: [Self; N]` and `const fn name(self) -> &'static str`; the array is built at compile
/// time, so a new variant reaches Python without an edit here.
macro_rules! names {
  ($kind:ty) => {{
    const ALL: [$kind; <$kind>::ALL.len()] = <$kind>::ALL;
    let mut names = [""; ALL.len()];
    let mut at = 0;
    while at < ALL.len() {
      names[at] = ALL[at].name();
      at += 1;
    }
    names
  }};
}

// Declared after `names!`, which their constants use.
mod aio;
mod arrays;
mod cancel;
mod compute;
mod convert;
mod dash;
mod error;
mod ingest;
mod ir;
mod logging;
mod models;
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
mod zuco;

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
  use pyo3::prelude::*;

  #[pymodule_export]
  use super::cancel::PyCancel;
  #[pymodule_export]
  use super::logging::init_logging;
  #[pymodule_export]
  use super::obtain::{obtain, start_obtain};
  #[pymodule_export]
  use super::root::{CrateStatus, crates, demo_workspace, dotenv_values, start_demo_workspace};
  #[pymodule_export]
  use super::task::PyTask;

  /// Every long call with an awaitable form: `(module, name, sync, native, form)`, `form` being `core`, `thread` or
  /// `either`; what `the.aio` is rendered from.
  #[pymodule_export]
  const AWAITABLES: [(&str, &str, &str, &str, &str); crate::aio::AWAITABLES.len()] = crate::aio::EXPORTED;

  /// The package version.
  #[expect(non_upper_case_globals, reason = "Python's name for a module's version")]
  #[pymodule_export]
  const __version__: &str = env!("CARGO_PKG_VERSION");

  /// The content-addressed store.
  #[pymodule(gil_used = false)]
  mod store {
    #[pymodule_export]
    use crate::store::{PyArtifact, PyStore, StoreError, StoreStatus};
  }

  /// The ingest engine, for any implemented dataset: fetch, build once, verify, and the source index.
  #[pymodule(gil_used = false)]
  mod ingest {
    #[pymodule_export]
    use crate::ingest::{
      IngestError, build, fetch, probe, require_verified, source_index, start_build, start_fetch, start_source_index,
      start_verify, verify,
    };

    /// The ids of the implemented datasets.
    #[pymodule_export]
    const DATASETS: &[&str] = the::data::IMPLEMENTED;
  }

  /// Devices: which this build can open, one resolved by name, and a device warmed for an experiment.
  #[pymodule(gil_used = false)]
  mod compute {
    #[pymodule_export]
    use crate::compute::{ComputeError, devices, resolve, start_warm, warm};
    use the::compute::{Backend, Precision};

    /// Every backend a device name can start with, compiled into this build or not.
    #[pymodule_export]
    const BACKENDS: [&str; Backend::ALL.len()] = names!(Backend);
    /// The backends compiled into this build, in the order `auto` tries them.
    #[pymodule_export]
    const BUILT: [&str; the::compute::BUILT.len()] = {
      const BUILT: &[Backend] = the::compute::BUILT;
      let mut names = [""; BUILT.len()];
      let mut at = 0;
      while at < BUILT.len() {
        names[at] = BUILT[at].name();
        at += 1;
      }
      names
    };
    /// The precisions a recipe can ask for; `f32` is the one this phase runs.
    #[pymodule_export]
    const PRECISIONS: [&str; Precision::ALL.len()] = names!(Precision);
  }

  /// The model registry and each model's Hub files as store artifacts.
  #[pymodule(gil_used = false)]
  mod models {
    #[pymodule_export]
    use crate::models::{
      ModelError, add, entry, fetch, parity, pin, registry, start_add, start_fetch, start_parity, start_pin,
      start_verify, status, status_many, verify,
    };
    use the::hub::source::{Role, Status};

    /// How far an entry has been checked: `candidate`, `pinned`, `verified`.
    #[pymodule_export]
    const STATUSES: [&str; Status::ALL.len()] = names!(Status);
    /// What an entry is used for: `text-encoder`, `static-embedding`, `tokenizer`, `language-model`.
    #[pymodule_export]
    const ROLES: [&str; Role::ALL.len()] = names!(Role);
  }

  /// Text targets, piece counts, embeddings and token ids of a registry model.
  #[pymodule(gil_used = false)]
  mod text {
    #[pymodule_export]
    use crate::text::{
      PyEncoder, PyPieceTable, PyTextTargets, PyTokenizer, TextError, encode, open_encoder, open_tokenizer,
      piece_table, pieces, start_encode, start_open_encoder, start_open_tokenizer, start_piece_table, start_targets,
      start_tokenize, targets, tokenize,
    };

    /// Which text of a unit is embedded: `sentence` or `label`.
    #[pymodule_export]
    const LEVELS: [&str; the::text::TEXT_LEVELS.len()] = crate::text::LEVEL_NAMES;
  }

  /// What a recipe's model costs in closed form, and a finished run's held-out embeddings.
  #[pymodule(gil_used = false)]
  mod nn {
    #[pymodule_export]
    use crate::nn::{NnError, PyEmbedded, cost, describe, embed, start_embed, train_demo};

    /// The models a recipe can name: `encoder` and `windowed`.
    #[pymodule_export]
    const KINDS: [&str; 2] = the::nn::config::ModelConfig::KINDS;
    /// The roles `embed` takes: `train`, `validation`, `test` and `all`.
    #[pymodule_export]
    const ROLES: [&str; 4] = ["train", "validation", "test", "all"];
  }

  /// The weight containers: what each holds, a file's contents, a run's weights written out, tensors read back.
  #[pymodule(gil_used = false)]
  mod weights {
    #[pymodule_export]
    use crate::weights::{PyWeights, WeightsError, export, formats, inspect, load, start_export};
    use the::nn::weights::{Format, Naming};

    /// The containers: `bpk`, `safetensors`, `torch`, `onnx`.
    #[pymodule_export]
    const FORMATS: [&str; Format::ALL.len()] = names!(Format);
    /// The tensor names a container can carry: `burn` or `torch`.
    #[pymodule_export]
    const NAMINGS: [&str; Naming::ALL.len()] = names!(Naming);
  }

  /// Training: the parts a recipe is made of, recipes, the catalogue, plans, one run and the run matrix.
  #[pymodule(gil_used = false)]
  mod train {
    #[pymodule_export]
    use crate::train::{
      PyCatalog, PyPlan, PyPlannedRun, PyRecipe, PyRunSpec, TrainError, catalog, matrix, parts, plan, run, scratch,
      start_plan,
    };

    use the::train::recipe::{FeedMode, Keep};

    /// The slots a recipe fills, one part each.
    #[pymodule_export]
    const SLOTS: [&str; 11] = the::train::parts::SLOTS;
    /// How the feed brings batches to the device: `auto`, `resident`, `stream`.
    #[pymodule_export]
    const FEED_MODES: [&str; FeedMode::ALL.len()] = names!(FeedMode);
    /// Which checkpoints a run keeps: `best`, `last`, `all`.
    #[pymodule_export]
    const KEEPS: [&str; Keep::ALL.len()] = names!(Keep);
  }

  /// Runs on disk: listed, opened, read, steered, exported and checked.
  #[pymodule(gil_used = false)]
  mod runs {
    #[pymodule_export]
    use crate::runs::{
      PyEvent, PyEvents, PyRun, PyRunLog, PySeries, PySummary, RunsError, ls, open, start_summary, summary, verify,
    };

    /// The states a run can be in.
    #[pymodule_export]
    const STATES: [&str; crate::runs::STATES.len()] = crate::runs::STATES;
    /// The kinds of event a run writes.
    #[pymodule_export]
    const EVENT_KINDS: [&str; crate::runs::EVENT_KINDS.len()] = crate::runs::EVENT_KINDS;
  }

  /// The dashboard served from this process, its snapshot, and the kit notebooks draw score bars with.
  #[pymodule(gil_used = false)]
  mod dash {
    #[pymodule_export]
    use crate::dash::{DashError, PyDashboard, kit, serve, snapshot, start_serve, start_snapshot};
  }

  #[pymodule_export]
  use super::zuco::zuco;

  /// Views over THE-IR for any dataset: epochs, NaN runs, masks, splits, frames, fitted transforms and packed batches.
  #[pymodule(gil_used = false)]
  mod view {
    #[pymodule_export]
    use crate::view::{
      Exported, PyBandPower, PyBatch, PyEpochs, PyFitted, PyFoldFrame, PyFrame, PyMasks, PyNan, PyPackAhead,
      PyPrepared, PySplits, PyView, ViewError, synthetic,
    };
    use the::view::{epoch, nan, part_run, run, segment, unit, unit_column, unit_row};

    /// Column names of `Epochs.table`.
    #[pymodule_export]
    const EPOCH_COLUMNS: [&str; epoch::WIDTH] = epoch::NAMES;
    /// Column names of `Epochs.segments`.
    #[pymodule_export]
    const SEGMENT_COLUMNS: [&str; segment::WIDTH] = segment::NAMES;
    /// Column names of `Nan.runs`.
    #[pymodule_export]
    const RUN_COLUMNS: [&str; part_run::WIDTH] = part_run::NAMES;
    /// Column names of `Masks.units`.
    #[pymodule_export]
    const MASK_UNIT_COLUMNS: [&str; unit::WIDTH] = unit::NAMES;
    /// Column names of `Masks.nan`.
    #[pymodule_export]
    const MASK_NAN_COLUMNS: [&str; nan::WIDTH] = nan::NAMES;
    /// Column names of `Masks.runs`.
    #[pymodule_export]
    const MASK_RUN_COLUMNS: [&str; run::WIDTH] = run::NAMES;
    /// Column names of `Splits.unit_rows`.
    #[pymodule_export]
    const UNIT_ROW_COLUMNS: [&str; unit_row::WIDTH] = unit_row::NAMES;
    /// Column names of `Splits.unit_columns`.
    #[pymodule_export]
    const UNIT_COLUMNS: [&str; unit_column::WIDTH] = unit_column::NAMES;
    /// The roles, by code: what `Batch.roles` holds an index of.
    #[pymodule_export]
    const ROLES: [&str; 4] = crate::view::ROLE_NAMES;
    /// Marks an absent subject, unit, stimulus or recording in a batch.
    #[pymodule_export]
    const UNSET: u32 = the::view::UNSET;
    /// Marks an epoch with no role in `Batch.roles`.
    #[pymodule_export]
    const NO_ROLE: u8 = the::view::NO_ROLE;
  }

  /// Embeddings scored on a gallery, every metric carrying its interval, chance, basis and brain-free floors.
  #[pymodule(gil_used = false)]
  mod verdict {
    #[pymodule_export]
    use crate::verdict::{
      PyBasis, PyEmbeddings, PyFloorOutcome, PyFloorSweep, PyFoldFloors, PyInterval, PyLoso, PyLosoSummary, PyMetric,
      PyQueries, PyReadings, PyScorecard, PySpread, PySummary, VerdictError, binomial_tail, bootstrap,
      chance_rank_percentile, floors, floors_over_call, loso, paired_bootstrap, plan_summaries, score, start_floors,
      start_floors_over, start_loso, start_plan_summaries, start_score,
    };

    /// The galleries `score` takes: `cross-reader`, `cross-reader-band`, `text`, `text-band`.
    #[pymodule_export]
    const GALLERIES: [&str; 4] = crate::verdict::GALLERY_NAMES;
    /// The metrics a scorecard holds, in order.
    #[pymodule_export]
    const METRICS: [&str; 5] = ["top-1", "top-5", "top-10", "mrr", "rank_percentile"];
  }

  /// THE-IR: every dataset, whatever its format, lowered into the same streams, events, extents, features and texts.
  #[pymodule(gil_used = false)]
  mod ir {
    #[pymodule_export]
    use crate::ir::{
      IrError, content_id, dataset_index, normalize, open_dataset, open_recording, open_recordings,
      start_dataset_index, unmet,
    };
    use the::ir::layout::{self, event, event_text, extent, span, unit};
    use the::ir::{Capability, EventKind, Level, Role, Timing};

    /// The IR version these constants describe.
    #[pymodule_export]
    const IR_VERSION: u32 = layout::IR_VERSION;
    /// A recording's description.
    #[pymodule_export]
    const RECORDING_JSON: &str = layout::RECORDING_JSON;
    /// A dataset's index.
    #[pymodule_export]
    const DATASET_JSON: &str = layout::DATASET_JSON;
    /// Event rows, `(events, len(EVENT_COLUMNS))` int64, columns `EVENT_COLUMNS`.
    #[pymodule_export]
    const EVENTS_PATH: &str = layout::EVENTS;
    /// The texts each event names, `(events, len(EVENT_TEXT_COLUMNS))` uint64, columns `EVENT_TEXT_COLUMNS`.
    #[pymodule_export]
    const EVENT_TEXTS_PATH: &str = layout::EVENT_TEXTS;
    /// Where events lie in the streams, `(extents, len(EXTENT_COLUMNS))` int64, columns `EXTENT_COLUMNS`.
    #[pymodule_export]
    const EXTENTS_PATH: &str = layout::EXTENTS;
    /// Per-event feature values, `(events, features)` float32, NaN where absent.
    #[pymodule_export]
    const FEATURES_PATH: &str = layout::FEATURES;
    /// Text units, `(units, len(UNIT_COLUMNS))` uint64, columns `UNIT_COLUMNS`.
    #[pymodule_export]
    const TEXT_UNITS_PATH: &str = layout::TEXT_UNITS;
    /// UTF-8 bytes of every text unit, `(bytes,)` uint8.
    #[pymodule_export]
    const TEXT_BYTES_PATH: &str = layout::TEXT_BYTES;
    /// Marks an absent row reference in the int64 tables.
    #[pymodule_export]
    const NONE: i64 = layout::NONE;
    /// Marks an absent text in the event text table.
    #[pymodule_export]
    const NO_TEXT: u64 = layout::NO_TEXT;
    /// Column names of a stream's span table.
    #[pymodule_export]
    const SPAN_COLUMNS: [&str; span::WIDTH] = span::NAMES;
    /// Column names of the event table.
    #[pymodule_export]
    const EVENT_COLUMNS: [&str; event::WIDTH] = event::NAMES;
    /// Column names of the event text table.
    #[pymodule_export]
    const EVENT_TEXT_COLUMNS: [&str; event_text::WIDTH] = event_text::NAMES;
    /// Column names of the extent table.
    #[pymodule_export]
    const EXTENT_COLUMNS: [&str; extent::WIDTH] = extent::NAMES;
    /// Column names of the text unit table.
    #[pymodule_export]
    const UNIT_COLUMNS: [&str; unit::WIDTH] = unit::NAMES;
    /// Event kinds by code: `sentence`, `word`, `fixation`, `word_onset`, `trial`.
    #[pymodule_export]
    const EVENT_KINDS: [&str; EventKind::ALL.len()] = names!(EventKind);
    /// Text levels by code: `passage`, `sentence`, `word`, `label`, `character`, `phoneme`.
    #[pymodule_export]
    const LEVELS: [&str; Level::ALL.len()] = names!(Level);
    /// How events are timed, by code: `unknown`, `eye_tracker`, `trigger`, `photodiode`, `forced_alignment`,
    /// `manual`, `derived`, `interpolated`.
    #[pymodule_export]
    const TIMINGS: [&str; Timing::ALL.len()] = names!(Timing);
    /// Event roles among concurrent stimuli, by code: `sole`, `attended`, `unattended`, `mixture`, `distractor`.
    #[pymodule_export]
    const ROLES: [&str; Role::ALL.len()] = names!(Role);
    /// What a stream carries, as a recording's `kind` names it: `neural`, `gaze`, `audio`, `auxiliary`.
    #[pymodule_export]
    const STREAM_KINDS: [&str; the::ir::StreamKind::ALL.len()] = names!(the::ir::StreamKind);
    /// Every capability a dataset can have, by its dotted name.
    #[pymodule_export]
    const CAPABILITIES: [&str; Capability::ALL.len()] = names!(Capability);
  }
}
