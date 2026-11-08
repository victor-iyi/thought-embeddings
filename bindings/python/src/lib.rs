//! Python bindings: the native module `thought_embeddings._native`, re-exported by the package `thought_embeddings`.
//!
//! The native module has one submodule per area, each re-exported by the matching Python subpackage (the names below
//! are the Python ones; this crate exports nothing to Rust):
//!
//! - `store`: the content-addressed store (`Store`, `StoreError`, `StoreStatus`), also importable from
//!   `thought_embeddings` itself.
//! - `ingest`: the dataset-agnostic engine (`build`, `fetch`, `verify`, `source_index`, `probe`,
//!   `require_verified`) and the ids of the implemented datasets.
//! - `ir`: THE-IR records (`open_recording`, `open_dataset`, `dataset_index`), content ids and the layout constants
//!   the NumPy readers index by.
//! - `zuco1`: the layout constants of ZuCo 1.0's native (L2) artifacts.
//!
//! The root holds `crates`, `init_logging` and `__version__`.
//!
//! Every function is a thin wrapper over a library crate, so the Python API and the `the` command line never diverge.
//! Calls that touch the disk release the interpreter (`Python::detach`), so other Python threads keep running, and the
//! module declares itself safe for free-threaded Python (`gil_used = false`). Long ingest jobs run on a worker thread
//! and stop cleanly on Ctrl-C.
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

// PyO3's attribute macros expand to `unsafe` FFI glue inside this crate.
#![allow(unsafe_code)]
// Doc comments here are Python docstrings in Google style (`Raises:` / `StoreError: ...`), read by Python tools, not
// rustdoc; backticking every Python name, or every `record['files']` in an example, would break that format.
#![allow(clippy::doc_markdown, clippy::doc_link_with_quotes)]

mod convert;
mod ingest;
mod ir;
mod logging;
mod store;

use pyo3::prelude::*;
use the::CRATES;

/// Where one crate stands against the implementation plan.
///
/// Example:
///     >>> status = {crate.name: crate for crate in thought_embeddings.crates()}
///     >>> status['the-store'].built
///     True
#[pyclass(module = "thought_embeddings", frozen, get_all)]
struct CrateStatus {
  /// The crate's name, for example `the-store`.
  name: &'static str,
  /// The implementation phase that builds it.
  phase: u8,
  /// Whether that phase's gate has passed.
  built: bool,
  /// One line on what the crate does.
  summary: &'static str,
}

#[pymethods]
impl CrateStatus {
  /// The status as Python would spell its constructor call: name, phase and whether it is built.
  ///
  /// Returns:
  ///     The text, with Python's quoting and `True`/`False`.
  ///
  /// Example:
  ///     >>> thought_embeddings.crates()[0]
  ///     CrateStatus(name='the-store', phase=0, built=True)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "CrateStatus(name={}, phase={}, built={})",
      convert::repr(py, self.name)?,
      self.phase,
      convert::repr(py, self.built)?,
    ))
  }
}

/// Lists where every crate stands against the implementation plan.
///
/// Returns:
///     One `CrateStatus` per library crate, in phase order.
///
/// Example:
///     >>> [crate.name for crate in thought_embeddings.crates()][:2]
///     ['the-store', 'the-ir']
#[pyfunction]
fn crates() -> Vec<CrateStatus> {
  CRATES
    .iter()
    .map(|status| CrateStatus {
      name: status.name,
      phase: status.phase,
      built: status.built,
      summary: status.summary,
    })
    .collect()
}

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

// Python's executable is the interpreter, which may resolve outside the checkout (a uv or Homebrew Python), so the
// current directory and the executable alone would miss the checkout's `res/` when Python starts elsewhere. Called at
// each default-path lookup rather than in a module init, which would hide the module's exports from `the-stub-gen`.
/// Registers this crate's folder, inside the checkout the package was built from, as where the default store, data
/// and parity folders are searched from; idempotent.
pub(crate) fn anchor_checkout() {
  the::store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
}

/// thought_embeddings: thought embeddings from brain recordings, built natively in Rust.
// The Cargo lib is `_native`, the module's Python name inside the `thought_embeddings` package, so it cannot clash
// with the `thought_embeddings` facade crate it depends on. Declarative, so every export is recorded in the library for
// `tools/stub-gen` to read back.
#[pymodule(gil_used = false)]
mod _native {
  use pyo3::prelude::*;

  #[pymodule_export]
  use super::logging::init_logging;
  #[pymodule_export]
  use super::{CrateStatus, crates};

  /// The package version.
  #[expect(non_upper_case_globals, reason = "Python's name for a module's version")]
  #[pymodule_export]
  const __version__: &str = env!("CARGO_PKG_VERSION");

  /// The content-addressed store.
  #[pymodule(gil_used = false)]
  mod store {
    #[pymodule_export]
    use crate::store::{PyStore, StoreError, StoreStatus};
  }

  /// The ingest engine, for any implemented dataset: fetch, build once, verify, and the source index.
  #[pymodule(gil_used = false)]
  mod ingest {
    #[pymodule_export]
    use crate::ingest::{IngestError, build, fetch, probe, require_verified, source_index, verify};

    /// The ids of the implemented datasets.
    #[pymodule_export]
    const DATASETS: &[&str] = the::data::IMPLEMENTED;
  }

  /// ZuCo 1.0's native parse: the layout of its L2 artifacts, which the NumPy readers map without copying.
  #[pymodule(gil_used = false)]
  mod zuco1 {
    use the::data::zuco1::layout::{self, EtKind, SegmentKind, segment, sentence};

    /// The dataset id.
    #[pymodule_export]
    const DATASET: &str = the::data::zuco1::DATASET;

    /// Sentence EEG, `(rows, 105)` float32, time-major, every sentence's `rawData` in order.
    #[pymodule_export]
    const EEG_PATH: &str = layout::EEG;
    /// Own segments' EEG, which no sentence buffer holds, `(rows, 105)` float32.
    #[pymodule_export]
    const EEG_OWN_PATH: &str = layout::EEG_OWN;
    /// Prefix slices, each stored whole (head and tail), `(rows, 105)` float32.
    #[pymodule_export]
    const EEG_PREFIX_PATH: &str = layout::EEG_PREFIX;
    /// Eye tracking, `(rows, 4)` float32: time (ms), gaze x, gaze y, pupil.
    #[pymodule_export]
    const ET_PATH: &str = layout::ET;
    /// One row per sentence, `(sentences, 3)` uint64, columns `SENTENCE_COLUMNS`.
    #[pymodule_export]
    const SENTENCES_PATH: &str = layout::SENTENCES;
    /// One row per fixation slot, `(segments, 16)` int64, columns `SEGMENT_COLUMNS`.
    #[pymodule_export]
    const SEGMENTS_PATH: &str = layout::SEGMENTS;
    /// EEG channels: the second dimension of every EEG array.
    #[pymodule_export]
    const EEG_CHANNELS: usize = layout::EEG_CHANNELS;
    /// Eye-tracking channels: the second dimension of the eye-tracking array.
    #[pymodule_export]
    const ET_CHANNELS: usize = layout::ET_CHANNELS;
    /// The L2 layout version these constants describe.
    #[pymodule_export]
    const LAYOUT_VERSION: u32 = layout::LAYOUT_VERSION;
    /// Column names of the sentence table.
    #[pymodule_export]
    const SENTENCE_COLUMNS: [&str; sentence::WIDTH] = sentence::NAMES;
    /// Column names of the segment table.
    #[pymodule_export]
    const SEGMENT_COLUMNS: [&str; segment::WIDTH] = segment::NAMES;
    /// EEG segment kinds by code: `absent`, `slice`, `prefix_slice`, `own`, `other`.
    #[pymodule_export]
    const SEGMENT_KINDS: [&str; SegmentKind::ALL.len()] = names!(SegmentKind);
    /// Eye-tracking segment kinds by code: `absent`, `samples`, `other`.
    #[pymodule_export]
    const ET_KINDS: [&str; EtKind::ALL.len()] = names!(EtKind);
  }

  /// THE-IR: every dataset, whatever its format, lowered into the same streams, events, extents, features and texts.
  #[pymodule(gil_used = false)]
  mod ir {
    #[pymodule_export]
    use crate::ir::{IrError, content_id, dataset_index, normalize, open_dataset, open_recording};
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
    /// Event rows, `(events, 4)` int64, columns `EVENT_COLUMNS`.
    #[pymodule_export]
    const EVENTS_PATH: &str = layout::EVENTS;
    /// The texts each event names, `(events, 2)` uint64, columns `EVENT_TEXT_COLUMNS`.
    #[pymodule_export]
    const EVENT_TEXTS_PATH: &str = layout::EVENT_TEXTS;
    /// Where events lie in the streams, `(extents, 5)` int64, columns `EXTENT_COLUMNS`.
    #[pymodule_export]
    const EXTENTS_PATH: &str = layout::EXTENTS;
    /// Per-event feature values, `(events, features)` float32, NaN where absent.
    #[pymodule_export]
    const FEATURES_PATH: &str = layout::FEATURES;
    /// Text units, `(units, 4)` uint64, columns `UNIT_COLUMNS`.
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
    /// Every capability a dataset can have, by its dotted name.
    #[pymodule_export]
    const CAPABILITIES: [&str; Capability::ALL.len()] = names!(Capability);
  }
}
