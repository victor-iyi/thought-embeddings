//! Python bindings: the native module `zte.zte` and its submodules `store` and `ingest`, re-exported by the package
//! `zte` and its subpackages (`from zte import Store`, `from zte.ingest import parse`).
//!
//! Every function here is a thin wrapper over a library crate, so the Python API and the CLI never diverge. Calls that
//! touch the disk release the interpreter (`Python::detach`), and the module declares itself safe for free-threaded
//! Python (`gil_used = false`).

// PyO3's attribute macros expand to `unsafe` FFI glue inside this crate.
#![allow(unsafe_code)]
// Doc comments here are Python docstrings in Google style (`Raises:` / `StoreError: ...`), read by Python tools, not
// rustdoc; backticking every Python name, or every `record['files']` in an example, would break that format.
#![allow(clippy::doc_markdown, clippy::doc_link_with_quotes)]

mod convert;
mod ingest;
mod logging;
mod store;

use pyo3::prelude::*;
use zte::CRATES;

/// Where one crate stands against the implementation plan.
///
/// Example:
///     >>> status = {crate.name: crate for crate in zte.crates()}
///     >>> status['zte-store'].built
///     True
#[pyclass(module = "zte", frozen, get_all)]
struct CrateStatus {
  /// The crate's name, for example `zte-store`.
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
  fn __repr__(&self) -> String {
    format!(
      "CrateStatus(name={:?}, phase={}, built={})",
      self.name, self.phase, self.built
    )
  }
}

/// Lists where every crate stands against the implementation plan.
///
/// Returns:
///     One `CrateStatus` per library crate, in phase order.
///
/// Example:
///     >>> [crate.name for crate in zte.crates()][:2]
///     ['zte-store', 'zte-ingest']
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

/// zte: thought embeddings from EEG, built natively in Rust.
// The Cargo lib stays `_zte` so it cannot clash with the `zte` facade crate it depends on; Python sees `zte`.
// Declarative, so every export is recorded in the library for `tools/stub-gen` to read back.
#[pymodule(name = "zte", gil_used = false)]
mod _zte {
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

  /// The ZuCo corpus parsed into the store once, and the layout of its L2 artifacts.
  #[pymodule(gil_used = false)]
  mod ingest {
    #[pymodule_export]
    use crate::ingest::{IngestError, parse_index, pinned_index, probe, require_verified};
    use zte::ingest::zuco::layout::{self, EtKind, SegmentKind, segment, sentence};

    /// Sentence EEG, `(rows, 105)` float32, time-major, every sentence's `rawData` in order.
    #[pymodule_export]
    const EEG_PATH: &str = layout::EEG;
    /// Segment EEG no sentence buffer holds, `(rows, 105)` float32.
    #[pymodule_export]
    const EEG_OWN_PATH: &str = layout::EEG_OWN;
    /// Eye tracking, `(rows, 4)` float32: time (ms), gaze x, gaze y, pupil.
    #[pymodule_export]
    const ET_PATH: &str = layout::ET;
    /// One row per sentence, `(sentences, 3)` uint64, columns `SENTENCE_COLUMNS`.
    #[pymodule_export]
    const SENTENCES_PATH: &str = layout::SENTENCES;
    /// One row per fixation slot, `(segments, 15)` int64, columns `SEGMENT_COLUMNS`.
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
    const SEGMENT_KINDS: [&str; SegmentKind::ALL.len()] = {
      let all = SegmentKind::ALL;
      [
        all[0].name(),
        all[1].name(),
        all[2].name(),
        all[3].name(),
        all[4].name(),
      ]
    };
    /// Eye-tracking segment kinds by code: `absent`, `samples`, `other`.
    #[pymodule_export]
    const ET_KINDS: [&str; EtKind::ALL.len()] = {
      let all = EtKind::ALL;
      [all[0].name(), all[1].name(), all[2].name()]
    };
  }
}
