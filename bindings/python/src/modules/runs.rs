//! The `runs` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Runs on disk: listed, opened, read, steered, exported and checked.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod runs {
  /// The state of a run.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const RunState: crate::choice::Alias<the::runs::list::State> = crate::choice::Alias::NEW;
  /// The kind of an event of a run's log.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const EventKind: crate::choice::Alias<the::runs::event::EventKind> = crate::choice::Alias::NEW;
  /// A file format a run's log is exported to.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ExportFormat: crate::choice::Alias<the::runs::export::Format> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::runs::{
    PyEvent, PyEvents, PyRun, PyRunLog, PySeries, PySummary, RunsError, ls, open, start_summary, summary, verify,
  };

  /// The states a run can be in.
  #[pymodule_export]
  const STATES: crate::choice::Names<the::runs::list::State> = crate::runs::STATES;
  /// The kinds of event a run writes.
  #[pymodule_export]
  const EVENT_KINDS: crate::choice::Names<the::runs::event::EventKind> = crate::choice::Names::ALL;
}
