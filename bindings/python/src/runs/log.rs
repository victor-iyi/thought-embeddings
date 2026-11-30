//! [`PyRunLog`]: one run's log, read once and held, so every read of it after costs no store read.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::runs::RunReader;
use the::runs::event::{Event, EventKind, ScalarName};

use super::events::{EventFilter, PyEvents};
use super::run::card;
use super::series::PySeries;
use crate::choice::Choice;
use crate::convert;
use crate::verdict::PyScorecard;

/// One run's log as `Run.read()` read it: its events, series and validation scorecards, with no further store read.
///
/// Nothing is cached or kept in the store: the log lives as long as this object. `Run`'s own methods still read the
/// store afresh each time.
///
/// Example:
///     >>> log = run.read()
///     >>> len(log) == len(list(log.events()))
///     True
#[pyclass(name = "RunLog", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyRunLog {
  /// The log.
  reader: Arc<RunReader>,
}

impl PyRunLog {
  /// The log `reader` holds.
  pub(crate) fn new(reader: RunReader) -> Self {
    Self {
      reader: Arc::new(reader),
    }
  }
}

/// A scalar's name, checked.
///
/// # Errors
///
/// `ValueError` when it is not a scalar a run writes.
pub(super) fn scalar(name: &str) -> PyResult<ScalarName> {
  ScalarName::new(name).map_err(|error| PyValueError::new_err(crate::error::with_causes(&error)))
}

/// Each name's series in `reader`'s lines, by name.
///
/// # Errors
///
/// `ValueError` when a name is not a scalar a run writes.
pub(super) fn series_many(reader: &RunReader, names: &[String]) -> PyResult<BTreeMap<String, PySeries>> {
  names
    .iter()
    .map(|name| Ok((name.clone(), PySeries::of(reader, &scalar(name)?))))
    .collect()
}

/// The validation scorecards of `reader`'s lines, of `label` when one is named, in sequence order, the redone left out.
///
/// # Errors
///
/// `RunsError` when a card does not read.
pub(super) fn scorecards(reader: &RunReader, label: Option<&str>) -> PyResult<Vec<(u64, PyScorecard)>> {
  let mut found = Vec::new();

  for line in reader.lines().iter().filter(|line| !line.lost) {
    if let Event::Score {
      label: scored,
      card: text,
      ..
    } = &line.line.event
      && label.is_none_or(|label| label == scored)
    {
      found.push((line.line.u, card(text.get())?));
    }
  }

  Ok(found)
}

#[pymethods]
impl PyRunLog {
  /// The run's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.reader.run().to_hex()
  }

  /// The log's events in sequence order, from what is held: no store read.
  ///
  /// Args:
  ///     after: Only events with a larger sequence number.
  ///     kinds: Only these kinds of event, by their names in `EVENT_KINDS`.
  ///
  /// Returns:
  ///     An iterator of events, whose `table()` gives them as columns.
  ///
  /// Raises:
  ///     ValueError: A kind is not an event kind.
  ///
  /// Example:
  ///     >>> [event.kind for event in run.read().events(kinds=['open'])]
  ///     ['open']
  #[pyo3(signature = (*, after = -1, kinds = None))]
  fn events(&self, py: Python<'_>, after: i64, kinds: Option<Vec<Choice<EventKind>>>) -> PyResult<PyEvents> {
    PyEvents::listed(py, &self.reader, &EventFilter::new(after, kinds))
  }

  /// One training scalar over the run, such as `loss/total`: the redone (lost) points left out.
  ///
  /// Args:
  ///     name: The scalar's name.
  ///
  /// Returns:
  ///     Its points, as read-only arrays.
  ///
  /// Raises:
  ///     ValueError: The name is not a scalar a run writes.
  fn series(&self, name: &str) -> PyResult<PySeries> {
    Ok(PySeries::of(&self.reader, &scalar(name)?))
  }

  /// Several training scalars over the run, each as `series` gives it.
  ///
  /// Args:
  ///     names: The scalars' names.
  ///
  /// Returns:
  ///     Each name's series, by name.
  ///
  /// Raises:
  ///     ValueError: A name is not a scalar a run writes.
  #[pyo3(signature = (names: "typing.Sequence[str]"))]
  fn series_many(&self, py: Python<'_>, names: Vec<String>) -> PyResult<BTreeMap<String, PySeries>> {
    let reader = Arc::clone(&self.reader);

    py.detach(move || series_many(&reader, &names))
  }

  /// The run's validation scorecards, each with the unit it was scored at.
  ///
  /// The cards are parsed with the interpreter released. The held-out subject is never among them.
  ///
  /// Args:
  ///     label: Only cards of this label.
  ///
  /// Returns:
  ///     Each unit and its `verdict.Scorecard`, in sequence order, the redone ones left out.
  ///
  /// Raises:
  ///     RunsError: A card does not read.
  #[pyo3(signature = (*, label = None))]
  fn scorecards(&self, py: Python<'_>, label: Option<String>) -> PyResult<Vec<(u64, PyScorecard)>> {
    let reader = Arc::clone(&self.reader);

    py.detach(move || scorecards(&reader, label.as_deref()))
  }

  /// How many lines the log holds.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.reader.lines().len()
  }

  /// The log as Python would spell a summary of it, its key shortened to 8 hex digits.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> run.read()
  ///     RunLog(key='...', lines=...)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let key = self.reader.run().to_hex();

    Ok(format!(
      "RunLog(key={}, lines={})",
      convert::repr(py, crate::train::short(&key))?,
      self.reader.lines().len()
    ))
  }
}
