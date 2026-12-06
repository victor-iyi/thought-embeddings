//! [`PyReadings`]: who read what, as columns, from arrays, from names or from a view's frame.

use std::collections::BTreeSet;
use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use the::verdict::{ReadingColumns, Readings, UnitReadings};
use the::view::{NO_ROLE, Role};

use super::to_py_verdict;
use crate::arrays::ints;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
use crate::convert::quoted;
use crate::convert::repr;
use crate::task::{PyTask, start_thread};
use crate::view::{NdArray, PyFrame, PyView, array};

/// What each reading's frame row is and what role its fold gives it: what a frame's readings remember.
#[derive(PartialEq)]
pub(super) struct FrameRows {
  /// The epoch row of each reading.
  rows: Vec<u32>,
  /// Each reading's role code, or [`NO_ROLE`].
  roles: Vec<u8>,
}

/// Who read what: one row per reading (a sentence read, a trial imagined) with subject, task, stimulus and length.
///
/// A stimulus is a 64-bit id naming the text or class read; 0 means none, so that reading can never be a query or a
/// positive. A length is a word count; 0 means unknown. Subjects and tasks are tables of names that `subject` and
/// `task` index. Every array that comes out is a read-only NumPy view without a copy.
///
/// Example:
///     >>> readings = verdict.Readings.from_names(
///     ...     subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2], length=[4, 6, 4, 6]
///     ... )
///     >>> len(readings), readings.subjects
///     (4, ['A', 'B'])
#[pyclass(name = "Readings", module = "thought_embeddings.verdict", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyReadings {
  /// The validated columns.
  pub(crate) inner: Arc<Readings>,
  /// Where the readings came from when they came from a frame.
  pub(super) frame: Option<Arc<FrameRows>>,
}

/// Each reading's role code, [`NO_ROLE`] for none: the codes `Frame.role` and `view.ROLES` use.
fn role_codes(roles: &[Option<Role>]) -> Vec<u8> {
  roles
    .iter()
    .map(|role| role.map_or(NO_ROLE, |role: Role| role as u8))
    .collect()
}

impl PyReadings {
  /// Readings of a frame as `Readings.from_frame` makes them: the readings with each one's epoch row and fold role.
  fn from_made(made: the::verdict::FrameReadings) -> Self {
    Self {
      inner: Arc::new(made.readings),
      frame: Some(Arc::new(FrameRows {
        roles: role_codes(&made.roles),
        rows: made.rows,
      })),
    }
  }

  /// Readings that keep their unit rows and fold roles, as `Readings.from_frame` makes them.
  pub(crate) fn from_units(held: UnitReadings) -> Self {
    Self {
      inner: Arc::new(held.readings),
      frame: Some(Arc::new(FrameRows {
        rows: held.units,
        roles: role_codes(&held.roles),
      })),
    }
  }
}

/// Sorted distinct names and each value's position among them.
fn intern(values: Vec<String>) -> (Vec<String>, Vec<u32>) {
  let names: Vec<String> = values.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
  let codes = values
    .into_iter()
    .map(|value| {
      names
        .binary_search(&value)
        .ok()
        .and_then(|at| u32::try_from(at).ok())
        .unwrap_or(0)
    })
    .collect();

  (names, codes)
}

/// The code [`Readings::with_positions`] stores for `position`: the position itself, or `u32::MAX` (unknown) for a
/// negative one; a position of `u32::MAX` or more is an `OverflowError`, since that value means unknown.
fn position_code(position: i64) -> PyResult<u32> {
  if position < 0 {
    return Ok(u32::MAX);
  }

  u32::try_from(position)
    .ok()
    .filter(|&code| code != u32::MAX)
    .ok_or_else(|| PyOverflowError::new_err(format!("positions: {position} does not fit")))
}

/// Readings from columns, or a `ValueError` saying which column is wrong.
fn build(columns: ReadingColumns) -> PyResult<Readings> {
  Readings::new(columns).map_err(|error| PyValueError::new_err(crate::error::with_causes(&error)))
}

#[pymethods]
impl PyReadings {
  /// Readings from columns.
  ///
  /// Args:
  ///     subjects: The subjects' names; `subject` holds positions in this list.
  ///     tasks: The tasks' names; `task` holds positions in this list.
  ///     subject: Each reading's subject, as a position in `subjects`.
  ///     task: Each reading's task, as a position in `tasks`.
  ///     stimulus: Each reading's stimulus id (unsigned 64-bit); 0 for none.
  ///     length: Each reading's word count; 0 or None for unknown.
  ///     recording: Each reading's recording position, or None.
  ///
  /// Raises:
  ///     ValueError: The columns differ in length or index past their tables.
  ///     OverflowError: A value does not fit its column (a negative id).
  ///
  /// Example:
  ///     >>> verdict.Readings(
  ///     ...     subjects=['A', 'B'], tasks=['read'], subject=[0, 1], task=[0, 0], stimulus=[7, 7]
  ///     ... ).subjects
  ///     ['A', 'B']
  #[new]
  #[expect(
    clippy::too_many_arguments,
    reason = "one parameter per column of the Python constructor"
  )]
  #[pyo3(signature = (*, subjects, tasks, subject: "numpy.typing.ArrayLike", task: "numpy.typing.ArrayLike", stimulus: "numpy.typing.ArrayLike", length: "numpy.typing.ArrayLike | None" = None, recording: "numpy.typing.ArrayLike | None" = None))]
  fn new(
    py: Python<'_>,
    subjects: Vec<String>,
    tasks: Vec<String>,
    subject: &Bound<'_, PyAny>,
    task: &Bound<'_, PyAny>,
    stimulus: &Bound<'_, PyAny>,
    length: Option<&Bound<'_, PyAny>>,
    recording: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<Self> {
    let subject: Vec<u32> = ints(py, "subject", subject)?;
    let length = match length {
      Some(length) => ints(py, "length", length)?,
      None => vec![0; subject.len()],
    };
    let recording = recording
      .map(|recording| ints(py, "recording", recording))
      .transpose()?;

    let columns = ReadingColumns {
      subjects,
      tasks,
      task: ints(py, "task", task)?,
      stimulus: ints(py, "stimulus", stimulus)?,
      subject,
      length,
      recording,
    };

    Ok(Self {
      inner: Arc::new(build(columns)?),
      frame: None,
    })
  }

  /// Readings from names: the tables of subjects and tasks are made from the names, sorted.
  ///
  /// Args:
  ///     subject: Each reading's subject name.
  ///     stimulus: Each reading's stimulus id (unsigned 64-bit); 0 for none.
  ///     task: Each reading's task name; every reading is one task, `'all'`, when None.
  ///     length: Each reading's word count; 0 or None for unknown.
  ///     recording: Each reading's recording position, or None.
  ///
  /// Raises:
  ///     ValueError: The columns differ in length.
  ///
  /// Example:
  ///     >>> verdict.Readings.from_names(subject=['B', 'A'], stimulus=[1, 1]).subjects
  ///     ['A', 'B']
  #[staticmethod]
  #[pyo3(signature = (*, subject, stimulus: "numpy.typing.ArrayLike", task = None, length: "numpy.typing.ArrayLike | None" = None, recording: "numpy.typing.ArrayLike | None" = None))]
  fn from_names(
    py: Python<'_>,
    subject: Vec<String>,
    stimulus: &Bound<'_, PyAny>,
    task: Option<Vec<String>>,
    length: Option<&Bound<'_, PyAny>>,
    recording: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<Self> {
    let task = task.unwrap_or_else(|| vec!["all".to_owned(); subject.len()]);
    let (subjects, subject) = intern(subject);
    let (tasks, task) = intern(task);
    let length = match length {
      Some(length) => ints(py, "length", length)?,
      None => vec![0; subject.len()],
    };
    let recording = recording
      .map(|recording| ints(py, "recording", recording))
      .transpose()?;

    let columns = ReadingColumns {
      subjects,
      tasks,
      subject,
      task,
      stimulus: ints(py, "stimulus", stimulus)?,
      length,
      recording,
    };

    Ok(Self {
      inner: Arc::new(build(columns)?),
      frame: None,
    })
  }

  /// The readings of a view's frame: one per epoch the frame holds that has a subject.
  ///
  /// The stimulus is the epoch's text and the length its word count (0 where there is none). `rows` and `roles` say
  /// which epoch row and fold role each reading has, so a model's embeddings of epoch `rows[i]` are reading `i`'s.
  /// Fold the frame first, so that its test readings are the queries.
  ///
  /// Args:
  ///     view: The view the frame was made from.
  ///     frame: The frame, usually inside one fold.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The readings, each with its epoch row and fold role.
  ///
  /// Raises:
  ///     VerdictError: The frame was made from another dataset.
  ///     ViewError: A recording's epochs cannot be read.
  ///     KeyboardInterrupt: Ctrl-C stopped the build.
  ///
  /// Example:
  ///     >>> readings = verdict.Readings.from_frame(view, frame)
  ///     >>> len(readings) == len(readings.rows)
  ///     True
  #[staticmethod]
  #[pyo3(signature = (view, frame, *, cancel = None))]
  fn from_frame(
    py: Python<'_>,
    view: &PyView,
    frame: &PyFrame,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Self> {
    let (view, frame) = (Arc::clone(&view.inner), Arc::clone(&frame.inner));
    let cancel = job_cancel(cancel.map(Bound::get));
    let token = cancel.clone();

    let made = run_cancellable(py, "readings", &cancel, to_py_verdict, move || {
      Readings::from_frame(&view, &frame, &token)
    })?;

    Ok(Self::from_made(made))
  }

  /// Starts `from_frame` and returns its `Task` at once: the readings are built on a Task thread.
  ///
  /// It takes `from_frame`'s arguments and its result is `from_frame`'s, from the running loop.
  ///
  /// Args:
  ///     view: The view the frame was made from.
  ///     frame: The frame, usually inside one fold.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Readings` `from_frame` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[staticmethod]
  #[pyo3(signature = (view, frame, *, cancel = None))]
  fn start_from_frame(
    py: Python<'_>,
    view: &PyView,
    frame: &PyFrame,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (view, frame) = (Arc::clone(&view.inner), Arc::clone(&frame.inner));

    start_thread(py, "readings", job_cancel(cancel.map(Bound::get)), move |cancel| {
      let made = Readings::from_frame(&view, &frame, cancel).map_err(to_py_verdict)?;

      Ok(Box::new(move |py| Ok(Py::new(py, Self::from_made(made))?.into_any())))
    })
  }

  /// These readings with each one's presentation position in its recording, the whole column in one call.
  ///
  /// Two readings share a presentation place when they share a task and a position: subjects who saw the stimuli in
  /// one order meet each stimulus at one place. A reader gallery's basis then says whether its number is
  /// stimulus-and-position-locked (`Basis.presentation`), and the `'position'` floor ranks by place alone.
  ///
  /// Args:
  ///     positions: Each reading's position, counted from 0; a negative value for unknown.
  ///
  /// Returns:
  ///     New readings with the positions; these readings are unchanged, and a frame's rows and roles are kept.
  ///
  /// Raises:
  ///     ValueError: `positions` does not hold one entry per reading, or is not one-dimensional.
  ///     OverflowError: A position does not fit 32 bits.
  ///     TypeError: The positions are not integers.
  ///
  /// Example:
  ///     >>> readings = verdict.Readings.from_names(
  ///     ...     subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2], length=[4, 6, 4, 6]
  ///     ... ).with_positions([0, 1, 0, -1])
  ///     >>> len(readings)
  ///     4
  #[pyo3(signature = (positions: "numpy.typing.ArrayLike"))]
  fn with_positions(&self, py: Python<'_>, positions: &Bound<'_, PyAny>) -> PyResult<Self> {
    let positions = ints::<i64>(py, "positions", positions)?
      .into_iter()
      .map(position_code)
      .collect::<PyResult<Vec<u32>>>()?;

    let readings = Readings::clone(&self.inner)
      .with_positions(positions)
      .map_err(|error| PyValueError::new_err(crate::error::with_causes(&error)))?;

    Ok(Self {
      inner: Arc::new(readings),
      frame: self.frame.clone(),
    })
  }

  /// The subjects' names, sorted as the source sorted them.
  #[getter]
  fn subjects(&self) -> Vec<String> {
    self.inner.subjects().to_vec()
  }

  /// The tasks' names.
  #[getter]
  fn tasks(&self) -> Vec<String> {
    self.inner.tasks().to_vec()
  }

  /// Each reading's subject, a position in `subjects`, as a read-only array of `uint32`.
  #[getter]
  fn subject<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(
      py,
      &self.inner,
      |readings| Ok(readings.columns().subject.as_slice()),
      &[],
    )
  }

  /// Each reading's task, a position in `tasks`, as a read-only array of `uint32`.
  #[getter]
  fn task<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |readings| Ok(readings.columns().task.as_slice()), &[])
  }

  /// Each reading's stimulus id, 0 for none, as a read-only array of `uint64`.
  #[getter]
  fn stimulus<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(
      py,
      &self.inner,
      |readings| Ok(readings.columns().stimulus.as_slice()),
      &[],
    )
  }

  /// Each reading's word count, 0 for unknown, as a read-only array of `uint32`.
  #[getter]
  fn length<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(
      py,
      &self.inner,
      |readings| Ok(readings.columns().length.as_slice()),
      &[],
    )
  }

  /// Each reading's recording position, or None when the readings have none, as a read-only array of `uint32`.
  #[getter]
  fn recording<'py>(&self, py: Python<'py>) -> PyResult<Option<NdArray<'py, u32>>> {
    self
      .inner
      .columns()
      .recording
      .as_ref()
      .map(|_| {
        array(
          py,
          &self.inner,
          |readings| Ok(readings.columns().recording.as_deref().unwrap_or(&[])),
          &[],
        )
      })
      .transpose()
  }

  /// Each reading's epoch row in the frame it came from, or None for readings that did not come from a frame.
  #[getter]
  fn rows<'py>(&self, py: Python<'py>) -> PyResult<Option<NdArray<'py, u32>>> {
    self
      .frame
      .as_ref()
      .map(|frame| array(py, frame, |frame| Ok(frame.rows.as_slice()), &[]))
      .transpose()
  }

  /// Each reading's fold role code (an index of `view.ROLES`, 255 for none), or None outside a frame.
  #[getter]
  fn roles<'py>(&self, py: Python<'py>) -> PyResult<Option<NdArray<'py, u8>>> {
    self
      .frame
      .as_ref()
      .map(|frame| array(py, frame, |frame| Ok(frame.roles.as_slice()), &[]))
      .transpose()
  }

  /// The positions of the readings in a fold role: the queries of a scoring, for `'test'`.
  ///
  /// Args:
  ///     role: `'train'`, `'validation'`, `'test'` or `'calibration'`.
  ///
  /// Returns:
  ///     Reading positions, rising, as a read-only array of `uint32`.
  ///
  /// Raises:
  ///     ValueError: Unknown role, or the readings did not come from a frame.
  fn with_role<'py>(&self, py: Python<'py>, role: Choice<Role>) -> PyResult<NdArray<'py, u32>> {
    let code = role.0 as u8;

    let frame = self
      .frame
      .as_ref()
      .ok_or_else(|| PyValueError::new_err("these readings did not come from a frame, so they have no roles"))?;

    let positions: Vec<u32> = frame
      .roles
      .iter()
      .enumerate()
      .filter(|&(_, &held)| held == code)
      .filter_map(|(position, _)| u32::try_from(position).ok())
      .collect();

    array(py, &Arc::new(positions), |positions| Ok(positions.as_slice()), &[])
  }

  /// The positions of one subject's readings.
  ///
  /// Args:
  ///     subject: The subject's name.
  ///
  /// Returns:
  ///     Reading positions, rising, as a read-only array of `uint32`.
  ///
  /// Raises:
  ///     KeyError: No such subject.
  fn rows_of<'py>(&self, py: Python<'py>, subject: &str) -> PyResult<NdArray<'py, u32>> {
    let index = self.inner.subject_index(subject).ok_or_else(|| {
      PyKeyError::new_err(format!(
        "no subject {}; the readings hold {}",
        quoted(subject),
        self.inner.subjects().join(", ")
      ))
    })?;

    let rows: Vec<u32> = self
      .inner
      .rows_of(index)
      .into_iter()
      .filter_map(|row| u32::try_from(row).ok())
      .collect();

    array(py, &Arc::new(rows), |rows| Ok(rows.as_slice()), &[])
  }

  /// The number of readings.
  fn __len__(&self) -> usize {
    self.inner.len()
  }

  /// The readings' count, subjects and tasks.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Readings({} readings, subjects={}, tasks={})",
      self.inner.len(),
      repr(py, self.inner.subjects().to_vec())?,
      repr(py, self.inner.tasks().to_vec())?
    ))
  }
}
