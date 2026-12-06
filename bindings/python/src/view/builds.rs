//! `View`'s builds of one view per call: epochs, NaN runs, masks, splits and frames, each with its `start_` twin.

use std::sync::Arc;

use pyo3::prelude::*;
use the::ir::EventKind;
use the::train::catalog::ProtocolName;
use the::view::{Containment, Policy};

use super::PyView;
use super::build::{build, epoch_spec, signal_of, split_spec, start_as};
use super::frame::PyFrame;
use super::tables::{PyEpochs, PyMasks, PyNan, PySplits};
use crate::cancel::PyCancel;
use crate::choice::Choice;
use crate::task::PyTask;

#[pymethods]
impl PyView {
  /// The epochs of an anchor event kind in a stream: built once over every recording, mapped after.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name (see `stream`).
  ///     window: `(start_ns, end_ns)` around each anchor's onset; the anchor's own extent when None.
  ///     policy: Which of the anchors sharing a parent make epochs: all (the default), the first, the largest, or all
  ///         concatenated.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded (the default) or kept (and
  ///         flagged).
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The epochs.
  ///
  /// Raises:
  ///     ViewError: The dataset lacks the capability or some recordings lack the stream; nothing was computed.
  ///
  /// Example:
  ///     >>> epochs = view.epochs('fixation', 'eeg', policy='largest')
  ///     >>> epochs.outcome
  ///     'created'
  #[pyo3(signature = (
    anchor,
    stream,
    *,
    window = None,
    policy = Choice(Policy::All),
    containment = Choice(Containment::Exclude),
    cancel = None,
  ) -> "Epochs")]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn epochs(
    &self,
    py: Python<'_>,
    anchor: Choice<EventKind>,
    stream: &str,
    window: Option<(i64, i64)>,
    policy: Choice<Policy>,
    containment: Choice<Containment>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyEpochs> {
    let spec = epoch_spec(anchor, stream, window, policy, containment);
    build(py, &self.inner, cancel, move |view| view.epochs(&spec)).map(PyEpochs::from)
  }

  /// Starts `epochs` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     window: `(start_ns, end_ns)` around each anchor's onset, or the anchor's own extent.
  ///     policy: Which of the anchors sharing a parent make epochs; `'all'` by default.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept; `'exclude'` by
  ///         default.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Epochs` `epochs` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (anchor, stream, *, window = None, policy = Choice(Policy::All), containment = Choice(Containment::Exclude), cancel = None))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_epochs(
    &self,
    py: Python<'_>,
    anchor: Choice<EventKind>,
    stream: &str,
    window: Option<(i64, i64)>,
    policy: Choice<Policy>,
    containment: Choice<Containment>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let spec = epoch_spec(anchor, stream, window, policy, containment);

    start_as::<PyEpochs, _, _>(py, &self.inner, cancel, move |view| view.epochs(&spec))
  }

  /// Where a stream's samples are NaN, as runs: found by reading each recording's samples once, then mapped.
  ///
  /// Args:
  ///     stream: The stream's name.
  ///     cancel: Stops the scan when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The NaN runs.
  ///
  /// Example:
  ///     >>> view.nan('eeg').runs.shape[1]
  ///     4
  #[pyo3(signature = (stream, *, cancel = None) -> "Nan")]
  fn nan(&self, py: Python<'_>, stream: &str, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyNan> {
    let stream = stream.to_owned();
    build(py, &self.inner, cancel, move |view| view.nan(&stream)).map(PyNan::from)
  }

  /// Starts `nan` and returns its `Task` at once: the scan runs on a Task thread.
  ///
  /// Args:
  ///     stream: The stream's name.
  ///     cancel: Stops the scan when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Nan` `nan` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (stream, *, cancel = None))]
  fn start_nan(&self, py: Python<'_>, stream: &str, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyTask> {
    let stream = stream.to_owned();

    start_as::<PyNan, _, _>(py, &self.inner, cancel, move |view| view.nan(&stream))
  }

  /// The masks over some epochs for a unit event kind.
  ///
  /// They say which units were fixated and have epochs, each epoch's NaN, and the join between units and epochs.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     unit: The unit event kind (words under fixation epochs, trials under trial epochs).
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The masks.
  ///
  /// Example:
  ///     >>> masks = view.masks(epochs, 'word')
  #[pyo3(signature = (
    epochs,
    unit,
    *,
    cancel = None,
  ) -> "Masks")]
  fn masks(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    unit: Choice<EventKind>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyMasks> {
    let (epochs, Choice(unit)) = (Arc::clone(&epochs.inner), unit);
    build(py, &self.inner, cancel, move |view| view.masks(&epochs, unit)).map(PyMasks::from)
  }

  /// Starts `masks` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     unit: The unit event kind.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Masks` `masks` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (epochs, unit, *, cancel = None))]
  fn start_masks(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    unit: Choice<EventKind>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (epochs, Choice(unit)) = (Arc::clone(&epochs.inner), unit);

    start_as::<PyMasks, _, _>(py, &self.inner, cancel, move |view| view.masks(&epochs, unit))
  }

  /// The split a protocol makes of a unit kind: which units train, validate, test or calibrate in each fold.
  ///
  /// Args:
  ///     protocol: Leave one subject out; the same on held-out stimuli; train on one task and test on another;
  ///         calibrate on some of the held-out subject's stimuli and test on the rest; hold out disjoint groups of
  ///         subjects, one model per group; or hold out stimuli every subject read, one model on every subject.
  ///     unit: The unit event kind a fold assigns roles to.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out (`loso_stimulus`, `hold_out_stimuli`) or used to calibrate
  ///         (`enrollment`), 1 to 99.
  ///     groups: How many disjoint held-out groups (`hold_out_groups`), at least 2.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The split.
  ///
  /// Example:
  ///     >>> splits = view.splits('loso', 'sentence', seed=0)
  ///     >>> len(splits.folds) == len({entry['id']['subject'] for entry in view.recordings})
  ///     True
  #[pyo3(signature = (
    protocol,
    unit,
    *,
    seed = 0,
    percent = 20,
    groups = 2,
    cancel = None,
  ) -> "Splits")]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn splits(
    &self,
    py: Python<'_>,
    protocol: Choice<ProtocolName>,
    unit: Choice<EventKind>,
    seed: u64,
    percent: u8,
    groups: u8,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PySplits> {
    let spec = split_spec(protocol, unit, seed, percent, groups);
    build(py, &self.inner, cancel, move |view| view.splits(&spec)).map(PySplits::from)
  }

  /// Starts `splits` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     protocol: How subjects, stimuli or tasks are held out.
  ///     unit: The unit event kind a fold assigns roles to.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate, 1 to 99.
  ///     groups: How many disjoint held-out groups, for `hold_out_groups`.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Splits` `splits` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (protocol, unit, *, seed = 0, percent = 20, groups = 2, cancel = None))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_splits(
    &self,
    py: Python<'_>,
    protocol: Choice<ProtocolName>,
    unit: Choice<EventKind>,
    seed: u64,
    percent: u8,
    groups: u8,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let spec = split_spec(protocol, unit, seed, percent, groups);

    start_as::<PySplits, _, _>(py, &self.inner, cancel, move |view| view.splits(&spec))
  }

  /// The frame that reads some epochs one way: kept channels, against a reference, at a rate.
  ///
  /// A neural stream keeps its neural channels; another stream keeps every channel.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     reference: `'native'` (as released), `'average'` (the common average), or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to (each once, stored); the recordings' own when None.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The frame, outside any fold (see `Frame.fold`).
  ///
  /// Raises:
  ///     ViewError: The kept channels differ between recordings, the reference is not a good kept channel, the
  ///         rates differ and no rate is given, or the rate cannot be reached.
  ///
  /// Example:
  ///     >>> frame = view.frame(epochs, reference='average', rate=250)
  ///     >>> frame.rate_hz
  ///     250.0
  #[pyo3(signature = (epochs, *, reference = "native", rate = None, cancel = None) -> "Frame")]
  fn frame(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    reference: &str,
    rate: Option<f64>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyFrame> {
    let (epochs, signal) = (Arc::clone(&epochs.inner), signal_of(reference, rate));
    build(py, &self.inner, cancel, move |view| view.frame(&epochs, &signal)).map(PyFrame::from)
  }

  /// Starts `frame` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Frame` `frame` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (epochs, *, reference = "native", rate = None, cancel = None))]
  fn start_frame(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    reference: &str,
    rate: Option<f64>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (epochs, signal) = (Arc::clone(&epochs.inner), signal_of(reference, rate));

    start_as::<PyFrame, _, _>(py, &self.inner, cancel, move |view| view.frame(&epochs, &signal))
  }
}
