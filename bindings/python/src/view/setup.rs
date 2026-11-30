//! `View.prepare` and its `start_` twin: every view of a fold set-up in one crossing.

use pyo3::prelude::*;
use the::ir::EventKind;
use the::train::catalog::ProtocolName;
use the::view::{Containment, Per, Policy};

use super::PyView;
use super::build::{build, object, start};
use super::prepare::{PyPrepared, Request, TransformName, Wanted};
use crate::cancel::PyCancel;
use crate::choice::Choice;
use crate::task::PyTask;

#[pymethods]
impl PyView {
  /// Every view of a fold set-up in one call: epochs, NaN runs, masks, split and frame, then the fit or the folds.
  ///
  /// The views that need nothing of each other are built side by side. With `fold` the frame is inside that fold and
  /// `fitted` is the transform fitted in it; with `folds` (`'all'` or fold indexes) `folds` holds each fold's frame
  /// and fit, in the order given, and `frame` is the base frame; with neither a transform is fitted in the unsplit
  /// frame. Every artifact is the one the single calls make.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     unit: The unit event kind of the masks and the split.
  ///     window: `(start_ns, end_ns)` around each anchor's onset; the anchor's own extent when None.
  ///     policy: Which of the anchors sharing a parent make epochs; `'all'` by default.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept; `'exclude'` by
  ///         default.
  ///     protocol: How the split holds subjects, stimuli or tasks out; `'loso'` by default.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate, 1 to 99.
  ///     groups: How many disjoint held-out groups, for `hold_out_groups`; 2 by default.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     fold: The one fold to put the frame in.
  ///     folds: The folds to prepare, or `'all'`.
  ///     transform: `zscore` or `euclidean`, fitted in the frame or in each fold's frame.
  ///     roles: The roles whose epochs each fit sees, as `Frame.fit` takes them.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, how far the covariance is pulled toward its mean eigenvalue, 0 to 1.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The prepared views.
  ///
  /// Raises:
  ///     ValueError: `fold` and `folds` are both given, or an argument is unknown; nothing was computed.
  ///     ViewError: A view cannot be built; the first failing view, in build order, is the one reported.
  ///
  /// Example:
  ///     >>> prepared = view.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')
  ///     >>> len(prepared.folds) == len(prepared.splits.folds)
  ///     True
  #[pyo3(signature = (
    anchor,
    stream,
    *,
    unit,
    window = None,
    policy = Choice(Policy::All),
    containment = Choice(Containment::Exclude),
    protocol = Choice(ProtocolName::Loso),
    seed = 0,
    percent = 20,
    groups = 2,
    reference = "native",
    rate = None,
    fold = None,
    folds: "typing.Iterable[int] | typing.Literal['all'] | None" = None,
    transform = None,
    roles: "Role | typing.Iterable[Role] | None" = None,
    per = None,
    shrinkage = 0.0,
    cancel = None,
  ) -> "Prepared")]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn prepare(
    &self,
    py: Python<'_>,
    anchor: Choice<EventKind>,
    stream: &str,
    unit: Choice<EventKind>,
    window: Option<(i64, i64)>,
    policy: Choice<Policy>,
    containment: Choice<Containment>,
    protocol: Choice<ProtocolName>,
    seed: u64,
    percent: u8,
    groups: u8,
    reference: &str,
    rate: Option<f64>,
    fold: Option<usize>,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<Choice<TransformName>>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<Choice<Per>>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyPrepared> {
    let request = Request::parse(&Wanted {
      anchor,
      stream,
      unit,
      window,
      policy,
      containment,
      protocol,
      seed,
      percent,
      groups,
      reference,
      rate,
      fold,
      folds,
      transform,
      roles,
      per,
      shrinkage,
    })?;

    let done = build(py, &self.inner, cancel, move |view| request.run(view))?;

    PyPrepared::of(py, done)
  }

  /// Starts `prepare` and returns its `Task` at once: every view is built on a Task thread.
  ///
  /// It takes `prepare`'s arguments and its result is `prepare`'s, from the running loop.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     unit: The unit event kind of the masks and the split.
  ///     window: `(start_ns, end_ns)` around each anchor's onset, or the anchor's own extent.
  ///     policy: Which of the anchors sharing a parent make epochs; `'all'` by default.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept; `'exclude'` by
  ///         default.
  ///     protocol: How the split holds subjects, stimuli or tasks out; `'loso'` by default.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate.
  ///     groups: How many disjoint held-out groups, for `hold_out_groups`.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     fold: The one fold to put the frame in.
  ///     folds: The folds to prepare, or `'all'`.
  ///     transform: `zscore` or `euclidean`.
  ///     roles: The roles whose epochs each fit sees.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, the covariance shrinkage.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Prepared` `prepare` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (
    anchor,
    stream,
    *,
    unit,
    window = None,
    policy = Choice(Policy::All),
    containment = Choice(Containment::Exclude),
    protocol = Choice(ProtocolName::Loso),
    seed = 0,
    percent = 20,
    groups = 2,
    reference = "native",
    rate = None,
    fold = None,
    folds = None,
    transform = None,
    roles = None,
    per = None,
    shrinkage = 0.0,
    cancel = None,
  ))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_prepare(
    &self,
    py: Python<'_>,
    anchor: Choice<EventKind>,
    stream: &str,
    unit: Choice<EventKind>,
    window: Option<(i64, i64)>,
    policy: Choice<Policy>,
    containment: Choice<Containment>,
    protocol: Choice<ProtocolName>,
    seed: u64,
    percent: u8,
    groups: u8,
    reference: &str,
    rate: Option<f64>,
    fold: Option<usize>,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<Choice<TransformName>>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<Choice<Per>>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let request = Request::parse(&Wanted {
      anchor,
      stream,
      unit,
      window,
      policy,
      containment,
      protocol,
      seed,
      percent,
      groups,
      reference,
      rate,
      fold,
      folds,
      transform,
      roles,
      per,
      shrinkage,
    })?;

    start(
      py,
      &self.inner,
      cancel,
      move |view| request.run(view),
      |py, done| object(py, PyPrepared::of(py, done)?),
    )
  }
}
