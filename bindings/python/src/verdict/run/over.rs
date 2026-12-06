//! `verdict.floors_over`: the brain-free floors of a view's folds in one call, and the records it returns.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::type_object::PyTypeInfo;
use pyo3::types::{PyDict, PyTuple};
use the::store::{Cancel, Outcome, Store};
use the::verdict::{
  Bootstrap, Fit, FloorInputs, FloorSpec, FloorSweep, FloorsOver, FoldFloors, GalleryName, GallerySpec, LosoSummary,
  ModelFit, Scorecard, ScoringContext, VerdictError as Error, floors_over,
};
use the::view::{Frame, Masks, Splits, View};

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::{Choice, PyChoice};
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};
use crate::verdict::spreads::PyLosoSummary;
use crate::verdict::{PyScorecard, floor_name, floor_spec, gallery_spec, to_py_verdict};
use crate::view::{Asked, PyFrame, PyMasks, PySplits, PyView, Typed, dict_hint, folds_of, tuple_hint};

tuple_hint!(FoldFloorsHint, <PyFoldFloors as PyTypeInfo>::TYPE_HINT);
tuple_hint!(OutcomesHint, <Outcome as PyChoice>::HINT);
dict_hint!(ScorecardsHint, <PyScorecard as PyTypeInfo>::TYPE_HINT);
dict_hint!(SummariesHint, <PyLosoSummary as PyTypeInfo>::TYPE_HINT);

/// One fold's floors: each floor's card and how its ranking was obtained.
///
/// Example:
///     >>> sweep = verdict.floors_over(view, frame, masks, splits, store=store, folds=[0])
///     >>> fold = sweep.folds[0]
///     >>> fold.held_out, sorted(fold.cards)[0], fold.hits + fold.made == len(fold.cards)
///     ('S1', 'length:0', True)
#[pyclass(name = "FoldFloors", module = "thought_embeddings.verdict", frozen)]
pub(crate) struct PyFoldFloors {
  /// The fold's row in the splits.
  fold: usize,
  /// The held-out subject.
  held_out: String,
  /// The key of the readings artifact the floors are keyed on, as hex.
  readings: String,
  /// Each floor's name and card, in the order asked.
  cards: Vec<(String, Arc<Scorecard>)>,
  /// How each floor's ranking was obtained, in the same order.
  outcomes: Vec<Outcome>,
  /// Floors found in the store.
  hits: usize,
  /// Floors ranked and stored by this call.
  made: usize,
}

impl PyFoldFloors {
  /// The Python record of one fold.
  fn of(fold: FoldFloors) -> Self {
    Self {
      fold: fold.fold,
      held_out: fold.held_out,
      readings: fold.readings.to_hex(),
      cards: fold
        .cards
        .into_iter()
        .map(|(spec, card)| (floor_name(&spec), Arc::new(card)))
        .collect(),
      outcomes: fold.outcomes,
      hits: fold.hits,
      made: fold.made,
    }
  }
}

#[pymethods]
impl PyFoldFloors {
  /// The fold's row in the splits.
  #[getter]
  fn fold(&self) -> usize {
    self.fold
  }

  /// The held-out subject, whose readings are the queries.
  #[getter]
  fn held_out(&self) -> &str {
    &self.held_out
  }

  /// The key of the readings artifact the floors are keyed on, as 64 hex characters.
  #[getter]
  fn readings(&self) -> &str {
    &self.readings
  }

  /// Each floor's scorecard, by the floor's name (`'length:0'`, `'signature:total'`, ...), in the order asked.
  #[getter]
  fn cards<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, ScorecardsHint>> {
    let cards = PyDict::new(py);

    for (name, card) in &self.cards {
      cards.set_item(
        name,
        PyScorecard {
          inner: Arc::clone(card),
        },
      )?;
    }

    Ok(Typed::new(cards.into_any()))
  }

  /// How each floor's ranking was obtained, in the order of `cards`.
  ///
  /// Each is `'hit'`, `'created'`, `'fetched'` or `'raced'`.
  #[getter]
  fn outcomes<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, OutcomesHint>> {
    Ok(Typed::new(
      PyTuple::new(py, self.outcomes.iter().copied().map(Choice))?.into_any(),
    ))
  }

  /// How many floors were found in the store.
  #[getter]
  fn hits(&self) -> usize {
    self.hits
  }

  /// How many floors this call ranked and stored.
  #[getter]
  fn made(&self) -> usize {
    self.made
  }

  /// The fold as Python would describe it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "FoldFloors(fold={}, held_out={:?}, floors={}, hits={}, made={})",
      self.fold,
      self.held_out,
      self.cards.len(),
      self.hits,
      self.made
    )
  }
}

/// Every fold's floors, and each floor's spread over the folds when more than one ran.
///
/// Example:
///     >>> sweep = verdict.floors_over(view, frame, masks, splits, store=store)
///     >>> len(sweep.folds), sorted(sweep.spreads)[0]
///     (5, 'length:0')
#[pyclass(name = "FloorSweep", module = "thought_embeddings.verdict", frozen)]
pub(crate) struct PyFloorSweep {
  /// The folds, in the order asked.
  folds: Vec<Py<PyFoldFloors>>,
  /// Each floor's name and spread over the folds; empty for a single fold.
  spreads: Vec<(String, LosoSummary)>,
}

impl PyFloorSweep {
  /// The Python record of a sweep, built under the interpreter.
  ///
  /// # Errors
  ///
  /// Whatever creating the fold objects raises.
  fn of(py: Python<'_>, sweep: FloorSweep) -> PyResult<Self> {
    Ok(Self {
      folds: sweep
        .folds
        .into_iter()
        .map(|fold| Py::new(py, PyFoldFloors::of(fold)))
        .collect::<PyResult<_>>()?,
      spreads: sweep
        .spreads
        .into_iter()
        .map(|(spec, summary)| (floor_name(&spec), summary))
        .collect(),
    })
  }
}

#[pymethods]
impl PyFloorSweep {
  /// Each fold's floors, in the order asked.
  #[getter]
  fn folds<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, FoldFloorsHint>> {
    let folds: Vec<Py<PyFoldFloors>> = self.folds.iter().map(|fold| fold.clone_ref(py)).collect();

    Ok(Typed::new(PyTuple::new(py, folds)?.into_any()))
  }

  /// Each floor's summary over the folds, by the floor's name; empty when one fold ran.
  #[getter]
  fn spreads<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, SummariesHint>> {
    let spreads = PyDict::new(py);

    for (name, summary) in &self.spreads {
      spreads.set_item(name, PyLosoSummary::new(summary.clone()))?;
    }

    Ok(Typed::new(spreads.into_any()))
  }

  /// The sweep as Python would describe it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!("FloorSweep(folds={}, spreads={})", self.folds.len(), self.spreads.len())
  }
}

/// What `floors_over` was asked, parsed before any work.
struct Sweep {
  /// The store the floors are kept in.
  store: Store,
  /// The view.
  view: Arc<View>,
  /// The frame before any fold.
  frame: Arc<Frame>,
  /// The masks a fold is made with.
  masks: Arc<Masks>,
  /// The split whose rows are the folds.
  splits: Arc<Splits>,
  /// The gallery.
  gallery: GallerySpec,
  /// The folds.
  folds: Asked,
  /// The floors; the defaults for the gallery when `None`.
  floors: Option<Vec<FloorSpec>>,
  /// The bootstrap.
  bootstrap: Bootstrap,
}

impl Sweep {
  /// The sweep the arguments describe.
  ///
  /// # Errors
  ///
  /// `ValueError` for an unknown gallery, floor or fold list, a tolerance that does not fit the gallery, no
  /// resamples, or a level outside (0, 1).
  #[expect(clippy::too_many_arguments, reason = "one parameter per keyword of the Python call")]
  fn parse(
    view: &PyView,
    frame: &PyFrame,
    masks: &PyMasks,
    splits: &PySplits,
    store: &PyStore,
    gallery: GalleryName,
    tol: Option<u32>,
    folds: Option<&Bound<'_, PyAny>>,
    floors: Option<Vec<String>>,
    seed: u64,
    resamples: u32,
    level: f64,
  ) -> PyResult<Self> {
    if resamples == 0 {
      return Err(PyValueError::new_err("resamples must be at least 1"));
    }

    if !(level > 0.0 && level < 1.0) {
      return Err(PyValueError::new_err(format!("level must lie in (0, 1), not {level}")));
    }

    Ok(Self {
      store: store.inner.clone(),
      view: Arc::clone(&view.inner),
      frame: Arc::clone(&frame.inner),
      masks: Arc::clone(&masks.inner),
      splits: Arc::clone(&splits.inner),
      gallery: gallery_spec(gallery, tol)?,
      folds: folds_of(folds)?.unwrap_or(Asked::All),
      floors: floors
        .map(|names| names.iter().map(|name| floor_spec(name)).collect::<PyResult<Vec<_>>>())
        .transpose()?,
      bootstrap: Bootstrap { resamples, level, seed },
    })
  }

  /// The body of `floors_over` and `start_floors_over`: the folds' floors through the store under the call's token.
  fn body(self) -> impl FnOnce(&Cancel) -> Result<FloorSweep, Error> + Send + 'static {
    move |cancel: &Cancel| {
      // Both poll the call's token, so a fired one stops the preparing of the next fold as well as the ranking.
      let view = self.view.cancelled_by(cancel);
      let base = Frame::clone(&self.frame).with_cancel(cancel.clone());

      let floors = self
        .floors
        .unwrap_or_else(|| FloorSpec::defaults_for(self.gallery, &FloorInputs::default()));

      let context = ScoringContext {
        dataset: view.dataset().index().card.id.to_string(),
        bootstrap: self.bootstrap,
        fit: Fit::None,
        model: ModelFit::Undeclared,
      };

      let request = FloorsOver {
        view: &view,
        base: &base,
        masks: &self.masks,
        splits: &self.splits,
        gallery: self.gallery,
        floors: &floors,
        context: &context,
        lookahead: true,
      };

      let folds = self.folds.resolve(&self.splits);

      // No progress callback: calling Python from here would attach the interpreter on the worker.
      floors_over(&self.store, &request, &folds, cancel, &mut |_| {})
    }
  }
}

/// The brain-free floors of a view's folds, fold by fold through the store, in one call.
///
/// Each fold's held-out readings are ranked by every floor on the gallery, with the next fold prepared while the
/// current one ranks; a floor already in the store is found, never ranked again. `frame` is the frame before any fold:
/// each fold is derived from it with `masks` and `splits`.
///
/// Args:
///     view: The view the frame was made from.
///     frame: The frame before any fold.
///     masks: The masks a fold is made with, of the split's unit kind.
///     splits: The leave-one-subject-out split whose rows are the folds.
///     store: The store that keeps each floor's ranking and the readings behind it.
///     gallery: What each query is ranked against, as `score` takes it; `'cross-reader'` by default.
///     tol: The band's half-width in words; required by the banded galleries, refused by the others.
///     folds: The folds to take, as rows of the split, in order; `'all'`, or None, is every fold.
///     floors: The floors, as `'length:TOL'`, `'position'`, or `'signature:total'`, `'signature:multiset'`,
///         `'signature:profile'`; the defaults for the gallery (length at 0, 1 and 2, position on a reader gallery,
///         the signatures when the pieces are known) when None.
///     seed: The bootstrap's seed.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     cancel: Stops the call when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     Every fold's floors, and each floor's spread over the folds when more than one ran.
///
/// Raises:
///     ValueError: An unknown gallery, floor or fold list, or a tolerance that does not fit the gallery.
///     VerdictError: A fold cannot be made or its readings read, no query could be scored, or a floor cannot run on
///         this gallery.
///     ViewError: A fold does not exist.
///     StoreError: The store failed, or the call was stopped.
///     KeyboardInterrupt: Ctrl-C stopped the sweep.
///
/// Example:
///     >>> sweep = verdict.floors_over(view, frame, masks, splits, store=store)
///     >>> sweep.folds[0].held_out
///     'S1'
#[pyfunction]
#[pyo3(signature = (
  view,
  frame,
  masks,
  splits,
  *,
  store,
  gallery = Choice(GalleryName::CrossReader),
  tol = None,
  folds: "typing.Iterable[int] | typing.Literal['all'] | None" = None,
  floors: "typing.Sequence[str] | None" = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  cancel = None,
) -> "FloorSweep")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
#[pyo3(name = "floors_over")]
pub(crate) fn floors_over_call(
  py: Python<'_>,
  view: &PyView,
  frame: &PyFrame,
  masks: &PyMasks,
  splits: &PySplits,
  store: &PyStore,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  folds: Option<&Bound<'_, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyFloorSweep> {
  let sweep = Sweep::parse(
    view, frame, masks, splits, store, gallery.0, tol, folds, floors, seed, resamples, level,
  )?;
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (sweep.body(), cancel.clone());

  let made = run_cancellable(py, "floors-over", &cancel, to_py_verdict, move || body(&watch))?;

  PyFloorSweep::of(py, made)
}

/// Starts `floors_over` and returns its `Task` at once: the folds are ranked on a Task thread.
///
/// It takes `floors_over`'s arguments and its result is `floors_over`'s, from the running loop.
///
/// Args:
///     view: The view the frame was made from.
///     frame: The frame before any fold.
///     masks: The masks a fold is made with.
///     splits: The split whose rows are the folds.
///     store: The store that keeps each floor's ranking.
///     gallery: What each query is ranked against.
///     tol: The band's half-width in words, for the banded galleries.
///     folds: The folds to take, or `'all'`.
///     floors: The floors (`'length:TOL'`, `'position'`, `'signature:KIND'`), or the defaults for the gallery.
///     seed: The bootstrap's seed.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     cancel: Stops the call when fired.
///
/// Returns:
///     The Task, whose result is the `FloorSweep` `floors_over` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  view,
  frame,
  masks,
  splits,
  *,
  store,
  gallery = Choice(GalleryName::CrossReader),
  tol = None,
  folds = None,
  floors = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  cancel = None,
))]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn start_floors_over(
  py: Python<'_>,
  view: &PyView,
  frame: &PyFrame,
  masks: &PyMasks,
  splits: &PySplits,
  store: &PyStore,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  folds: Option<&Bound<'_, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = Sweep::parse(
    view, frame, masks, splits, store, gallery.0, tol, folds, floors, seed, resamples, level,
  )?
  .body();

  start_thread(py, "floors-over", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let made = body(cancel).map_err(to_py_verdict)?;

    Ok(Box::new(move |py| {
      Ok(Py::new(py, PyFloorSweep::of(py, made)?)?.into_any())
    }))
  })
}
