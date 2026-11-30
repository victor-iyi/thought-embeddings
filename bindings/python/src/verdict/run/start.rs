//! The `start_` twins of the scoring calls: each takes its call's arguments and runs the same body on a Task thread.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::verdict::GalleryName;

use super::calls::{FloorsCall, LosoCall, ScoreCall, cards_dict};
use crate::cancel::{PyCancel, job_cancel};
use crate::choice::Choice;
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};
use crate::verdict::embeddings::PyEmbeddings;
use crate::verdict::{PyLoso, PyScorecard, to_py_verdict};

/// Starts `score` and returns its `Task` at once: the scoring runs on a Task thread.
///
/// It takes `score`'s arguments and its result is `score`'s, from the running loop.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: The subjects the model was trained on, `'undeclared'` or `'all-but-holdout'`, as `score` takes it.
///     gallery: What each query is ranked against.
///     tol: The band's half-width in words, for the banded galleries.
///     holdout: Score only this subject's readings as queries.
///     queries: Score these reading positions as queries instead.
///     floors: The floors to score beside the metrics, by name (`'length:TOL'`, `'position'`, `'signature:KIND'`).
///     seed: The bootstrap's seed.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     dataset: What the basis calls the dataset.
///     store: A store that keeps the scorecard and each floor's ranking.
///     drop_non_finite: Drop queries and candidates whose vector is not finite, and count them in the basis.
///     cancel: Stops the scoring when fired.
///
/// Returns:
///     The Task, whose result is the `Scorecard` `score` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on,
  gallery = Choice(GalleryName::CrossReader),
  tol = None,
  holdout = None,
  queries: "numpy.typing.ArrayLike | None" = None,
  floors: "typing.Sequence[str] | None" = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
  cancel = None,
))]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn start_score(
  py: Python<'_>,
  embeddings: &PyEmbeddings,
  trained_on: &Bound<'_, PyAny>,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  holdout: Option<&str>,
  queries: Option<&Bound<'_, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = ScoreCall::parse(
    py,
    embeddings,
    trained_on,
    gallery.0,
    tol,
    holdout,
    queries,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?
  .body();

  start_thread(py, "score", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let card = body(cancel).map_err(to_py_verdict)?;

    Ok(Box::new(move |py| {
      Ok(Py::new(py, PyScorecard { inner: Arc::new(card) })?.into_any())
    }))
  })
}

/// Starts `loso` and returns its `Task` at once: the sweep runs on a Task thread.
///
/// It takes `loso`'s arguments and its result is `loso`'s, from the running loop.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: The subjects the model was trained on, as `loso` takes it.
///     gallery: What each query is ranked against.
///     tol: The band's half-width in words, for the banded galleries.
///     subjects: The subjects to hold out, each once, in order.
///     floors: The floors to score beside the metrics, by name (`'length:TOL'`, `'position'`, `'signature:KIND'`).
///     seed: The bootstrap's seed.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     dataset: What the basis calls the dataset.
///     store: A store that keeps each finished fold.
///     drop_non_finite: Drop queries and candidates whose vector is not finite, and count them in the basis.
///     cancel: Stops the sweep when fired.
///
/// Returns:
///     The Task, whose result is the `Loso` `loso` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on,
  gallery = Choice(GalleryName::CrossReader),
  tol = None,
  subjects: "typing.Sequence[str] | None" = None,
  floors: "typing.Sequence[str] | None" = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
  cancel = None,
))]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn start_loso(
  py: Python<'_>,
  embeddings: &PyEmbeddings,
  trained_on: &Bound<'_, PyAny>,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  subjects: Option<Vec<String>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = LosoCall::parse(
    embeddings,
    trained_on,
    gallery.0,
    tol,
    subjects,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?
  .body();

  start_thread(py, "loso", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let (folds, summary) = body(cancel).map_err(to_py_verdict)?;

    Ok(Box::new(move |py| {
      Ok(Py::new(py, PyLoso { folds, summary })?.into_any())
    }))
  })
}

/// Starts `floors` and returns its `Task` at once: the floors are scored on a Task thread.
///
/// It takes `floors`' arguments and its result is `floors`', from the running loop.
///
/// Args:
///     embeddings: The readings (and piece counts) to build the floors from.
///     gallery: What each query is ranked against.
///     tol: The band's half-width in words, for the banded galleries.
///     holdout: Score only this subject's readings as queries.
///     queries: Score these reading positions as queries instead.
///     floors: The floors to score, by name (`'length:TOL'`, `'position'`, `'signature:KIND'`).
///     seed: The bootstrap's seed.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     dataset: What the basis calls the dataset.
///     store: A store that keeps each floor's ranking.
///     drop_non_finite: Build the gallery without the non-finite vectors.
///     cancel: Stops the scoring when fired.
///
/// Returns:
///     The Task, whose result is the dict of scorecards `floors` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  gallery = Choice(GalleryName::CrossReader),
  tol = None,
  holdout = None,
  queries: "numpy.typing.ArrayLike | None" = None,
  floors: "typing.Sequence[str] | None" = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
  cancel = None,
))]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn start_floors(
  py: Python<'_>,
  embeddings: &PyEmbeddings,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  holdout: Option<&str>,
  queries: Option<&Bound<'_, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = FloorsCall::parse(
    py,
    embeddings,
    gallery.0,
    tol,
    holdout,
    queries,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?
  .body();

  start_thread(py, "floors", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let cards = body(cancel).map_err(to_py_verdict)?;

    Ok(Box::new(move |py| {
      let out: Bound<'_, PyDict> = cards_dict(py, cards)?;

      Ok(out.into_any().unbind())
    }))
  })
}
