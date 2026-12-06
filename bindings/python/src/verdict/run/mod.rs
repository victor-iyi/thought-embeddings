//! The scoring calls: [`score`] (one scorecard), [`loso`] (one per held-out subject) and [`floors`] (the brain-free
//! retrievers alone).
//!
//! Each runs on a worker thread while the caller waits, so Ctrl-C cancels it and other Python threads keep running; the
//! ranking, every floor and every bootstrap inside already use all cores.

mod calls;
mod over;
mod settings;
mod start;

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::verdict::GalleryName;

pub(crate) use self::over::{PyFloorSweep, PyFoldFloors, floors_over_call, start_floors_over};
pub(crate) use self::start::{start_floors, start_loso, start_score};

use self::calls::{FloorsCall, LosoCall, ScoreCall, cards_dict};
use super::embeddings::PyEmbeddings;
use super::{PyLoso, PyScorecard, to_py_verdict};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
use crate::store::PyStore;

/// Scores embeddings on a gallery, with every floor beside every metric.
///
/// Each query is ranked against its candidates by cosine; a query with no positive among them is excluded and counted,
/// never scored zero. The floors are brain-free retrievers (word count, sub-word signature) ranked on the same
/// queries, candidates and positives; a metric clears a floor when the paired bootstrap interval of the per-query
/// difference lies above 0. The scorer fits nothing; what the model was trained on is the caller's to say with
/// `trained_on`, and a declared training set that holds a scored subject is refused.
///
/// An embedding that is NaN or infinite is refused by default; `drop_non_finite=True` drops those queries and
/// candidates instead and the basis counts them. With a `store` the finished scorecard and each floor's ranking are
/// kept, so the same scoring again is read back.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: The subjects the model that made the vectors was trained on, as a list of names; `'undeclared'`
///         when that is not known (the basis then says so); or `'all-but-holdout'` for a checkpoint that held out
///         `holdout`. A scored query of a trained subject raises `VerdictError`.
///     gallery: What each query is ranked against: other readers of the same stimulus (`'cross-reader'`), the same
///         within a word-count band (`'cross-reader-band'`), the texts (`'text'`), or the texts in a band
///         (`'text-band'`); `'cross-reader'` by default.
///     tol: The band's half-width in words; required by the banded galleries, refused by the others.
///     holdout: Score only this subject's readings as queries (they are never their own candidates).
///     queries: Score these reading positions as queries instead, each once; not with `holdout`. Every reading when
///         neither.
///     floors: The floors, as `'length:TOL'`, `'position'`, or `'signature:total'`, `'signature:multiset'`,
///         `'signature:profile'`; when None, length 0, 1 and 2 (those narrower than a banded gallery's bin), position
///         on a reader gallery, plus each signature when the archive has piece counts.
///     seed: The bootstrap's seed; the same seed gives the same intervals on any number of threads.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     dataset: What the basis calls the dataset; the embeddings' name when None.
///     store: A store that keeps the scorecard and each floor's ranking, so the same scoring again finds them.
///     drop_non_finite: Drop queries and candidates whose vector is not finite, and count them in the basis, instead
///         of refusing them.
///     cancel: Stops the scoring when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The scorecard: top-1, top-5, top-10, MRR and rank percentile, each with its floors.
///
/// Raises:
///     ValueError: An unknown gallery or floor, a tolerance that does not fit, both `holdout` and `queries`, a
///         repeated query, or a `trained_on` that is not a list, `'undeclared'` or `'all-but-holdout'`.
///     KeyError: An unknown `holdout` subject, or a trained subject the readings lack.
///     VerdictError: A trained subject is a scored query, a vector is not finite, no query could be scored, a floor
///         cannot run on this gallery, or a text gallery has no texts.
///     KeyboardInterrupt: Ctrl-C stopped the scoring.
///
/// Example:
///     >>> card = verdict.score(embeddings, trained_on='all-but-holdout', gallery='cross-reader-band', tol=1,
///     ...                      holdout='ZAB')
///     >>> 'chance' in str(card.top1)
///     True
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on: "typing.Sequence[str] | typing.Literal['undeclared', 'all-but-holdout']",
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
) -> "Scorecard")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn score(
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
) -> PyResult<PyScorecard> {
  let call = ScoreCall::parse(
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
  )?;
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, token) = (call.body(), cancel.clone());

  let card = run_cancellable(py, "score", &cancel, to_py_verdict, move || body(&token))?;

  Ok(PyScorecard { inner: Arc::new(card) })
}

/// Scores each subject in turn as the held-out one, and summarises the folds.
///
/// Every fold ranks that subject's readings against everyone else's, so each scorecard is a held-out result; the
/// summary gives each metric's mean, deviation and range over the folds, and in how many top-1 beats chance. With a
/// `store` each finished fold is kept, so a sweep that is stopped (Ctrl-C, a failure) resumes at its next fold when
/// called again with the same arguments.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: As `score`; `'all-but-holdout'` leaves out each fold's own subject, which suits one archive made
///         by a checkpoint per fold only when the archive holds that fold's checkpoint.
///     gallery: As `score`.
///     tol: As `score`.
///     subjects: The subjects to hold out, each once, in order; every subject of the readings when None.
///     floors: As `score`.
///     seed: As `score`.
///     resamples: As `score`.
///     level: As `score`.
///     dataset: As `score`.
///     store: As `score`.
///     drop_non_finite: As `score`.
///     cancel: As `score`.
///
/// Returns:
///     The folds' scorecards by subject, and their summary.
///
/// Raises:
///     ValueError: As `score`, or a repeated subject.
///     KeyError: A subject the readings do not hold.
///     VerdictError: As `score`, or the folds were not scored on one basis.
///     KeyboardInterrupt: Ctrl-C stopped the sweep.
///
/// Example:
///     >>> sweep = verdict.loso(embeddings, trained_on='undeclared')
///     >>> sweep.summary.folds == len(sweep)
///     True
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on: "typing.Sequence[str] | typing.Literal['undeclared', 'all-but-holdout']",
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
) -> "Loso")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn loso(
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
) -> PyResult<PyLoso> {
  let call = LosoCall::parse(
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
  )?;
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, token) = (call.body(), cancel.clone());

  let (folds, summary) = run_cancellable(py, "loso", &cancel, to_py_verdict, move || body(&token))?;

  Ok(PyLoso { folds, summary })
}

/// Scores the brain-free floors alone, each as a scorecard of its own, on the gallery a scoring would use.
///
/// A floor is a retriever that knows only a word count or a sub-word signature. Its scorecard has the same queries,
/// candidates and positives as `score` on the same arguments, so a model has to beat it on that basis. With a
/// `store` each floor's ranking is kept, and found there by a later `score` or `floors` on the same gallery.
///
/// Args:
///     embeddings: The readings (and piece counts) to build the floors from; the vectors are read only to drop
///         non-finite ones.
///     gallery: As `score`.
///     tol: As `score`.
///     holdout: As `score`.
///     queries: As `score`.
///     floors: As `score`.
///     seed: As `score`.
///     resamples: As `score`.
///     level: As `score`.
///     dataset: As `score`.
///     store: As `score`.
///     drop_non_finite: Build the gallery without the non-finite vectors, as a `score` with the same flag does, so
///         the floors stay on the model's basis.
///     cancel: As `score`.
///
/// Returns:
///     Each floor's scorecard, by the floor's name (`'length:0'`, `'signature:total'`, ...).
///
/// Raises:
///     ValueError: As `score`.
///     VerdictError: Nothing to score, or a floor cannot run on this gallery.
///     KeyboardInterrupt: Ctrl-C stopped the scoring.
///
/// Example:
///     >>> cards = verdict.floors(embeddings, holdout='ZAB')
///     >>> sorted(cards)[0]
///     'length:0'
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
) -> "dict[str, Scorecard]")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn floors<'py>(
  py: Python<'py>,
  embeddings: &PyEmbeddings,
  gallery: Choice<GalleryName>,
  tol: Option<u32>,
  holdout: Option<&str>,
  queries: Option<&Bound<'py, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Bound<'py, PyDict>> {
  let call = FloorsCall::parse(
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
  )?;
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, token) = (call.body(), cancel.clone());

  let cards = run_cancellable(py, "floors", &cancel, to_py_verdict, move || body(&token))?;

  cards_dict(py, cards)
}
