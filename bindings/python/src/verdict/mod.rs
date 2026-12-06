//! `thought_embeddings.verdict`: embeddings scored on a gallery, with every floor beside every metric.
//!
//! Wraps the Rust crate `the-verdict`. A metric is never a bare number: [`records::PyMetric`] carries its interval,
//! chance level, binomial tail, basis and floors, and its `repr` and `str` print all of them. Arrays go out as
//! read-only NumPy views of Rust memory; the long calls release the interpreter and stop on Ctrl-C.

mod card;
mod embeddings;
mod plans;
mod readings;
mod record;
mod records;
mod run;
mod spreads;
mod stats;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::verdict::{
  BandMismatch, FloorNameError, FloorSpec, GalleryName, GallerySpec, MetricName, VerdictError as Error,
};

pub(crate) use card::{PyLoso, PyScorecard};
pub(crate) use embeddings::PyEmbeddings;
pub(crate) use plans::{plan_summaries, start_plan_summaries};
pub(crate) use readings::PyReadings;
pub(crate) use records::{
  FitKind, ModelFitKind, PresentationOrder, PyBasis, PyFloorOutcome, PyInterval, PyMetric, PyQueries, PySummary,
};
pub(crate) use run::{
  PyFloorSweep, PyFoldFloors, floors, floors_over_call, loso, score, start_floors, start_floors_over, start_loso,
  start_score,
};
pub(crate) use spreads::{PyLosoSummary, PySpread};
pub(crate) use stats::{binomial_tail, bootstrap, chance_rank_percentile, paired_bootstrap};

use crate::error::native_error;
use crate::store::to_py;
use crate::view::{record_hint, to_py_view};

// Each record class's `to_dict` is typed by the `TypedDict` of `thought_embeddings.verdict` that mirrors its Rust
// record, so a reader of the dict sees its keys and their types.
record_hint!(IntervalHint, "thought_embeddings.verdict", "IntervalRecord");
record_hint!(QueriesHint, "thought_embeddings.verdict", "QueriesRecord");
record_hint!(SummaryHint, "thought_embeddings.verdict", "SummaryRecord");
record_hint!(BasisHint, "thought_embeddings.verdict", "BasisRecord");
record_hint!(FloorOutcomeHint, "thought_embeddings.verdict", "FloorOutcomeRecord");
record_hint!(MetricHint, "thought_embeddings.verdict", "MetricRecord");
record_hint!(SpreadHint, "thought_embeddings.verdict", "SpreadRecord");
record_hint!(LosoSummaryHint, "thought_embeddings.verdict", "LosoSummaryRecord");
record_hint!(ScorecardHint, "thought_embeddings.verdict", "ScorecardRecord");
record_hint!(LosoHint, "thought_embeddings.verdict", "LosoRecord");

native_error! {
  /// An error raised by a scoring that cannot go on.
  ///
  /// Raised for readings that do not fit together, a gallery that cannot be built, a floor that cannot run, nothing
  /// left to score, or an archive that does not read.
  ///
  /// Store and view failures raise `StoreError` and `ViewError` instead; a bad argument raises `ValueError`.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     verdict.Embeddings.load('missing.npz')
  ///     ... except verdict.VerdictError as error:
  ///     ...     print(type(error).__name__)
  ///     VerdictError
  VerdictError in "thought_embeddings.verdict";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(VerdictError('no query could be scored'))
  ///     'no query could be scored'
  new;

  /// The scoring's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a scoring error to its Python exception: store and view failures and cancellations keep their own classes.
pub(crate) fn to_py_verdict(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::View(error) => to_py_view(error),
    Error::Cancelled => to_py(the::store::StoreError::Cancelled),
    other => PyErr::new::<VerdictError, _>(crate::error::with_causes(&other)),
  }
}

/// A gallery by its name and, for the banded ones, its tolerance in words.
///
/// # Errors
///
/// `ValueError` for a band without a tolerance, or a tolerance on a gallery that has no band; an unknown name is
/// refused earlier, where [`Choice`](crate::choice::Choice) reads the argument.
///
/// # Examples
///
/// Shown in use by `verdict.score(..., gallery='text-band')`, which `tests/verdict/test_verdict.py` calls without a
/// `tol` to see the `ValueError`.
pub(crate) fn gallery_spec(name: GalleryName, tol: Option<u32>) -> PyResult<GallerySpec> {
  let kind = name.name();

  name.spec(tol).map_err(|error| {
    PyValueError::new_err(match error {
      BandMismatch::NeedsTolerance(_) => format!("the gallery '{kind}' needs a tolerance: pass tol=WORDS"),
      BandMismatch::NoBand(_) => {
        format!("the gallery '{kind}' has no length band, so it takes no tol; use '{kind}-band' for one")
      }
    })
  })
}

/// A floor from its name: `length:TOL`, `position` or `signature:total|multiset|profile`.
///
/// # Errors
///
/// `ValueError` naming the accepted forms.
pub(crate) fn floor_spec(text: &str) -> PyResult<FloorSpec> {
  text
    .parse()
    .map_err(|error: FloorNameError| PyValueError::new_err(crate::error::with_causes(&error)))
}

/// A floor's name, as [`floor_spec`] reads it back.
pub(crate) fn floor_name(spec: &FloorSpec) -> String {
  spec.name()
}

/// A metric's name: `top-K`, `mrr` or `rank_percentile`.
pub(crate) fn metric_name(name: MetricName) -> String {
  name.name().into_owned()
}

/// A metric from its name, or `None` when it is not one of `top-K`, `mrr` and `rank_percentile`.
pub(crate) fn parse_metric(name: &str) -> Option<MetricName> {
  name.parse().ok()
}
