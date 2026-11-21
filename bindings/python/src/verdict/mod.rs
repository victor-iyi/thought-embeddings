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
use the::verdict::{FloorSpec, GallerySpec, MetricName, SignatureKind, VerdictError as Error};

pub(crate) use card::{PyLoso, PyScorecard};
pub(crate) use embeddings::PyEmbeddings;
pub(crate) use plans::{plan_summaries, start_plan_summaries};
pub(crate) use readings::PyReadings;
pub(crate) use records::{PyBasis, PyFloorOutcome, PyInterval, PyMetric, PyQueries, PySummary};
pub(crate) use run::{
  PyFloorSweep, PyFoldFloors, floors, floors_over_call, loso, score, start_floors, start_floors_over, start_loso,
  start_score,
};
pub(crate) use spreads::{PyLosoSummary, PySpread};
pub(crate) use stats::{binomial_tail, bootstrap, chance_rank_percentile, paired_bootstrap};

use crate::error::native_error;
use crate::store::to_py;
use crate::view::to_py_view;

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

/// The galleries `score` takes by name.
pub(crate) const GALLERY_NAMES: [&str; 4] = ["cross-reader", "cross-reader-band", "text", "text-band"];

/// The floors `score` takes by name; `length` and `signature` carry their argument after a colon.
pub(crate) const FLOOR_FORMS: &str = "length:TOL or signature:total|multiset|profile";

/// Maps a scoring error to its Python exception: store and view failures and cancellations keep their own classes.
pub(crate) fn to_py_verdict(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::View(error) => to_py_view(error),
    Error::Cancelled => to_py(the::store::StoreError::Cancelled),
    other => PyErr::new::<VerdictError, _>(other.to_string()),
  }
}

/// A gallery by its name and, for the banded ones, its tolerance in words.
///
/// # Errors
///
/// `ValueError` for an unknown name, a band without a tolerance, or a tolerance on a gallery that has no band.
pub(crate) fn gallery_spec(kind: &str, tol: Option<u32>) -> PyResult<GallerySpec> {
  match (kind, tol) {
    ("cross-reader", None) => Ok(GallerySpec::CrossReader),
    ("text", None) => Ok(GallerySpec::Text),
    ("cross-reader-band", Some(tol)) => Ok(GallerySpec::CrossReaderLengthBand { tol }),
    ("text-band", Some(tol)) => Ok(GallerySpec::TextLengthBand { tol }),
    ("cross-reader-band" | "text-band", None) => Err(PyValueError::new_err(format!(
      "the gallery {kind:?} needs a tolerance: pass tol=WORDS"
    ))),
    ("cross-reader" | "text", Some(_)) => Err(PyValueError::new_err(format!(
      "the gallery {kind:?} has no length band, so it takes no tol; use '{kind}-band' for one"
    ))),
    _ => Err(PyValueError::new_err(format!(
      "unknown gallery {kind:?}; choose one of {}",
      GALLERY_NAMES.join(", ")
    ))),
  }
}

/// A gallery's name and tolerance: the inverse of [`gallery_spec`].
pub(crate) const fn gallery_parts(spec: GallerySpec) -> (&'static str, Option<u32>) {
  match spec {
    GallerySpec::CrossReader => ("cross-reader", None),
    GallerySpec::CrossReaderLengthBand { tol } => ("cross-reader-band", Some(tol)),
    GallerySpec::Text => ("text", None),
    GallerySpec::TextLengthBand { tol } => ("text-band", Some(tol)),
  }
}

/// A floor from its name: `length:TOL` or `signature:total|multiset|profile`.
///
/// # Errors
///
/// `ValueError` naming the accepted forms.
pub(crate) fn floor_spec(text: &str) -> PyResult<FloorSpec> {
  let unknown = || PyValueError::new_err(format!("unknown floor {text:?}; use {FLOOR_FORMS}"));

  match text.split_once(':') {
    Some(("length", tol)) => tol
      .parse()
      .map(|tol| FloorSpec::Length { tol })
      .map_err(|_| PyValueError::new_err(format!("floor {text:?}: {tol:?} is not a whole number of words"))),
    Some(("signature", kind)) => SignatureKind::ALL
      .into_iter()
      .find(|known| known.to_string() == kind)
      .map(|kind| FloorSpec::Signature { kind })
      .ok_or_else(|| {
        PyValueError::new_err(format!(
          "floor {text:?}: unknown signature {kind:?}; use total, multiset or profile"
        ))
      }),
    _ => Err(unknown()),
  }
}

/// A floor's name, as [`floor_spec`] reads it back.
pub(crate) fn floor_name(spec: &FloorSpec) -> String {
  match spec {
    FloorSpec::Length { tol } => format!("length:{tol}"),
    FloorSpec::Signature { kind } => format!("signature:{kind}"),
    FloorSpec::Features { name } => format!("features:{name}"),
    FloorSpec::FeaturesToText { name, ridge } => format!("features_to_text:{name}:{ridge}"),
  }
}

/// A metric's name: `top-K`, `mrr` or `rank_percentile`.
pub(crate) fn metric_name(name: MetricName) -> String {
  match name {
    MetricName::Top(k) => format!("top-{k}"),
    MetricName::Mrr => "mrr".to_owned(),
    MetricName::RankPercentile => "rank_percentile".to_owned(),
  }
}

/// A metric from its name, or `None` when it is not one of `top-K`, `mrr` and `rank_percentile`.
pub(crate) fn parse_metric(name: &str) -> Option<MetricName> {
  match name {
    "mrr" => Some(MetricName::Mrr),
    "rank_percentile" => Some(MetricName::RankPercentile),
    other => other
      .strip_prefix("top-")
      .and_then(|k| k.parse().ok())
      .map(MetricName::Top),
  }
}
