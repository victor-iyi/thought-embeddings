//! The `verdict` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Embeddings scored on a gallery, every metric carrying its interval, chance, basis and brain-free floors.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod verdict {
  /// What each query is ranked against, as `score` takes it.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Gallery: crate::choice::Alias<the::verdict::GalleryName> = crate::choice::Alias::NEW;
  /// What counts as a hit in a scoring.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Positives: crate::choice::Alias<the::verdict::Positives> = crate::choice::Alias::NEW;
  /// What was fitted before a scoring, by the tag its basis stores.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const FitKind: crate::choice::Alias<crate::verdict::FitKind> = crate::choice::Alias::NEW;
  /// What the caller declared a model was trained on, by the tag its basis stores.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ModelFitKind: crate::choice::Alias<crate::verdict::ModelFitKind> = crate::choice::Alias::NEW;
  /// What the presentation order of a reader gallery's queries lets a number mean, by the tag its basis stores.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const PresentationOrder: crate::choice::Alias<crate::verdict::PresentationOrder> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::verdict::{
    PyBasis, PyEmbeddings, PyFloorOutcome, PyFloorSweep, PyFoldFloors, PyInterval, PyLoso, PyLosoSummary, PyMetric,
    PyQueries, PyReadings, PyScorecard, PySpread, PySummary, VerdictError, binomial_tail, bootstrap,
    chance_rank_percentile, floors, floors_over_call, loso, paired_bootstrap, plan_summaries, score, start_floors,
    start_floors_over, start_loso, start_plan_summaries, start_score,
  };

  /// The galleries `score` takes: `cross-reader`, `cross-reader-band`, `text`, `text-band`.
  #[pymodule_export]
  const GALLERIES: crate::choice::Names<the::verdict::GalleryName> = crate::choice::Names::ALL;
  /// The metrics a scorecard holds, in order.
  #[pymodule_export]
  const METRICS: [&str; 5] = ["top-1", "top-5", "top-10", "mrr", "rank_percentile"];
}
