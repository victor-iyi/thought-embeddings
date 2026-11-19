//! # the-verdict
//!
//! Scores embeddings from any source (a model, a Python `.npz`, a fixture) on any dataset. Its core takes plain
//! arrays, and no gallery, floor or statistic names a dataset.
//!
//! - [`Readings`]: the queries and candidates, one row per reading or trial (subject, task, stimulus, length).
//! - [`Gallery`]: what each query is ranked against ([`GallerySpec`]: other readers of the same stimulus, or the
//!   texts, either whole or in a word-count band), with a key that digests everything it ranks.
//! - [`rank`]: every query through [`first_hit_under_ties`], which breaks ties uniformly in expectation, with scores
//!   from a [`ScoreSource`] ([`Cosine`] in blocks of f64 products, or a [`Precomputed`] matrix). A query without a
//!   positive is excluded and counted, never scored zero.
//! - [`Metric`]: a value that travels with its interval, chance level, binomial tail, [`Basis`] (dataset, gallery,
//!   positives, denominator, query counts, candidates, fit) and floors; printing it prints all of them.
//! - Floors ([`FloorSpec`]): brain-free retrievers (length, sub-word signatures, brain-free features) ranked on the
//!   same gallery, positives and queries, and cleared only when the paired interval of the per-query difference lies
//!   above 0.
//! - Statistics: a counter-based RNG ([`draw`]), so bootstrap ([`bootstrap_ci`]) and permutation tests give the same
//!   numbers on any number of threads; exact binomial tails ([`binomial_tail`], and [`binomial_tail_python`] to
//!   reproduce reported numbers); a [`LosoSummary`] of a leave-one-subject-out sweep.
//! - [`Npz`] and [`NpzReadings`]: reading `np.savez` archives without Python.
//! - [`Readings::from_frame`] ([`FrameReadings`], [`Selection`]): the readings of a view's folded frame and the queries
//!   a fold selects, and [`frame_readings`] and [`FloorCache`]: the readings and each floor's ranking kept in the store
//!   once, keyed on what they were made from, so a rerun finds them.
//! - [`Readings::from_units`] ([`UnitReadings`], [`unit_readings`]): one reading per unit (a subject's reading of a
//!   sentence, or a trial), named by its unit row; [`gaze_features`]: what gaze alone says about each, the input of
//!   the gaze floor ([`FloorSpec::Features`] on reader galleries, [`FloorSpec::FeaturesToText`] on text galleries).
//! - [`length_probe`]: how much of the word count an embedding carries, beside a permuted control.
//! - [`artifacts::text`] and [`artifacts::report`]: the layouts of the text vectors, the piece counts and a held-out
//!   report, written and read in one place; [`plan_summary`]: a plan's leave-one-subject-out summary per arm and
//!   seed, read from its reports.
//!
//! **Status:** built in phase 2. Its gate passed: on a real checkpoint's embeddings of ZuCo 1.0, every number the
//! Python reference computes is reproduced exactly when both rank the same scores.
//!
//! # Examples
//!
//! ```
//! use the_store::Cancel;
//! use the_verdict::{
//!   Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, ReadingColumns, Readings,
//!   ScoringContext, evaluate,
//! };
//!
//! // A trial gallery: two subjects imagine three classes twice each; the class label is the stimulus.
//! let readings = Readings::new(ReadingColumns {
//!   subjects: vec!["P1".into(), "P2".into()],
//!   tasks: vec!["imagine".into()],
//!   subject: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
//!   task: vec![0; 12],
//!   stimulus: vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
//!   length: vec![0; 12],
//!   recording: None,
//! })?;
//! let mut values = vec![0.0; 12 * 3];
//! for row in 0..12 {
//!   values[row * 3 + row % 3] = 1.0;
//! }
//! let embeddings = Embeddings::new(values, 3)?;
//!
//! let queries = readings.rows_of(readings.subject_index("P1").ok_or("P1")?);
//! let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &queries, &readings.all_rows())?;
//! let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
//! let context = ScoringContext { dataset: "synthetic trials".into(), ..ScoringContext::default() };
//! let floors = FloorSpec::defaults(&FloorInputs::default());
//!
//! let card = evaluate(&gallery, &readings, &cosine, &floors, &FloorInputs::default(), &context, &Cancel::new())?;
//! let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;
//!
//! assert_eq!(top1.value, 1.0);
//! assert!((top1.chance - 1.0 / 3.0).abs() < 1e-12, "two positives among six candidates");
//! assert!(top1.to_string().contains("synthetic trials"), "the basis prints with the number");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod artifacts;
mod error;
mod fit;
mod floor;
mod frames;
mod gallery;
mod kernel;
mod loso;
mod metric;
mod npz;
mod probe;
mod rank;
mod readings;
mod score;
mod scorecard;
mod stats;

pub use artifacts::{
  CachedFloor, CachedFloors, CachedScorecard, FLOOR_VERSION, FloorCache, READINGS_VERSION, SCORECARD_VERSION,
  ScorecardRequest, StoredReadings, StoredUnitReadings, cached_scorecard, column_readings, frame_readings,
  unit_readings,
};
pub use error::{NpzError, VerdictError};
pub use fit::{Fit, FitBasis, ModelFit};
pub use floor::{
  DEFAULT_RIDGE, FloorInputs, FloorSpec, NamedFeatures, PieceCounts, SignatureKind, TextTargets, TooFewTexts,
  features_to_text_rows, floor_ranking, ridge_map,
};
pub use frames::{
  FrameReadings, GAZE_SLOTS, GAZE_WIDTH, GazeFeatures, Selection, UnitReadings, gaze_features, gaze_features_from,
  has_gaze_route,
};
pub use gallery::{Gallery, GallerySpec, Positives};
pub use kernel::{FirstHit, TIE_TOLERANCE, chance_rank_percentile, first_hit_under_ties, rank_percentile};
pub use loso::{
  FOLD_ALPHA, FoldBasis, LosoSummary, MissingCell, MissingReason, PlanCell, PlanGroup, PlanSummary, Spread,
  plan_summary,
};
pub use metric::{Basis, FloorOutcome, Metric, MetricName, Queries, Summary};
pub use npz::{NpyArray, NpyData, Npz, NpzReadings, NpzWriter, TextVectors};
pub use probe::{PROBE_RIDGE, PROBE_SEED, ProbeResult, length_probe};
pub use rank::{Chance, KS, Ranking, rank, rank_with_budget};
pub use readings::{ReadingColumns, Readings};
pub use score::{Cosine, Embeddings, NORM_EPSILON, Normalised, Precomputed, ScoreSource};
pub use scorecard::{PerQuery, Scorecard, ScoringContext, evaluate, floor_scorecards, scorecard};
pub use stats::{
  Bootstrap, Interval, LabelPermutation, NumpyRng, PermutationTest, Stream, binomial_tail, binomial_tail_python,
  bootstrap_ci, bootstrap_interval, draw, label_permutation_test, lgamma, numpy_bootstrap_ci, paired_bootstrap_ci,
  paired_bootstrap_interval, quantile, round_half_even, sign_flip_test,
};
use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-verdict",
  phase: 2,
  built: true,
  summary: "Evaluation: metrics that carry their basis, brain-free floors and statistics",
};
