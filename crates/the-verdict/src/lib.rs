//! # the-verdict
//!
//! Scores embeddings from any source (a model, an `.npz`, a fixture) on any dataset. Its core takes plain
//! arrays, and no gallery, floor or statistic names a dataset.
//!
//! - [`Readings`]: the queries and candidates, one row per reading or trial (subject, task, stimulus, length).
//! - [`Gallery`]: what each query is ranked against ([`GallerySpec`]: other readers of the same stimulus, or the
//!   texts, either whole or in a fixed word-count bin), with a key that digests everything it ranks, and the
//!   [`Presentation`] its reader queries were shown in.
//! - [`rank`]: every query through [`first_hit_under_ties`], which breaks ties uniformly in expectation, with scores
//!   from a [`ScoreSource`] ([`Cosine`] in blocks of f64 products, or a [`Precomputed`] matrix). A query without a
//!   positive is excluded and counted, never scored zero. Its [`Chance`] is a uniformly random ranking on a text
//!   gallery, and on a reader gallery the mean over the stimuli the same other subjects read, so a scorer that tells
//!   subjects apart but knows no stimulus scores at it. [`rank_many`] ranks several sources of one gallery in one
//!   pass, each query's candidates listed once, each ranking the same as [`rank`]'s.
//! - [`Metric`]: a value that travels with its interval, chance level, binomial tail, [`Basis`] (dataset, gallery,
//!   positives, denominator, query counts, candidates, fit) and floors; printing it prints all of them.
//! - Floors ([`FloorSpec`]): brain-free retrievers (length, sub-word signatures, brain-free features) ranked on the
//!   same gallery, positives and queries, and cleared only when the paired interval of the per-query difference lies
//!   above 0.
//! - Statistics: a counter-based RNG ([`draw`]), so bootstrap ([`bootstrap_ci`]) and permutation tests give the same
//!   numbers on any number of threads; exact binomial tails ([`binomial_tail`]); a [`LosoSummary`] of a
//!   leave-one-subject-out sweep.
//! - [`Npz`] and [`NpzReadings`]: reading `np.savez` archives without Python (an opened file is read by position, only
//!   the arrays asked for), and the readings archive `the embed`
//!   writes (`embeddings`, `subject`, `task`, `content_id`, `n_words`, and optionally `word_pieces` and the text
//!   table).
//! - [`Readings::from_frame`] ([`FrameReadings`], [`Selection`]): the readings of a view's folded frame and the queries
//!   a fold selects, and [`frame_readings`] and [`FloorCache`]: the readings and each floor's ranking kept in the store
//!   once, keyed on what they were made from, so a rerun finds them. A gallery's floors are read when held and the
//!   missing ones ranked in one pass; [`floors_over`] ([`FloorsOver`], [`FoldFloors`], [`FloorSweep`]) takes a view's
//!   folds one by one through the store, the next fold prepared while the current one ranks.
//! - [`Readings::from_units`] ([`UnitReadings`], [`unit_readings`]): one reading per unit (a subject's reading of a
//!   sentence, or a trial), named by its unit row; [`gaze_features`]: what gaze alone says about each, the input of
//!   the gaze floor ([`FloorSpec::Features`] on reader galleries, [`FloorSpec::FeaturesToText`] on text galleries);
//!   [`stored_gaze`] ([`StoredGaze`], [`GAZE_VERSION`]): those features kept in the store, made once per fold.
//! - [`length_probe`]: how much of the word count an embedding carries, beside a permuted control; [`grouped_probe`]:
//!   a linear read-out of any label, cross-validated over whole groups, with a permutation p-value and an interval.
//! - [`artifacts::text`] and [`artifacts::report`]: the layouts of the text vectors, the piece counts and a held-out
//!   report, written and read in one place; [`plan_summary`]: a plan's leave-one-subject-out summary per arm and
//!   seed, read from its reports, for several labels with each report read once ([`plan_summaries`]), or from reports
//!   a host already read ([`plan_card`], [`plan_summary_from_cards`]).
//!
//! Its `brute_force` tests hold every metric, floor and chance level equal to a
//! brute-force count written from the definitions, on two committed synthetic cases, exact under ties.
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
mod bits;
mod error;
mod fit;
mod flip;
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
  CachedFloor, CachedFloors, CachedScorecard, FLOOR_VERSION, FloorCache, GAZE_VERSION, READINGS_VERSION,
  SCORECARD_VERSION, ScorecardRequest, StoredGaze, StoredReadings, StoredUnitReadings, cached_scorecard,
  column_readings, frame_readings, read_gaze, stored_gaze, stored_word_gaze, unit_readings,
};
pub use bits::{
  BITS_ALPHA, BITS_CUTS, Bits, BitsBasis, BitsBound, BitsFloor, BitsForm, BitsRefusal, BitsRefusalKind, ClusterKey,
  ClusteredHits, bits_lower_bound,
};
pub use error::{EmbeddingSide, NpzError, VerdictError};
pub use fit::{Fit, FitBasis, HeldOut, ModelFit};
pub use flip::{
  EXACT_SUBJECTS, FLIP_CLAIM, FLIP_DRAWS, FLOOR_RESOLUTION, FlipOptions, FlipReading, FlipRefusal, FlipRefusalKind,
  Residual, ResidualBasis, SharedMean, SharedMeanReport, SharedMeanRequest, SubjectBlocks, SubjectFlip,
  shared_mean_test, subject_sign_flip,
};
pub use floor::{
  DEFAULT_RIDGE, FLOOR_FORMS, FloorInputs, FloorNameError, FloorSpec, FloorSweep, FloorsOver, FoldFloors,
  NamedFeatures, PieceCounts, SignatureKind, TextTargets, TooFewTexts, WordFloor, features_to_text_rows, floor_ranking,
  floors_over, ridge_from_moments, ridge_map, word_floor_ranking,
};
pub use frames::{
  FrameReadings, GAZE_SLOTS, GAZE_SUMMARIES, GAZE_WIDTH, GazeFeatures, Selection, UnitReadings, gaze_features,
  gaze_features_from, has_gaze_route,
};
pub use gallery::{
  BandMismatch, Frequencies, Gallery, GalleryKind, GalleryName, GallerySpec, Positives, Presentation, UnknownGallery,
  VOCAB_ALL, WordFacts,
};
pub use kernel::{FirstHit, TIE_TOLERANCE, chance_rank_percentile, first_hit_under_ties, rank_percentile};
pub use loso::{
  FOLD_ALPHA, FoldBasis, LosoSummary, MissingCell, MissingReason, PlanCell, PlanGroup, PlanSummary, Spread, plan_card,
  plan_summaries, plan_summary, plan_summary_from_cards,
};
pub use metric::{Basis, FloorOutcome, Metric, MetricName, Queries, Resampled, Summary, UnknownMetric};
pub use npz::{NpyArray, NpyData, Npz, NpzReadings, NpzWriter, TextVectors};
pub use probe::{
  GroupedProbe, GroupedRequest, Grouping, MAX_PROBE_ROWS, PROBE_BOOTSTRAP, PROBE_FOLDS, PROBE_LEVEL,
  PROBE_PERMUTATIONS, PROBE_RIDGE, PROBE_SEED, ProbeLabels, ProbeMetric, ProbeResult, ProbeTarget, grouped_probe,
  length_probe, length_probe_over,
};
pub use rank::{
  Balanced, Chance, CutSums, KS, Ranking, rank, rank_for_card, rank_many, rank_many_with_budget, rank_with_budget,
};
pub use readings::{ReadingColumns, Readings};
pub use score::{Cosine, Embeddings, NORM_EPSILON, Normalised, Precomputed, ScoreSource, gemm_abt};
pub use scorecard::{
  BalancedFloor, BalancedMetric, PerQuery, Scorecard, ScoringContext, evaluate, floor_scorecards, scorecard,
};
pub use stats::{
  Bootstrap, Interval, LabelPermutation, PermutationTest, Resampling, Stream, binomial_tail, bootstrap_ci,
  bootstrap_interval, cluster_intervals, dense_ids, draw, draw_sorted, label_permutation_test, lgamma,
  paired_bootstrap_ci, paired_bootstrap_interval, quantile, round_half_even, sign_flip_test,
};
