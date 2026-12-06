//! The `verdict` suite: scoring at ZuCo scale, the floors, the tie kernel, the bootstrap, and a floor from the store.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `scoring/cross-reader/fold` | scores one held-out subject's readings against every other subject's: blocked cosine, then every query through the tie kernel | queries |
//! | `scoring/cross-reader/all` | the same with every reading a query | queries |
//! | `scoring/cross-reader/plain-loop` | the fold again with a plain loop: a dot product per candidate for each query in turn, then the kernel, on one thread | queries |
//! | `scoring/cross-reader/plain-parallel` | the plain loop with the queries spread over all cores | queries |
//! | `scoring/kernel/ties` | one query of 8,000 candidates through the kernel, with a block of about 900 tied | candidates |
//! | `floors/length/fold` | ranks the fold by the length floor, tolerance 1 | queries |
//! | `floors/position/fold` | ranks the fold by the presentation-position floor (every subject read in one order) | queries |
//! | `floors/signature/fold` | ranks the fold by the total piece-count signature | queries |
//! | `floors/cache/hit` | asks the store for a length floor it already holds | queries |
//! | `stats/bootstrap/2000` | a percentile interval of one metric over the fold's queries, 2,000 resamples | resamples |
//! | `stats/bootstrap/paired/2000` | the paired interval of a score and a floor, 2,000 resamples | resamples |
//! | `floors/fold/cold` | makes every default floor of the fold into an empty store | floors |
//! | `rank/model+6-floors` | ranks the fold by the model and by six floors | queries |
//! | `rank/model+6-floors/one-pass` | ranks the fold by the model and by six length scores at tolerances 0 to 5, in one `rank_many` pass | queries |
//! | `npz/open/64MiB` | opens an archive of 64 MiB of arrays and reads every array | bytes |
//! | `scorecard/fold` | the scorecard of the fold with three length floors: five metrics, each with its interval and three paired intervals | metrics |
//! | `bits/lower-bound/all` | the bits lower bound over every reading as a query, its subjects the clusters: per-cluster means at every cut, Chernoff-KL bounds and the concave majorant | queries |
//! | `flip/exact/16-subjects` | the whole-subject sign flip of 16 subjects x 64 stimuli x 32 dims: the residual blocks, their Gram, and all `2^15` patterns | patterns |
//! | `floors/loso/serial` | every fold of the view suite's dataset through `floors_over`, one fold at a time, into an empty store | folds |
//! | `floors/loso/side-by-side` | the same, a few folds side by side on the pool | folds |
//!
//! # The cohort
//!
//! Twelve subjects each read the same 700 texts in one order (8,400 readings of 384 dimensions), so a query's
//! positives are the eleven other readings of its text among about 7,700 candidates. Embeddings are a direction per
//! text plus noise.
//! A note under the table says how large the cohort was.
//!
//! # Against a plain loop
//!
//! `scoring/cross-reader/fold` is the library: queries in blocks, one dense product of a block against the universe,
//! each block ranked on a rayon task. The two plain-loop rows score the same fold the obvious way, a dot product per
//! candidate for each query, and check that they reach the same answer. Read the three together.

mod baseline;
mod batch;
pub(crate) mod data;
mod floors;
mod scoring;
mod stats;

use self::data::Shape;
use crate::error::BenchError;
use crate::suite::Suite;

/// Runs the verdict suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails, or [`BenchError::Check`] if a result is not what the benchmark
/// must measure (a scoring that found nothing above chance, say).
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the tie kernel, on the quick cohort.
/// let options = Options { filters: vec!["kernel".to_owned()], ..Options::quick() };
/// let run = the_bench::run("verdict", the_bench::suites::verdict, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["scoring/kernel/ties"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn verdict(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  // One cohort for every benchmark, made by whichever runs first.
  let mut cohort = None;

  scoring::benchmarks(suite, shape, &mut cohort)?;
  floors::benchmarks(suite, shape, &mut cohort)?;
  stats::benchmarks(suite, shape, &mut cohort)?;
  baseline::benchmarks(suite, shape, &mut cohort)?;
  batch::benchmarks(suite)?;

  if cohort.is_some() {
    suite.note(shape.note());
  }

  Ok(())
}

#[cfg(test)]
mod tests;
