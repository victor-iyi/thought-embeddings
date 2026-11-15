//! The statistics a scoring rests on, callable alone: bootstrap intervals, exact binomial tails and chance levels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::verdict::{Bootstrap, paired_bootstrap_ci};

use super::records::PyInterval;
use super::to_py_verdict;
use crate::arrays::floats;

/// The bootstrap options, refused when they could not give an interval.
///
/// # Errors
///
/// `ValueError` for no resamples or a level outside (0, 1).
fn options(resamples: u32, level: f64, seed: u64) -> PyResult<Bootstrap> {
  if resamples == 0 {
    return Err(PyValueError::new_err("resamples must be at least 1"));
  }

  if !(level > 0.0 && level < 1.0) {
    return Err(PyValueError::new_err(format!("level must lie in (0, 1), not {level}")));
  }

  Ok(Bootstrap { resamples, level, seed })
}

/// The percentile bootstrap interval of the mean of `values`.
///
/// Resample `b` draws from its own counter-based stream, so the interval is the same on any number of threads, and the
/// same for the same seed.
///
/// Args:
///     values: The per-query values, one-dimensional.
///     resamples: The number of resamples.
///     level: The interval's coverage.
///     seed: The seed of the draws.
///
/// Returns:
///     The interval, at `level`.
///
/// Raises:
///     ValueError: No resamples, a level outside (0, 1), or values that are not one-dimensional.
///     TypeError: The values are not numeric.
///
/// Example:
///     >>> ci = verdict.bootstrap([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], seed=3)
///     >>> ci.low <= 4 / 6 <= ci.high
///     True
#[pyfunction]
#[pyo3(signature = (values: "numpy.typing.ArrayLike", *, resamples = 2000, level = 0.95, seed = 0))]
pub(crate) fn bootstrap(
  py: Python<'_>,
  values: &Bound<'_, PyAny>,
  resamples: u32,
  level: f64,
  seed: u64,
) -> PyResult<PyInterval> {
  let options = options(resamples, level, seed)?;
  let values = floats(py, "values", values)?;

  Ok(PyInterval::new(
    py.detach(|| the::verdict::bootstrap_ci(&values, &options)),
  ))
}

/// The paired bootstrap interval of the mean of `score - floor`: both are resampled with the same indexes.
///
/// A score clears a floor when this interval lies above 0.
///
/// Args:
///     score: The score's per-query values.
///     floor: The floor's per-query values over the same queries.
///     resamples: The number of resamples.
///     level: The interval's coverage.
///     seed: The seed of the draws.
///
/// Returns:
///     The interval of the mean difference, at `level`.
///
/// Raises:
///     ValueError: The two differ in length, no resamples, or a level outside (0, 1).
///     VerdictError: Nothing to compare.
///
/// Example:
///     >>> verdict.paired_bootstrap([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], seed=1).low >= 0.0
///     True
#[pyfunction]
#[pyo3(signature = (score: "numpy.typing.ArrayLike", floor: "numpy.typing.ArrayLike", *, resamples = 2000, level = 0.95, seed = 0))]
pub(crate) fn paired_bootstrap(
  py: Python<'_>,
  score: &Bound<'_, PyAny>,
  floor: &Bound<'_, PyAny>,
  resamples: u32,
  level: f64,
  seed: u64,
) -> PyResult<PyInterval> {
  let options = options(resamples, level, seed)?;
  let score = floats(py, "score", score)?;
  let floor = floats(py, "floor", floor)?;

  if score.len() != floor.len() {
    return Err(PyValueError::new_err(format!(
      "score has {} values, floor {}: they must be over the same queries",
      score.len(),
      floor.len()
    )));
  }

  py.detach(|| paired_bootstrap_ci(&score, &floor, &options))
    .map(PyInterval::new)
    .map_err(to_py_verdict)
}

/// The exact probability of `hits` or more successes in `n` trials of chance `p`, summed in log space.
///
/// Keeps its digits far below 1e-16, where one minus a lower sum collapses to 0. It is 1 for no hits or an undefined
/// `p`, and 0 for more hits than trials or a `p` of 0 or less.
///
/// Args:
///     hits: The successes.
///     n: The trials.
///     p: The chance of one success.
///
/// Returns:
///     The upper tail.
///
/// Example:
///     >>> round(verdict.binomial_tail(3, 3, 0.5), 12)
///     0.125
#[pyfunction]
pub(crate) fn binomial_tail(hits: u64, n: u64, p: f64) -> f64 {
  the::verdict::binomial_tail(hits, n, p)
}

/// The same tail as the retired Python reference computed it: one minus the lower sum.
///
/// Only for reproducing a reported number; it cannot show a tail below about 1e-16.
///
/// Args:
///     hits: The successes.
///     n: The trials.
///     p: The chance of one success.
///
/// Returns:
///     The upper tail, as the reference reports it.
///
/// Example:
///     >>> round(verdict.binomial_tail_python(3, 3, 0.5), 6)
///     0.125
#[pyfunction]
pub(crate) fn binomial_tail_python(hits: i64, n: i64, p: f64) -> f64 {
  the::verdict::binomial_tail_python(hits, n, p)
}

/// The expected rank percentile of a random ranking of `n` candidates of which `k` are positive.
///
/// Args:
///     n: The candidates.
///     k: The positives among them.
///
/// Returns:
///     The chance level of a query's rank percentile.
///
/// Example:
///     >>> verdict.chance_rank_percentile(11, 1)
///     0.5
#[pyfunction]
pub(crate) fn chance_rank_percentile(n: usize, k: usize) -> f64 {
  the::verdict::chance_rank_percentile(n, k)
}
