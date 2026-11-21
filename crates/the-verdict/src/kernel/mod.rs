//! The per-query kernel: expected rank, reciprocal rank and top-K hits, with ties broken uniformly in expectation.

use serde::{Deserialize, Serialize};

use crate::VerdictError;
use crate::stats::as_f64;

/// Score difference at or below which a candidate is tied with the best positive.
pub const TIE_TOLERANCE: f64 = 1e-6;

/// Where the first positive of one ranked query lands, as exact expectations over the orderings of its tied block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstHit {
  /// The expected 1-based rank of the first positive.
  pub rank: f64,
  /// The expected reciprocal of that rank.
  pub reciprocal: f64,
  /// For each requested K, the probability that the first positive is within the top K.
  pub hit_at: Vec<f64>,
}

/// Ranks one query: candidates above the best positive come first, and inside the block tied with it every
/// ordering is equally likely, so no random number is drawn.
///
/// NaN scores rank last (as negative infinity). With `ahead` candidates strictly above the best positive and a tied
/// block of `t` candidates holding `k` positives, the first positive sits at block position `j` with probability
/// `C(t - j, k - 1) / C(t, k)`, its expected rank is `ahead + (t + 1) / (k + 1)`, the expected reciprocal rank is
/// the sum of those probabilities over `ahead + j`, and `hit_at[K]` sums them over `ahead + j <= K`. The
/// probabilities come from a running product, so blocks of any size neither overflow nor lose the exact ratio.
///
/// # Errors
///
/// [`VerdictError::NoPositive`] when no candidate is positive, and [`VerdictError::Shape`] when `scores` and
/// `positives` differ in length.
///
/// # Examples
///
/// ```
/// use the_verdict::first_hit_under_ties;
///
/// // One distractor above, then the positive tied with one more distractor.
/// let hit = first_hit_under_ties(&[0.9, 0.5, 0.5, 0.1], &[false, true, false, false], &[1, 2, 3])?;
///
/// assert_eq!(hit.rank, 2.5, "rank 2 or 3 with equal probability");
/// assert_eq!(hit.hit_at, vec![0.0, 0.5, 1.0]);
/// assert!((hit.reciprocal - (0.5 / 2.0 + 0.5 / 3.0)).abs() < 1e-15);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn first_hit_under_ties(scores: &[f64], positives: &[bool], ks: &[u32]) -> Result<FirstHit, VerdictError> {
  if scores.len() != positives.len() {
    return Err(VerdictError::Shape(format!(
      "{} scores but {} positive flags",
      scores.len(),
      positives.len()
    )));
  }

  let mut hit_at = vec![0.0; ks.len()];
  let (rank, reciprocal) = first_hit_into(scores, positives, ks, &mut hit_at).ok_or(VerdictError::NoPositive)?;

  Ok(FirstHit {
    rank,
    reciprocal,
    hit_at,
  })
}

/// The kernel on borrowed scratch: writes `hits` (one per K) and returns the expected rank and reciprocal rank, or
/// `None` when no candidate is positive.
pub(crate) fn first_hit_into(scores: &[f64], positives: &[bool], ks: &[u32], hits: &mut [f64]) -> Option<(f64, f64)> {
  let score = |s: f64| if s.is_nan() { f64::NEG_INFINITY } else { s };
  let best = scores
    .iter()
    .zip(positives)
    .filter(|(_, p)| **p)
    .map(|(s, _)| score(*s))
    .reduce(f64::max)?;

  let (mut ahead, mut tied, mut tied_positives) = (0, 0, 0);

  for (&s, &positive) in scores.iter().zip(positives) {
    let s = score(s);
    let is_tied = if best.is_finite() {
      (s - best).abs() <= TIE_TOLERANCE
    } else {
      s.to_bits() == best.to_bits()
    };

    if s > best + TIE_TOLERANCE {
      ahead += 1;
    } else if is_tied {
      tied += 1;
      tied_positives += usize::from(positive);
    }
  }

  Some(tied_block(ahead, tied, tied_positives, ks, hits))
}

/// The expectations for a first positive inside a tied block of `t` candidates with `k` positives behind `ahead`
/// others: writes `hits` and returns the expected rank and reciprocal rank.
///
/// With `ahead = 0` and the whole gallery tied this is the chance level of a random ranking.
pub(crate) fn tied_block(ahead: usize, t: usize, k: usize, ks: &[u32], hits: &mut [f64]) -> (f64, f64) {
  hits.fill(0.0);

  let rank = as_f64(ahead) + (as_f64(t) + 1.0) / (as_f64(k) + 1.0);
  let mut reciprocal = 0.0;

  // P(first positive at block position 1) = k / t, and each later position scales it by (t - j - k + 1) / (t - j).
  let mut probability = as_f64(k) / as_f64(t);

  let last = t - k + 1;

  for j in 1..=last {
    let position = ahead + j;
    reciprocal += probability / as_f64(position);

    for (hit, &cut) in hits.iter_mut().zip(ks) {
      if position <= cut as usize {
        *hit += probability;
      }
    }

    // Once the product underflows every later term is zero too.
    if j == last || probability == 0.0 {
      break;
    }

    // Before the last position `t - j >= k >= 1`, so neither factor underflows nor divides by zero.
    probability *= as_f64(t + 1 - j - k) / as_f64(t - j);
  }

  (rank, reciprocal)
}

/// A query's rank percentile: 1 when the first positive is ranked first, 0 when it is ranked last of `n`.
#[must_use]
pub fn rank_percentile(rank: f64, n: usize) -> f64 {
  1.0 - (rank - 1.0) / as_f64(n.saturating_sub(1).max(1))
}

/// The expected rank percentile of a uniformly random ranking of `n` candidates of which `k` are positive:
/// `1 - ((n + 1) / (k + 1) - 1) / max(n - 1, 1)`, which is 0.5 only when `k` is 1.
///
/// A query with no candidate (`n = 0`) or no positive (`k = 0`) is excluded and never scored; the formula still
/// returns a number there (1 for `(0, 0)`, 0 for `(1, 0)`), which means nothing.
///
/// # Examples
///
/// ```
/// use the_verdict::chance_rank_percentile;
///
/// assert_eq!(chance_rank_percentile(11, 1), 0.5);
/// assert!(chance_rank_percentile(11, 3) > 0.5, "more positives, an earlier first one");
/// ```
#[must_use]
pub fn chance_rank_percentile(n: usize, k: usize) -> f64 {
  rank_percentile((as_f64(n) + 1.0) / (as_f64(k) + 1.0), n)
}

#[cfg(test)]
mod tests;
