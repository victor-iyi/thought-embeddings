//! Tests of the kernel on hand-computed cases: ties, NaN, a negative-infinite best, large blocks.

use super::*;

/// Ranks with the cut-offs 1, 2 and 3, panicking on a query without a positive.
fn hit(scores: &[f64], positives: &[bool]) -> FirstHit {
  first_hit_under_ties(scores, positives, &[1, 2, 3]).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn without_ties_the_rank_is_the_plain_rank() {
  let first = hit(&[0.3, 0.9, 0.5], &[true, false, false]);

  assert_eq!(first.rank, 3.0);
  assert_eq!(first.reciprocal, 1.0 / 3.0);
  assert_eq!(first.hit_at, vec![0.0, 0.0, 1.0]);
}

#[test]
fn a_positive_at_the_top_hits_every_cut_off() {
  let first = hit(&[0.9, 0.3, 0.5], &[true, false, false]);

  assert_eq!(first.rank, 1.0);
  assert_eq!(first.reciprocal, 1.0);
  assert_eq!(first.hit_at, vec![1.0, 1.0, 1.0]);
}

#[test]
fn an_all_tied_gallery_scores_at_chance() {
  // Four candidates, two positive: C(3,1)/C(4,2) = 1/2 at position 1, C(2,1)/6 = 1/3 at 2, C(1,1)/6 = 1/6 at 3.
  let first = hit(&[0.5; 4], &[true, false, true, false]);

  assert!((first.rank - 5.0 / 3.0).abs() < 1e-15);
  assert!((first.reciprocal - (0.5 + 1.0 / 6.0 + 1.0 / 18.0)).abs() < 1e-15);
  assert!((first.hit_at[0] - 0.5).abs() < 1e-15);
  assert!((first.hit_at[1] - 5.0 / 6.0).abs() < 1e-15);
  assert!((first.hit_at[2] - 1.0).abs() < 1e-15);
}

#[test]
fn scores_within_the_tolerance_tie_and_beyond_it_do_not() {
  let tied = hit(&[0.5 + 0.9e-6, 0.5], &[false, true]);
  let ahead = hit(&[0.5 + 1.1e-6, 0.5], &[false, true]);

  assert_eq!(tied.rank, 1.5);
  assert_eq!(ahead.rank, 2.0);
}

#[test]
fn nan_ranks_last() {
  let first = hit(&[f64::NAN, 0.1, 0.2], &[true, false, false]);

  assert_eq!(first.rank, 3.0);
}

#[test]
fn a_negative_infinite_best_ties_only_exact_negative_infinity() {
  // The positive is NaN (so -inf); one candidate is -inf too, the finite ones are all ahead.
  let first = hit(&[f64::NAN, f64::NEG_INFINITY, -5.0, 1.0], &[true, false, false, false]);

  assert_eq!(first.rank, 2.0 + 1.5);
  assert!((first.reciprocal - (0.5 / 3.0 + 0.5 / 4.0)).abs() < 1e-15);
}

#[test]
fn a_query_without_a_positive_is_an_error() {
  assert!(matches!(
    first_hit_under_ties(&[0.1, 0.2], &[false, false], &[1]),
    Err(VerdictError::NoPositive)
  ));
}

#[test]
fn large_tied_blocks_neither_overflow_nor_drift() {
  let (t, k) = (20_000, 40);
  let mut hits = [0.0; 1];
  let (rank, _) = tied_block(0, t, k, &[1], &mut hits);

  assert!((rank - (20_001.0 / 41.0)).abs() < 1e-9);
  assert!((hits[0] - 40.0 / 20_000.0).abs() < 1e-15, "P(first at 1) = k / t");
}

#[test]
fn probabilities_of_a_block_sum_to_one() {
  let mut hits = [0.0; 1];
  tied_block(0, 500, 7, &[500], &mut hits);

  assert!((hits[0] - 1.0).abs() < 1e-12);
}

#[test]
fn chance_rank_percentile_is_half_for_one_positive() {
  assert_eq!(chance_rank_percentile(2, 1), 0.5);
  assert_eq!(chance_rank_percentile(700, 1), 0.5);
  assert_eq!(chance_rank_percentile(1, 1), 1.0, "a single candidate is always first");
}
