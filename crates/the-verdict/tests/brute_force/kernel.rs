//! The kernel's side of the brute force: blocks realised as scores, the comparison with `first_hit_under_ties`, and
//! the hand-made tie cases.

use the_verdict::first_hit_under_ties;

use crate::archive::{Tally, TestResult};
use crate::block::{Block, Expected};

/// Scores and positive flags that realise a block: `ahead` candidates at 0.9, the block at 0.5 with its positives
/// spread evenly through it, and two candidates behind at 0.1.
pub fn realise(block: Block) -> (Vec<f64>, Vec<bool>) {
  let Block { ahead, tied, positives } = block;
  let mut scores = vec![0.9; ahead];
  let mut flags = vec![false; ahead];

  for position in 0..tied {
    scores.push(0.5);
    flags.push(position * positives / tied != (position + 1) * positives / tied);
  }

  scores.extend([0.1, 0.1]);
  flags.extend([false, false]);

  (scores, flags)
}

/// Compares the kernel's answer for `scores` with an expectation, every value at 1e-12.
pub fn compare_kernel(
  tally: &mut Tally,
  scores: &[f64],
  flags: &[bool],
  ks: &[u32],
  want: &Expected,
  what: &str,
) -> TestResult {
  let hit = first_hit_under_ties(scores, flags, ks)?;
  let tolerance = 1e-12;

  tally.close(hit.rank, want.rank, tolerance, &|| format!("{what}: rank"));
  tally.close(hit.reciprocal, want.reciprocal, tolerance, &|| {
    format!("{what}: reciprocal")
  });

  for ((found, wanted), cut) in hit.hit_at.iter().zip(&want.hits).zip(ks) {
    tally.close(*found, *wanted, tolerance, &|| format!("{what}: hit@{cut}"));
  }

  Ok(())
}

/// One hand-made query: its name, scores, positive flags and cut-offs.
pub type HandCase = (&'static str, Vec<f64>, Vec<bool>, Vec<u32>);

/// The hand-made tie cases: near ties on both sides, the tolerance edge, NaN scores, negative scores, one
/// candidate and two 200-wide blocks.
pub fn hand_cases() -> Vec<HandCase> {
  let nan = f64::NAN;
  let wide = vec![0.5; 200];
  let leaders: Vec<f64> = [0.9; 5].into_iter().chain(wide.clone()).collect();

  vec![
    (
      "no_ties_first",
      vec![0.9, 0.5, 0.1, -0.2],
      vec![true, false, false, false],
      vec![1, 2, 3, 5],
    ),
    (
      "no_ties_third",
      vec![0.9, 0.8, 0.5, 0.1],
      vec![false, false, true, false],
      vec![1, 2, 3, 5],
    ),
    (
      "two_positives_apart",
      vec![0.2, 0.9, 0.5, 0.7],
      vec![true, false, true, false],
      vec![1, 2, 3, 5],
    ),
    (
      "all_tied_one_positive",
      vec![0.3; 6],
      vec![false, true, false, false, false, false],
      vec![1, 2, 3, 6, 10],
    ),
    (
      "all_tied_two_positives",
      vec![0.3; 6],
      vec![false, true, false, true, false, false],
      vec![1, 2, 3, 6, 10],
    ),
    ("all_tied_all_positive", vec![0.3; 4], vec![true; 4], vec![1, 2, 4]),
    (
      "ahead_then_tied_block",
      vec![0.9, 0.8, 0.5, 0.5, 0.5, 0.1],
      vec![false, false, true, false, true, false],
      vec![1, 3, 4, 5],
    ),
    (
      "tie_inside_tolerance",
      vec![0.5, 0.5 + 5e-7, 0.5 - 5e-7, 0.1],
      vec![true, false, false, false],
      vec![1, 2, 3],
    ),
    (
      "tie_just_outside_tolerance",
      vec![0.5, 0.5 + 2e-6, 0.1],
      vec![true, false, false],
      vec![1, 2, 3],
    ),
    (
      "tolerance_edge_exact",
      vec![0.5, 0.5 + 1e-6, 0.1],
      vec![true, false, false],
      vec![1, 2, 3],
    ),
    (
      "nan_scores_rank_last",
      vec![nan, 0.4, nan, 0.9],
      vec![true, false, false, false],
      vec![1, 2, 3, 4],
    ),
    (
      "positive_is_nan",
      vec![nan, 0.4, nan, 0.9],
      vec![true, false, true, false],
      vec![1, 2, 3, 4],
    ),
    (
      "all_nan",
      vec![nan; 5],
      vec![false, true, false, false, false],
      vec![1, 3, 5],
    ),
    (
      "negative_scores",
      vec![-0.9, -0.1, -0.5],
      vec![false, false, true],
      vec![1, 2, 3],
    ),
    ("single_candidate", vec![0.2], vec![true], vec![1, 5]),
    (
      "large_tie_three_positives",
      wide,
      (0..200).map(|i| [4, 90, 177].contains(&i)).collect(),
      vec![1, 10, 50, 100, 200],
    ),
    (
      "large_tie_after_leaders",
      leaders,
      (0..205).map(|i| i >= 5 && (i - 5) % 50 == 0).collect(),
      vec![1, 5, 10, 60],
    ),
  ]
}
