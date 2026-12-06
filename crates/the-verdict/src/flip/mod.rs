//! The whole-subject sign flip: whether held-out subjects' embeddings of one stimulus set share a mean, from the
//! `S x S` Gram of their residual blocks, with every sign pattern enumerated exactly up to [`EXACT_SUBJECTS`]
//! subjects; and [`shared_mean_test`], which pairs it with a brain-free floor run through the same pipeline and says
//! what a rejection may and may not mean.
//!
//! Each subject's block `e_s` (stimuli by dimensions) is mapped by a design-only `L` with `L 1 = 0` (centring over
//! the stimuli, or the residual after a fixed design basis), and `U(eps) = sum over s != t of eps_s eps_t <L e_s,
//! L e_t>`. Under `H0_L` (every shared mean lies in what `L` removes) and `F` (independent, sign-symmetric subject
//! blocks), `p = #{eps : U(eps) >= U(1)} / 2^(S-1)` satisfies `P(p <= alpha) <= alpha`.

mod enumerate;
mod paired;
mod residual;
#[cfg(test)]
mod tests;

use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;

use crate::VerdictError;
use crate::score::gemm_abt;
use enumerate::Gram;
pub use paired::{
  FLOOR_RESOLUTION, FlipReading, FlipRefusal, FlipRefusalKind, SharedMean, SharedMeanReport, SharedMeanRequest,
  shared_mean_test,
};
use residual::{orthonormal, project_out};

/// The most subjects whose `2^(S-1)` sign patterns are enumerated exactly; above it a seeded Monte Carlo is used.
pub const EXACT_SUBJECTS: usize = 20;

/// The seeded patterns drawn above [`EXACT_SUBJECTS`] subjects, by default.
pub const FLIP_DRAWS: u32 = 99_999;

/// The share of the Gram's absolute sum within which a pattern counts as reaching the observed sum, so the rounding
/// of an incremental sum can only raise `p`.
const TIE_SHARE: f64 = 1e-9;

/// What [`shared_mean_test`] may claim, and nothing more.
pub const FLIP_CLAIM: &str = "under H0_L and F, P(p <= alpha) <= alpha for no shared mean of the embeddings; F: \
                              independent, sign-symmetric subject blocks from one encoder that saw none of the group, \
                              with a common L and a common stimulus set; a rejection can also come from a skewed shared \
                              pattern or from dependence across subjects; it says nothing about brain responses unless \
                              the same statistic, run on a brain-free floor through the same pipeline, does not reject, \
                              and that is necessary, not sufficient";

/// Held-out subjects' embeddings of one stimulus set: `subjects x stimuli x dim` values, subject-major, each subject's
/// rows in the same stimulus order.
///
/// # Examples
///
/// See [`subject_sign_flip`].
#[derive(Clone, Copy, Debug)]
pub struct SubjectBlocks<'a> {
  /// The subjects' names, one per block.
  pub subjects: &'a [String],
  /// The stimuli every block holds, in one order.
  pub stimuli: usize,
  /// The embedding width.
  pub dim: usize,
  /// The values, `subjects x stimuli x dim`.
  pub values: &'a [f64],
}

/// The design-only map `L`, fixed before any response is seen and the same for every subject.
///
/// # Examples
///
/// See [`subject_sign_flip`].
#[derive(Clone, Debug, PartialEq)]
pub enum Residual {
  /// `L = I - P[1]`: each block centred over its stimuli.
  Mean,
  /// `L = I - P[1, basis]`: the residual after the constant and a design basis (ordinal positions, task labels,
  /// stimulus lengths), `stimuli x columns`, row-major.
  Design {
    /// The basis's name, printed with every result.
    name: String,
    /// The basis, `stimuli x columns`.
    basis: Vec<f64>,
    /// Its columns.
    columns: usize,
  },
}

/// Which `L` a result was computed under, and what that lets its rejection mean.
///
/// # Examples
///
/// See [`subject_sign_flip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResidualBasis {
  /// Centred over the stimuli: a rejection speaks of stimulus-and-position-locked shared variance.
  Mean,
  /// The residual after a fixed design basis: conditional on the shared drift lying in its span.
  Design {
    /// The basis's name.
    name: String,
    /// Its columns.
    columns: usize,
  },
}

impl fmt::Display for ResidualBasis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Mean => f.write_str("L = I - P[1]: stimulus-and-position-locked shared variance"),
      Self::Design { name, columns } => write!(
        f,
        "L = I - P[1, {name}] ({columns} columns): conditional on the shared drift lying in this span, which \
         single-order data cannot test"
      ),
    }
  }
}

/// How a sign-flip test runs.
///
/// # Examples
///
/// ```
/// let options = the_verdict::FlipOptions::default();
/// assert_eq!((options.alpha, options.draws, options.seed), (0.05, the_verdict::FLIP_DRAWS, 0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlipOptions {
  /// The level a rejection is read at.
  pub alpha: f64,
  /// The seeded patterns drawn above [`EXACT_SUBJECTS`] subjects.
  pub draws: u32,
  /// Their seed.
  pub seed: u64,
}

impl Default for FlipOptions {
  fn default() -> Self {
    Self {
      alpha: 0.05,
      draws: FLIP_DRAWS,
      seed: 0,
    }
  }
}

/// One whole-subject sign-flip test.
///
/// # Examples
///
/// See [`subject_sign_flip`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubjectFlip {
  /// `U(1)`: the sum of every cross-subject inner product of the residual blocks.
  pub observed: f64,
  /// The p-value: the share of patterns reaching `U(1)`, or `(1 + reaching) / (draws + 1)` when drawn.
  pub p: f64,
  /// The smallest `p` the test can reach: `2^-(S-1)` when exact, `1 / (draws + 1)` when drawn.
  pub min_p: f64,
  /// The patterns the null holds: `2^(S-1)`, or the draws.
  pub patterns: u64,
  /// Whether every pattern was enumerated.
  pub exact: bool,
  /// `S`.
  pub subjects: usize,
  /// The stimuli.
  pub stimuli: usize,
  /// The embedding width.
  pub dim: usize,
  /// The `L` it ran under.
  pub residual: ResidualBasis,
}

impl fmt::Display for SubjectFlip {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let how = if self.exact {
      "exact over"
    } else {
      "Monte Carlo, +1 corrected, over"
    };

    write!(
      f,
      "sign-flip p {:.4} (smallest attainable {:.4e}), {how} {} patterns of {} subjects x {} stimuli x {} dims, U = \
       {:.4e}; {}",
      self.p, self.min_p, self.patterns, self.subjects, self.stimuli, self.dim, self.observed, self.residual
    )
  }
}

/// The whole-subject sign-flip test of `blocks` under `residual`.
///
/// Each block is mapped by `L` on all cores, the `S x S` Gram is formed once, and every pattern costs `O(S)` after
/// it: for `S <= ` [`EXACT_SUBJECTS`] all `2^(S-1)` patterns (`eps_0 = +1`) are enumerated in Gray-code order inside
/// fixed chunks, the counts summed as integers, so the result is the same on any number of threads. Above it,
/// `options.draws` seeded patterns are drawn and `p` carries the `+1` correction. A pattern reaching the observed sum
/// counts against it, ties included.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the values are not `subjects x stimuli x dim` or a basis is not `stimuli x columns`;
/// [`VerdictError::NotApplicable`] for fewer than two subjects or stimuli, or a basis whose columns (with the
/// constant) are not independent; [`VerdictError::Cancelled`] once `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{FlipOptions, Residual, SubjectBlocks, subject_sign_flip};
///
/// // Six subjects share one pattern over four stimuli: every flip lowers U, so p is the smallest attainable.
/// let subjects: Vec<String> = (1..=6).map(|s| format!("S{s}")).collect();
/// let shared = [1.0, -1.0, 2.0, -2.0];
/// let values: Vec<f64> = (0..6).flat_map(|s| shared.map(|v| v + 0.01 * f64::from(s))).collect();
/// let blocks = SubjectBlocks { subjects: &subjects, stimuli: 4, dim: 1, values: &values };
///
/// let test = subject_sign_flip(&blocks, &Residual::Mean, &FlipOptions::default(), &Cancel::new())?;
///
/// assert!(test.exact);
/// assert_eq!(test.min_p, 1.0 / 32.0);
/// assert_eq!(test.p, test.min_p);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn subject_sign_flip(
  blocks: &SubjectBlocks<'_>,
  residual: &Residual,
  options: &FlipOptions,
  cancel: &Cancel,
) -> Result<SubjectFlip, VerdictError> {
  checked(blocks)?;
  cancel.check()?;

  let basis = orthonormal(residual, blocks.stimuli)?;

  flip_with(blocks, residual, &basis, options, cancel)
}

/// Refuses `blocks` that are not `subjects x stimuli x dim` values, or hold fewer than two subjects or stimuli;
/// [`subject_sign_flip`]'s errors show it.
fn checked(blocks: &SubjectBlocks<'_>) -> Result<(), VerdictError> {
  let SubjectBlocks {
    subjects,
    stimuli,
    dim,
    values,
  } = *blocks;
  let s = subjects.len();

  if values.len() != s * stimuli * dim {
    return Err(VerdictError::Shape(format!(
      "{} values for {s} subjects x {stimuli} stimuli x {dim} dims",
      values.len()
    )));
  }

  if s < 2 || stimuli < 2 || dim == 0 {
    return Err(VerdictError::NotApplicable(format!(
      "a sign flip needs two subjects and two stimuli: {s} subjects, {stimuli} stimuli, {dim} dims"
    )));
  }

  Ok(())
}

/// The sign-flip test of checked `blocks` under `residual`, whose orthonormal design `basis` is already built;
/// [`subject_sign_flip`]'s example shows it.
fn flip_with(
  blocks: &SubjectBlocks<'_>,
  residual: &Residual,
  basis: &[Vec<f64>],
  options: &FlipOptions,
  cancel: &Cancel,
) -> Result<SubjectFlip, VerdictError> {
  let SubjectBlocks {
    subjects,
    stimuli,
    dim,
    values,
  } = *blocks;
  let s = subjects.len();
  let width = stimuli * dim;

  // The Gram is one dense product of the mapped blocks, so they are mapped into one copy: the input is borrowed.
  let mut mapped = values.to_vec();

  mapped
    .par_chunks_exact_mut(width)
    .for_each(|block| project_out(block, basis, stimuli, dim));

  let mut gram = vec![0.0; s * s];
  gemm_abt(&mapped, &mapped, width, &mut gram);

  let observed: f64 = (0..s)
    .flat_map(|a| (0..s).filter(move |&b| b != a).map(move |b| (a, b)))
    .map(|(a, b)| gram[a * s + b])
    .sum();
  let scale: f64 = gram.iter().map(|value| value.abs()).sum();
  let gram = Gram {
    values: &gram,
    subjects: s,
    tolerance: TIE_SHARE * scale,
  };

  let (p, min_p, patterns, exact) = if s <= EXACT_SUBJECTS {
    let patterns = 1_u64 << (s - 1);
    let reaching = gram.exact_count(observed, cancel)?;

    (
      count_share(reaching, patterns),
      count_share(1, patterns),
      patterns,
      true,
    )
  } else {
    let draws = u64::from(options.draws);
    let reaching = gram.drawn_count(observed, options.draws, options.seed, cancel)?;

    (
      count_share(reaching + 1, draws + 1),
      count_share(1, draws + 1),
      draws,
      false,
    )
  };

  Ok(SubjectFlip {
    observed,
    p,
    min_p,
    patterns,
    exact,
    subjects: s,
    stimuli,
    dim,
    residual: match residual {
      Residual::Mean => ResidualBasis::Mean,
      Residual::Design { name, columns, .. } => ResidualBasis::Design {
        name: name.clone(),
        columns: *columns,
      },
    },
  })
}

/// `part / whole` as a share.
#[expect(clippy::cast_precision_loss, reason = "pattern counts stay at or below 2^53")]
fn count_share(part: u64, whole: u64) -> f64 {
  part as f64 / whole as f64
}
