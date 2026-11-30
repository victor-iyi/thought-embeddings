//! The null of the whole-subject sign flip: every one of the `2^(S-1)` patterns exactly, in Gray-code order inside
//! fixed chunks, or a seeded Monte Carlo above [`EXACT_SUBJECTS`](super::EXACT_SUBJECTS).

use rayon::prelude::*;
use the_store::Cancel;

use crate::VerdictError;
use crate::stats::Stream;

/// The subjects whose patterns pick a chunk: `2^CHUNK_BITS` chunks at most, each enumerated in Gray-code order on one
/// core. The chunks depend on `S` alone, never on the thread count.
const CHUNK_BITS: u32 = 8;

/// The statistic's Gram, `G_st = <L e_s, L e_t>` for `s != t` (the diagonal is unused), and how far rounding may move
/// a pattern's sum.
pub(super) struct Gram<'a> {
  /// `S x S`, row-major.
  pub(super) values: &'a [f64],
  /// `S`.
  pub(super) subjects: usize,
  /// A pattern within this of the observed sum counts as reaching it, which can only raise `p`.
  pub(super) tolerance: f64,
}

impl Gram<'_> {
  /// `G_st`.
  fn at(&self, s: usize, t: usize) -> f64 {
    self.values[s * self.subjects + t]
  }

  /// `U(eps) = sum over s != t of eps_s eps_t G_st`.
  pub(super) fn statistic(&self, signs: &[f64]) -> f64 {
    let mut total = 0.0;

    for s in 0..self.subjects {
      for t in (0..self.subjects).filter(|&t| t != s) {
        total += signs[s] * signs[t] * self.at(s, t);
      }
    }

    total
  }

  /// How many of the `2^(S-1)` patterns with `eps_0 = +1` reach `observed`, counting every pattern exactly.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Cancelled`] once `cancel` fires, polled per chunk.
  pub(super) fn exact_count(&self, observed: f64, cancel: &Cancel) -> Result<u64, VerdictError> {
    let free = u32::try_from(self.subjects - 1).unwrap_or(0);
    let high = free.min(CHUNK_BITS);
    let low = free - high;

    // An integer sum: the same total in any order, so nothing depends on the thread count.
    (0..1_u64 << high)
      .into_par_iter()
      .map(|chunk| (!cancel.is_cancelled()).then(|| self.chunk_count(chunk, low, observed)))
      .try_reduce(|| 0, |a, b| Some(a + b))
      .ok_or(VerdictError::Cancelled)
  }

  /// The patterns of one chunk that reach `observed`: subjects `1..=low` run through a Gray code, the next ones are
  /// fixed by the bits of `chunk`.
  fn chunk_count(&self, chunk: u64, low: u32, observed: f64) -> u64 {
    let s = self.subjects;
    let mut signs = vec![1.0; s];

    for (bit, sign) in signs.iter_mut().skip(1 + low as usize).enumerate() {
      if chunk >> bit & 1 == 1 {
        *sign = -1.0;
      }
    }

    // `r_s = sum over t != s of G_st eps_t`; a flip of subject j moves U by -4 eps_j r_j and r by -2 eps_j G_tj.
    let mut pulls: Vec<f64> = (0..s)
      .map(|a| (0..s).filter(|&b| b != a).map(|b| self.at(a, b) * signs[b]).sum())
      .collect();
    let mut sum = self.statistic(&signs);
    let threshold = observed - self.tolerance;
    let mut count = u64::from(sum >= threshold);

    for step in 1..1_u64 << low {
      let j = 1 + step.trailing_zeros() as usize;
      let old = signs[j];

      sum -= 4.0 * old * pulls[j];

      for (t, pull) in pulls.iter_mut().enumerate() {
        if t != j {
          *pull -= 2.0 * old * self.at(t, j);
        }
      }

      signs[j] = -old;
      count += u64::from(sum >= threshold);
    }

    count
  }

  /// How many of `draws` seeded patterns (each sign of subjects `1..S` a coin of its own stream, `eps_0 = +1`) reach
  /// `observed`.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Cancelled`] once `cancel` fires.
  pub(super) fn drawn_count(&self, observed: f64, draws: u32, seed: u64, cancel: &Cancel) -> Result<u64, VerdictError> {
    let threshold = observed - self.tolerance;

    // One sign buffer per task, refilled for each draw; the counts are an integer sum, the same in any order.
    (0..draws)
      .into_par_iter()
      .map_init(
        || vec![1.0; self.subjects],
        |signs, draw| {
          if cancel.is_cancelled() {
            return None;
          }

          let mut stream = Stream::new(seed, u64::from(draw));

          for (s, sign) in signs.iter_mut().enumerate() {
            *sign = if s > 0 && stream.coin() { -1.0 } else { 1.0 };
          }

          Some(u64::from(self.statistic(signs) >= threshold))
        },
      )
      .try_reduce(|| 0, |a, b| Some(a + b))
      .ok_or(VerdictError::Cancelled)
  }
}
