//! The arithmetic of the bits bound: the cuts below a gallery size, Chernoff-KL lower bounds on the rank's CDF at
//! them, and the largest upper entropy those bounds allow, in closed form.

use crate::stats::as_f64;
use crate::stats::binomial::kl_lower;

/// The cuts of the CDF form, fixed in the code before any rank is seen: the powers of 4 from 1 to `4^10`. A gallery of
/// `N` candidates uses those below `N`.
pub const BITS_CUTS: [u32; 11] = [1, 4, 16, 64, 256, 1024, 4096, 16_384, 65_536, 262_144, 1_048_576];

/// The cuts of [`BITS_CUTS`] below `n`, rising.
pub(super) fn cuts_below(n: u32) -> Vec<u32> {
  BITS_CUTS.iter().copied().filter(|&cut| cut < n).collect()
}

/// One-sided lower bounds on the CDF at each cut, from its mean `cdf` over `units` independent units: each at
/// `alpha / J` (a union over the `J` cuts), then raised to the running maximum, since a CDF never falls.
pub(super) fn cdf_lows(cdf: &[f64], units: usize, alpha: f64) -> Vec<f64> {
  let delta = alpha / as_f64(cdf.len().max(1));
  let mut highest: f64 = 0.0;

  cdf
    .iter()
    .map(|&mean| {
      highest = highest.max(kl_lower(mean, units, delta));

      highest
    })
    .collect()
}

/// `log2 N - max H_up(m)` over the laws `m` on the cut partition whose CDF is at least `lows` at every cut, floored
/// at 0.
///
/// The maximum is the least concave majorant of `(0, 0)`, `(K_j, lows_j)` and `(N, 1)`, read at the cut points: a
/// concave CDF spreads mass as evenly over the ranks as the bounds allow. No optimiser is involved.
pub(super) fn majorant_bits(lows: &[f64], cuts: &[u32], n: u32) -> f64 {
  let (xs, ys) = points(lows, cuts, n);
  let mut hull: Vec<usize> = Vec::with_capacity(xs.len());

  for at in 0..xs.len() {
    // Drop the last hull point while it lies on or under the chord from the one before it to this one.
    while let [.., a, m] = hull[..] {
      if (ys[m] - ys[a]) * (xs[at] - xs[a]) <= (ys[at] - ys[a]) * (xs[m] - xs[a]) {
        hull.pop();
      } else {
        break;
      }
    }

    hull.push(at);
  }

  let mut concave = vec![0.0; xs.len()];

  for pair in hull.windows(2) {
    let (a, z) = (pair[0], pair[1]);

    for at in a..=z {
      concave[at] = ys[a] + (ys[z] - ys[a]) * (xs[at] - xs[a]) / (xs[z] - xs[a]);
    }
  }

  upper_bits(&xs, &concave, n)
}

/// `log2 N - H_up` of the law whose CDF at the cuts is `cdf` (a plug-in, with no confidence slack), floored at 0.
pub(super) fn plug_in_bits(cdf: &[f64], cuts: &[u32], n: u32) -> f64 {
  let (xs, mut ys) = points(cdf, cuts, n);

  // A mean CDF never falls, but clamp so rounding cannot make a negative mass.
  for at in 1..ys.len() {
    ys[at] = ys[at].clamp(ys[at - 1], 1.0);
  }

  upper_bits(&xs, &ys, n)
}

/// The points `(0, 0)`, `(K_j, values_j)`, `(N, 1)`.
fn points(values: &[f64], cuts: &[u32], n: u32) -> (Vec<f64>, Vec<f64>) {
  let xs: Vec<f64> = std::iter::once(0.0)
    .chain(cuts.iter().map(|&cut| f64::from(cut)))
    .chain(std::iter::once(f64::from(n)))
    .collect();
  let ys: Vec<f64> = std::iter::once(0.0)
    .chain(values.iter().map(|&value| value.clamp(0.0, 1.0)))
    .chain(std::iter::once(1.0))
    .collect();

  (xs, ys)
}

/// `log2 N - sum m log2(w / m)` for the law with CDF `cdf` at the points `xs`, uniform between them.
fn upper_bits(xs: &[f64], cdf: &[f64], n: u32) -> f64 {
  let entropy: f64 = xs
    .windows(2)
    .zip(cdf.windows(2))
    .map(|(x, f)| (x[1] - x[0], f[1] - f[0]))
    .filter(|&(_, mass)| mass > 0.0)
    .map(|(width, mass)| mass * (width / mass).log2())
    .sum();

  (f64::from(n).log2() - entropy).max(0.0)
}
