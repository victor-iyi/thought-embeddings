//! The arithmetic of the bits bound: the cuts below a gallery size, Chernoff-KL lower bounds on the rank's CDF at
//! them, and the largest upper entropy those bounds allow, in closed form.

use super::{Bits, BitsBasis, BitsBound, BitsForm, CLUSTER_ESTIMAND, ClusterKey, POOLED_LABEL, STIMULI_ESTIMAND};
use crate::HeldOut;
use crate::MetricName;
use crate::stats::as_f64;
use crate::stats::binomial::kl_lower;

/// The cuts of the CDF form, fixed in the code before any rank is seen: the powers of 4 from 1 to `4^10`. A gallery of
/// `N` candidates uses those below `N`.
pub const BITS_CUTS: [u32; 11] = [1, 4, 16, 64, 256, 1024, 4096, 16_384, 65_536, 262_144, 1_048_576];

/// The cuts of [`BITS_CUTS`] below `n`, rising.
pub(super) fn cuts_below(n: u32) -> Vec<u32> {
  BITS_CUTS.iter().copied().filter(|&cut| cut < n).collect()
}

/// The mean CDFs a bound is read from, at its cuts: over clusters, over queries, and of the chance hits when known.
pub(super) struct Cdfs {
  /// The unweighted mean over clusters of each cluster's mean hit probability.
  pub(super) cluster: Vec<f64>,
  /// The mean over queries.
  pub(super) pooled: Vec<f64>,
  /// The cluster form of the chance hits, when known.
  pub(super) chance: Option<Vec<f64>>,
}

/// What a bound's basis counts and names.
pub(super) struct Units<'a> {
  /// The clusters that hold queries.
  pub(super) clusters: usize,
  /// The scored queries.
  pub(super) queries: usize,
  /// What a cluster is.
  pub(super) key: ClusterKey,
  /// The one model.
  pub(super) model: &'a str,
  /// The one gallery size.
  pub(super) n: u32,
  /// What the model never saw: the clusters, or only the stimuli it scored them on.
  pub(super) held_out: HeldOut,
}

/// The bound of `cdfs` at `cuts` (those of [`BITS_CUTS`] below `units.n`), at `alpha`.
pub(super) fn bound(cdfs: Cdfs, units: &Units<'_>, cuts: &[u32], alpha: f64) -> Bits {
  let n = units.n;
  let chance = cdfs.chance.map_or(f64::NAN, |cdf| plug_in_bits(&cdf, cuts, n));

  let form = |cdf: Vec<f64>, units: usize| {
    let lows = cdf_lows(&cdf, units, alpha);

    BitsForm {
      lower: majorant_bits(&lows, cuts, n),
      point: plug_in_bits(&cdf, cuts, n),
      cdf,
      lows,
      units,
    }
  };

  Bits::Bound(Box::new(BitsBound {
    name: MetricName::BitsLowerBound,
    basis: BitsBasis {
      clusters: units.clusters,
      key: units.key,
      model: units.model.to_owned(),
      n,
      gallery_key: None,
      cuts: cuts.to_vec(),
      alpha,
      queries: units.queries,
      estimand: match units.held_out {
        HeldOut::Subjects => CLUSTER_ESTIMAND,
        HeldOut::Stimuli => STIMULI_ESTIMAND,
      }
      .replace("{n}", &n.to_string()),
    },
    cluster: form(cdfs.cluster, units.clusters),
    pooled: form(cdfs.pooled, units.queries),
    pooled_label: POOLED_LABEL.to_owned(),
    chance,
    floors: Vec::new(),
  }))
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
