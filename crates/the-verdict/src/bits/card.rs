//! The bits bound of a scorecard: its queries clustered by subject, the one model its context declares, and every
//! floor's bound on the same clusters, read from each ranking's [`CutSums`].

use super::bound::cuts_below;
use super::{Bits, BitsFloor, BitsRefusalKind, Cdfs, ClusterKey, Units, bound};
use crate::rank::CutSums;
use crate::stats::{as_f64, mean};
use crate::{FloorSpec, Gallery, HeldOut, ModelFit, Ranking};

/// The bits bound of `ranking` on `gallery`, its queries clustered by subject, at `alpha`; its estimand says whether
/// the model saw none of the subjects or, under `held_out` stimuli, trained on them but not on these sentences.
///
/// A scorecard is ranked from one score source, so one model scored every query; the bound is claimed only when
/// that model was declared, which its context's [`ModelFit::check`] has already held against every scored subject.
/// Each floor's bound is taken on the same clusters and cuts, and a floor without one is listed with its refusal.
/// The means are those [`bits_lower_bound`](super::bits_lower_bound) takes of the per-query columns, bit for bit:
/// each sum added the queries in query order.
///
/// # Examples
///
/// Private to the crate; `a_scorecard_bounds_held_out_subjects_of_one_declared_model_and_refuses_one_subject` in this
/// module's tests shows it through [`scorecard()`](crate::scorecard()).
pub(crate) fn card_bits(
  gallery: &Gallery,
  ranking: &Ranking,
  floors: &[(FloorSpec, Ranking)],
  model: &ModelFit,
  held_out: HeldOut,
  alpha: f64,
) -> Bits {
  let ModelFit::Declared { trained_on } = model else {
    return Bits::refused(
      BitsRefusalKind::ModelUndeclared,
      "the scorecard's model fit is undeclared",
    );
  };

  let id = format!("trained on {}", trained_on.join(", "));
  let mut bits = summed_bound(ranking, &id, held_out, alpha);

  if let Bits::Bound(bound) = &mut bits {
    bound.basis.gallery_key = Some(gallery.key());

    bound.floors = floors
      .iter()
      .map(|(spec, floor)| match summed_bound(floor, &id, held_out, alpha) {
        Bits::Bound(found) => BitsFloor {
          floor: spec.clone(),
          lower: found.cluster.lower,
          point: found.cluster.point,
          refused: None,
        },
        Bits::Refused(refusal) => BitsFloor {
          floor: spec.clone(),
          lower: f64::NAN,
          point: f64::NAN,
          refused: Some(refusal),
        },
      })
      .collect();
  }

  bits
}

/// The bound of `ranking`'s sums, every subject scored by `model`, or why it has none: no sums, a gallery size that
/// varies, fewer than two subjects, or a cut the sums lack.
fn summed_bound(ranking: &Ranking, model: &str, held_out: HeldOut, alpha: f64) -> Bits {
  let Some(sums) = &ranking.sums else {
    return Bits::refused(
      BitsRefusalKind::Malformed,
      "the ranking holds no sums at the bits cuts: rank it with `rank_for_card`",
    );
  };

  let queries = ranking.scored();

  if queries == 0 {
    return Bits::refused(BitsRefusalKind::NoQueries, "0 queries");
  }

  let (smallest, largest) = ranking
    .candidates
    .iter()
    .fold((u32::MAX, 0), |(low, high), &n| (low.min(n), high.max(n)));

  if smallest != largest {
    return Bits::refused(
      BitsRefusalKind::GalleryVaries,
      format!("{smallest} to {largest} candidates"),
    );
  }

  let clusters = sums.subjects.len();

  if clusters < 2 {
    return Bits::refused(BitsRefusalKind::TooFewClusters, format!("{clusters} cluster"));
  }

  let cuts = cuts_below(largest);
  let Some(at) = cuts
    .iter()
    .map(|cut| sums.cuts.iter().position(|summed| summed == cut))
    .collect::<Option<Vec<usize>>>()
  else {
    return Bits::refused(
      BitsRefusalKind::Malformed,
      format!("the ranking lacks a cut of {cuts:?}"),
    );
  };

  let cdfs = Cdfs {
    cluster: at.iter().map(|&cut| cluster_mean(sums, &sums.hits[cut])).collect(),
    pooled: at.iter().map(|&cut| sums.pooled[cut] / as_f64(queries)).collect(),
    chance: Some(at.iter().map(|&cut| cluster_mean(sums, &sums.chance[cut])).collect()),
  };
  let units = Units {
    clusters,
    queries,
    key: ClusterKey::Subject,
    model,
    n: largest,
    held_out,
  };

  bound(cdfs, &units, &cuts, alpha)
}

/// The unweighted mean over the clusters of `sums` of each cluster's mean, from its `column` of sums.
fn cluster_mean(sums: &CutSums, column: &[f64]) -> f64 {
  let means: Vec<f64> = column
    .iter()
    .zip(&sums.sizes)
    .map(|(&sum, &size)| sum / as_f64(size as usize))
    .collect();

  mean(&means)
}
