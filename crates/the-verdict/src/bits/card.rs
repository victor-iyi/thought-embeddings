//! The bits bound of a scorecard: its queries clustered by subject, the one model its context declares, and every
//! floor's bound on the same clusters.

use super::{Bits, BitsFloor, BitsRefusalKind, ClusterKey, ClusteredHits, bits_lower_bound};
use crate::{FloorSpec, Gallery, ModelFit, Ranking, Readings};

/// The bits bound of `ranking` on `gallery`, its queries clustered by subject, at `alpha`.
///
/// A scorecard is ranked from one score source, so one model scored every query; the bound is claimed only when
/// that model was declared, which its context's [`ModelFit::check`] has already held against every scored subject.
/// Each floor's bound is taken on the same clusters and cuts.
///
/// # Examples
///
/// Private to the crate; `a_scorecard_bounds_held_out_subjects_of_one_declared_model_and_refuses_one_subject` in this
/// module's tests shows it through [`scorecard()`](crate::scorecard()).
pub(crate) fn card_bits(
  gallery: &Gallery,
  readings: &Readings,
  ranking: &Ranking,
  floors: &[(FloorSpec, Ranking)],
  model: &ModelFit,
  alpha: f64,
) -> Bits {
  let ModelFit::Declared { trained_on } = model else {
    return Bits::refused(
      BitsRefusalKind::ModelUndeclared,
      "the scorecard's model fit is undeclared",
    );
  };

  let id = format!("trained on {}", trained_on.join(", "));
  let models = vec![id.as_str(); readings.subjects().len()];
  let cluster: Vec<u32> = ranking.rows.iter().map(|&row| readings.subject(row as usize)).collect();

  let bound_of = |ranking: &Ranking| bits_lower_bound(&clustered(ranking, &cluster, &models), alpha);

  let mut bits = bound_of(ranking);

  if let Bits::Bound(bound) = &mut bits {
    bound.basis.gallery_key = Some(gallery.key());

    bound.floors = floors
      .iter()
      .filter_map(|(spec, floor)| {
        let floor_bits = bound_of(floor);
        let found = floor_bits.bound()?;

        Some(BitsFloor {
          floor: spec.clone(),
          lower: found.cluster.lower,
          point: found.cluster.point,
        })
      })
      .collect();
  }

  bits
}

/// `ranking`'s hits, each query in the cluster `cluster` names, every cluster scored by its entry of `models`.
fn clustered<'a>(ranking: &'a Ranking, cluster: &'a [u32], models: &'a [&'a str]) -> ClusteredHits<'a> {
  ClusteredHits {
    key: ClusterKey::Subject,
    cluster,
    models,
    candidates: &ranking.candidates,
    ks: &ranking.ks,
    hit_at: &ranking.hit_at,
    chance: Some(&ranking.chance.hit_at),
  }
}
