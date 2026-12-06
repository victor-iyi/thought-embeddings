//! Which hits a bits bound admits (one model, one gallery size, two clusters or more), and their means per cluster.

use super::{Bits, BitsRefusalKind, ClusteredHits};
use crate::stats::as_f64;

/// The clusters, their one model and the one gallery size of `hits`, or the refusal that says why no bound is
/// claimed.
pub(super) fn admitted<'a>(hits: &ClusteredHits<'a>) -> Result<(usize, &'a str, u32), Bits> {
  let queries = hits.cluster.len();

  if queries == 0 {
    return Err(Bits::refused(BitsRefusalKind::NoQueries, "0 queries"));
  }

  let shaped = hits.candidates.len() == queries
    && hits.hit_at.len() == hits.ks.len()
    && hits.hit_at.iter().all(|column| column.len() == queries)
    && hits.cluster.iter().all(|&c| (c as usize) < hits.models.len())
    && hits
      .chance
      .is_none_or(|chance| chance.len() == hits.ks.len() && chance.iter().all(|column| column.len() == queries));

  if !shaped {
    return Err(Bits::refused(BitsRefusalKind::Malformed, format!("{queries} queries")));
  }

  let mut present = vec![false; hits.models.len()];

  for &c in hits.cluster {
    present[c as usize] = true;
  }

  let mut models: Vec<&str> = hits
    .models
    .iter()
    .zip(&present)
    .filter(|&(_, &here)| here)
    .map(|(&model, _)| model)
    .collect();

  let clusters = models.len();

  models.sort_unstable();
  models.dedup();

  if models.len() > 1 {
    return Err(Bits::refused(
      BitsRefusalKind::ModelsDiffer,
      format!("{clusters} clusters, {} models", models.len()),
    ));
  }

  let (smallest, largest) = hits
    .candidates
    .iter()
    .fold((u32::MAX, 0), |(low, high), &n| (low.min(n), high.max(n)));

  if smallest != largest {
    return Err(Bits::refused(
      BitsRefusalKind::GalleryVaries,
      format!("{smallest} to {largest} candidates"),
    ));
  }

  if clusters < 2 {
    return Err(Bits::refused(
      BitsRefusalKind::TooFewClusters,
      format!("{clusters} cluster"),
    ));
  }

  Ok((clusters, models[0], largest))
}

/// The queries of each cluster.
pub(super) fn cluster_sizes(cluster: &[u32], clusters: usize) -> Vec<usize> {
  let mut sizes = vec![0; clusters];

  for &c in cluster {
    sizes[c as usize] += 1;
  }

  sizes
}

// Sequential: one pass of a few thousand additions per cut, too little to pay for a dispatch.
/// The unweighted mean over the clusters that hold queries of each cluster's mean of `values`.
pub(super) fn cluster_mean(values: &[f64], cluster: &[u32], sizes: &[usize]) -> f64 {
  let mut sums = vec![0.0; sizes.len()];

  for (&value, &c) in values.iter().zip(cluster) {
    sums[c as usize] += value;
  }

  let means: Vec<f64> = sums
    .iter()
    .zip(sizes)
    .filter(|&(_, &size)| size > 0)
    .map(|(&sum, &size)| sum / as_f64(size))
    .collect();

  crate::stats::mean(&means)
}
