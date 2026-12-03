//! Bootstrap intervals that resample clusters of queries, each query weighted: the intervals of a split over stimuli,
//! where the queries of one sentence are not independent, and of a mean that weighs each word once.

use rayon::prelude::*;
use the_store::Cancel;

use super::bootstrap::{Interval, percentile_interval};
use super::rng::Bound;
use super::{Bootstrap, Stream};
use crate::VerdictError;

/// How a bootstrap groups and weighs the queries it resamples: each query's cluster (dense, from 0), drawn whole
/// with replacement, and each query's weight in the mean.
///
/// A resample's statistic is `sum(w x) / sum(w)` over the queries of the clusters it drew, each as often as drawn; on
/// the sample itself that is the weighted mean, so weights `1 / n_word` give the mean over words of each word's mean.
///
/// # Examples
///
/// ```
/// use the_verdict::Resampling;
///
/// // Three queries, the first two of one sentence; the third query's word was read once, the others' twice.
/// let resampling = Resampling::new(vec![0, 0, 1], vec![0.5, 0.5, 1.0])?;
///
/// assert_eq!((resampling.queries(), resampling.clusters()), (3, 2));
/// assert!(Resampling::new(vec![0, 2], vec![1.0, 1.0]).is_err(), "cluster ids are dense");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Resampling {
  /// Each query's cluster, dense from 0.
  cluster: Vec<u32>,
  /// Each query's weight.
  weight: Vec<f64>,
  /// The number of clusters.
  clusters: usize,
}

impl Resampling {
  /// Clusters `cluster` (dense from 0) and weights `weight`, one each per query.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Unpaired`] when the two differ in length, a cluster id is skipped, or a weight is not finite and
  /// positive.
  pub fn new(cluster: Vec<u32>, weight: Vec<f64>) -> Result<Self, VerdictError> {
    if cluster.len() != weight.len() {
      return Err(VerdictError::Unpaired(format!(
        "{} clusters for {} weights",
        cluster.len(),
        weight.len()
      )));
    }

    if let Some(bad) = weight.iter().find(|&&w| !(w.is_finite() && w > 0.0)) {
      return Err(VerdictError::Unpaired(format!(
        "a query weight of {bad}: weights are finite and positive"
      )));
    }

    let clusters = cluster.iter().map(|&id| id as usize + 1).max().unwrap_or(0);
    let mut seen = vec![false; clusters];

    for &id in &cluster {
      seen[id as usize] = true;
    }

    if let Some(missing) = seen.iter().position(|&seen| !seen) {
      return Err(VerdictError::Unpaired(format!(
        "cluster {missing} of {clusters} has no query: cluster ids are dense"
      )));
    }

    Ok(Self {
      cluster,
      weight,
      clusters,
    })
  }

  /// Every query its own cluster, weighted `weight`.
  ///
  /// # Errors
  ///
  /// As [`Resampling::new`].
  pub fn weighted(weight: Vec<f64>) -> Result<Self, VerdictError> {
    let cluster = (0..weight.len())
      .map(|at| u32::try_from(at).unwrap_or(u32::MAX))
      .collect();

    Self::new(cluster, weight)
  }

  /// Clusters by `keys` (any id per query, one cluster per distinct id, numbered in order of first sight), every
  /// query weighted 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::Resampling;
  ///
  /// assert_eq!(Resampling::by_keys(&[40, 7, 40]).clusters(), 2);
  /// ```
  #[must_use]
  pub fn by_keys(keys: &[u64]) -> Self {
    let cluster = dense_ids(keys);
    let clusters = cluster.iter().map(|&id| id as usize + 1).max().unwrap_or(0);

    Self {
      weight: vec![1.0; cluster.len()],
      cluster,
      clusters,
    }
  }

  /// The same clusters, each query weighted `weight`.
  ///
  /// # Errors
  ///
  /// As [`Resampling::new`].
  pub fn with_weights(self, weight: Vec<f64>) -> Result<Self, VerdictError> {
    Self::new(self.cluster, weight)
  }

  /// The queries.
  #[must_use]
  pub fn queries(&self) -> usize {
    self.cluster.len()
  }

  /// The clusters a resample draws from.
  #[must_use]
  pub fn clusters(&self) -> usize {
    self.clusters
  }
}

/// Each of `keys` as a dense id, numbered in order of first sight.
///
/// # Examples
///
/// ```
/// assert_eq!(the_verdict::dense_ids(&[40, 7, 40, 9]), [0, 1, 0, 2]);
/// ```
#[must_use]
pub fn dense_ids(keys: &[u64]) -> Vec<u32> {
  let mut ids = std::collections::HashMap::with_capacity(keys.len());

  keys
    .iter()
    .map(|key| {
      let next = u32::try_from(ids.len()).unwrap_or(u32::MAX);

      *ids.entry(*key).or_insert(next)
    })
    .collect()
}

/// The bootstrap intervals over clusters: each column's plain interval and each pair's paired
/// interval, every resample drawing `clusters` cluster indexes once for every column.
///
/// # Errors
///
/// [`VerdictError::Unpaired`] when a column's length is not the resampling's queries or a pair names a column past
/// them; [`VerdictError::Cancelled`] when `cancel` fired.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Bootstrap, Resampling, cluster_intervals};
///
/// // Ten sentences of ten queries each, every query of a sentence alike: ten independent values, not a hundred.
/// let values: Vec<f64> = (0..100).map(|at| f64::from(at / 10 % 2)).collect();
/// let sentences = Resampling::by_keys(&(0..100).map(|at| at / 10).collect::<Vec<u64>>());
/// let queries = Resampling::by_keys(&(0..100).collect::<Vec<u64>>());
///
/// let width = |resampling: &Resampling| -> Result<f64, the_verdict::VerdictError> {
///   let (plain, _) = cluster_intervals(&[&values], &[], resampling, &Bootstrap::default(), &Cancel::new())?;
///   Ok(plain[0].high - plain[0].low)
/// };
///
/// assert!(width(&sentences)? > 2.0 * width(&queries)?, "clusters widen the interval");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn cluster_intervals(
  columns: &[&[f64]],
  pairs: &[(usize, usize)],
  resampling: &Resampling,
  options: &Bootstrap,
  cancel: &Cancel,
) -> Result<(Vec<Interval>, Vec<Interval>), VerdictError> {
  let n = resampling.queries();

  if let Some(column) = columns.iter().find(|column| column.len() != n) {
    return Err(VerdictError::Unpaired(format!(
      "a column of {} values for {n} resampled queries",
      column.len()
    )));
  }

  if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a >= columns.len() || b >= columns.len()) {
    return Err(VerdictError::Unpaired(format!(
      "pair ({a}, {b}) of {} columns",
      columns.len()
    )));
  }

  if n == 0 || options.resamples == 0 {
    let unknown = |count: usize| vec![Interval::unknown(options.level); count];

    return Ok((unknown(columns.len()), unknown(pairs.len())));
  }

  let table = cluster_table(columns, resampling, options, cancel).ok_or(VerdictError::Cancelled)?;

  let paired = pairs
    .iter()
    .map(|&(a, b)| {
      let differences = table[a].iter().zip(&table[b]).map(|(x, y)| x - y).collect();

      percentile_interval(differences, options.level)
    })
    .collect();
  let plain = table
    .into_iter()
    .map(|means| percentile_interval(means, options.level))
    .collect();

  Ok((plain, paired))
}

/// The weighted mean of every column in each resample, `table[column][resample]`, from per-cluster sums: each
/// resample draws its clusters once, from its own stream, and sums them in draw order, so the table does not depend
/// on the thread count. `None` once `cancel` fires.
fn cluster_table(
  columns: &[&[f64]],
  resampling: &Resampling,
  options: &Bootstrap,
  cancel: &Cancel,
) -> Option<Vec<Vec<f64>>> {
  let width = columns.len();
  let clusters = resampling.clusters;
  let resamples = options.resamples as usize;

  // Per cluster: its weight, then each column's weighted sum. One pass over the queries in their order, so every
  // cluster's sums add in one order; it is linear and small beside the resamples, so it stays sequential.
  let mut weights = vec![0.0; clusters];
  let mut sums = vec![0.0; clusters * width];

  for (query, (&cluster, &weight)) in resampling.cluster.iter().zip(&resampling.weight).enumerate() {
    let cluster = cluster as usize;

    weights[cluster] += weight;

    for (sum, column) in sums[cluster * width..(cluster + 1) * width].iter_mut().zip(columns) {
      *sum += weight * column[query];
    }
  }

  let bound = Bound::new(clusters as u64)?;
  let mut rows = vec![0.0; resamples * width];

  let finished = rows.par_chunks_mut(width).enumerate().all(|(resample, row)| {
    if cancel.is_cancelled() {
      return false;
    }

    let mut stream = Stream::new(options.seed, resample as u64);
    let mut total = 0.0;

    for _ in 0..clusters {
      let cluster = usize::try_from(stream.below_bound(bound)).unwrap_or(0);

      total += weights[cluster];

      for (value, sum) in row.iter_mut().zip(&sums[cluster * width..(cluster + 1) * width]) {
        *value += sum;
      }
    }

    for value in row.iter_mut() {
      *value /= total;
    }

    true
  });

  if !finished {
    return None;
  }

  Some(
    (0..width)
      .map(|column| rows.iter().skip(column).step_by(width).copied().collect())
      .collect(),
  )
}
