//! [`Bits`]: a lower confidence bound on the bits a ranking's first-positive rank carries, `log2 N - H(R)`, from
//! held-out clusters (subjects or recordings) scored by one model that saw none of them, or under held-out stimuli
//! that trained on them but not on the sentences scored, or the typed refusal that says why no such bound can be
//! claimed.
//!
//! The bound is the CDF form over clusters: per cluster the unweighted fraction of its queries' hit probabilities at
//! each cut of [`BITS_CUTS`] below `N`, the unweighted mean over clusters, a one-sided Chernoff-KL lower bound at each
//! cut with `C` clusters as the units, and the largest upper entropy those bounds allow, read in closed form from the
//! least concave majorant. Its claim is narrow: the cluster-equal-weighted rank law of clusters like these, under this
//! one model, on this gallery of `N`. A bound on one gallery is never compared with one on another.

mod bound;
mod card;
mod clusters;
#[cfg(test)]
mod tests;

use std::fmt;

use serde::{Deserialize, Serialize};
use the_store::{Closed, Key};

pub use bound::BITS_CUTS;
pub(crate) use card::card_bits;

use crate::gallery::short_key;
use crate::metric::nan_f64;
use crate::{FloorSpec, HeldOut, MetricName};
use bound::{Cdfs, Units, bound, cuts_below};
use clusters::{admitted, cluster_mean, cluster_sizes};

/// The miss probability every scorecard's bits bound is made at.
pub const BITS_ALPHA: f64 = 0.05;

/// The estimand of the cluster form when the clusters are held out, with `{n}` for the gallery size.
const CLUSTER_ESTIMAND: &str = "cluster-equal-weighted rank law of clusters like these, scored by this one model that \
                                saw none of them, on a gallery of N = {n}; clusters assumed independent given the \
                                stimuli";

/// The estimand of the cluster form when the stimuli are held out and the clusters trained, with `{n}` for the
/// gallery size.
const STIMULI_ESTIMAND: &str = "cluster-equal-weighted rank law of these clusters, scored by this one model that \
                                trained on them but not on these sentences, on a gallery of N = {n}; clusters assumed \
                                independent given the stimuli";

/// The label of the pooled form: a different estimand, under a different assumption; every bound carries it as
/// [`BitsBound::pooled_label`].
pub(crate) const POOLED_LABEL: &str =
  "query-weighted; these clusters, this model; queries assumed independent given cluster and position";

/// What a cluster of queries is: the unit the bound treats as independent.
///
/// # Examples
///
/// ```
/// use the_verdict::ClusterKey;
///
/// assert_eq!(ClusterKey::default(), ClusterKey::Subject);
/// assert_eq!(ClusterKey::Recording.name(), "recording");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ClusterKey {
  /// A held-out subject's queries.
  #[default]
  Subject,
  /// One recording's queries.
  Recording,
}

/// Why no bits bound is claimed.
///
/// # Examples
///
/// ```
/// use the_verdict::BitsRefusalKind;
///
/// assert_eq!(BitsRefusalKind::ModelsDiffer.name(), "models_differ");
/// assert!(BitsRefusalKind::ModelsDiffer.reason().contains("leave-one-subject-out"));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum BitsRefusalKind {
  /// The scorecard was made before the bound existed.
  #[default]
  NotComputed,
  /// No query was scored.
  NoQueries,
  /// The inputs disagree in length.
  Malformed,
  /// Nothing declares one model that saw none of the clusters.
  ModelUndeclared,
  /// The clusters were scored by different models.
  ModelsDiffer,
  /// The number of candidates differs between queries.
  GalleryVaries,
  /// Fewer than two clusters.
  TooFewClusters,
}

impl BitsRefusalKind {
  /// The reason, in a sentence.
  ///
  /// # Examples
  ///
  /// See [`BitsRefusalKind`].
  #[must_use]
  pub const fn reason(self) -> &'static str {
    match self {
      Self::NotComputed => "not computed: the scorecard was made before the bound",
      Self::NoQueries => "no query was scored",
      Self::Malformed => "the per-query columns disagree in length",
      Self::ModelUndeclared => "nothing declares one model that saw none of the clusters",
      Self::ModelsDiffer => {
        "the clusters were scored by different models (as under leave-one-subject-out, where each fold's model \
         trains on the other clusters), so they are not independent units"
      }
      Self::GalleryVaries => "the gallery size varies by query, and the bound needs one N",
      Self::TooFewClusters => "fewer than 2 clusters",
    }
  }
}

/// A typed refusal: its kind and what was found.
///
/// # Examples
///
/// ```
/// use the_verdict::{BitsRefusal, BitsRefusalKind};
///
/// let refusal = BitsRefusal { kind: BitsRefusalKind::TooFewClusters, detail: "1 cluster".into() };
/// assert_eq!(refusal.to_string(), "fewer than 2 clusters (1 cluster)");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{} ({detail})", kind.reason())]
pub struct BitsRefusal {
  /// Why.
  pub kind: BitsRefusalKind,
  /// What was found.
  pub detail: String,
}

impl BitsRefusal {
  /// A refusal of `kind` with `detail`.
  fn new(kind: BitsRefusalKind, detail: impl Into<String>) -> Self {
    Self {
      kind,
      detail: detail.into(),
    }
  }
}

/// What a bits bound depends on.
///
/// # Examples
///
/// See [`Bits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BitsBasis {
  /// The number of clusters, `C`.
  pub clusters: usize,
  /// What a cluster is.
  pub key: ClusterKey,
  /// The model that scored every cluster.
  pub model: String,
  /// The gallery size, `N`, the same for every query.
  pub n: u32,
  /// The gallery's key, when the bound came from a scorecard.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub gallery_key: Option<Key>,
  /// The cuts of [`BITS_CUTS`] below `N`.
  pub cuts: Vec<u32>,
  /// The miss probability.
  pub alpha: f64,
  /// The scored queries over every cluster.
  pub queries: usize,
  /// What the cluster form bounds, in words.
  pub estimand: String,
}

/// One form of the bound: its CDF at the cuts, the lower bounds on it, and the bits.
///
/// # Examples
///
/// See [`Bits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BitsForm {
  /// The lower confidence bound on `log2 N - H(R)`, in bits.
  #[serde(deserialize_with = "nan_f64")]
  pub lower: f64,
  /// The plug-in value of the same functional, `log2 N - H_up` of the observed cut law, with no slack.
  #[serde(deserialize_with = "nan_f64")]
  pub point: f64,
  /// The mean CDF at each cut.
  pub cdf: Vec<f64>,
  /// The lower bound on it at each cut.
  pub lows: Vec<f64>,
  /// The independent units behind it: clusters, or queries for the pooled form.
  pub units: usize,
}

/// A floor's bound on the same clusters, cuts and `alpha`, or why it has none.
///
/// # Examples
///
/// See [`Bits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BitsFloor {
  /// The floor.
  pub floor: FloorSpec,
  /// Its cluster form's lower bound; NaN when refused.
  #[serde(deserialize_with = "nan_f64")]
  pub lower: f64,
  /// Its plug-in value; NaN when refused.
  #[serde(deserialize_with = "nan_f64")]
  pub point: f64,
  /// Why the floor has no bound on the scorecard's basis, when it has none: it is listed, never dropped.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub refused: Option<BitsRefusal>,
}

/// A bits bound that was computed, with its basis, the pooled form beside it, its chance level and its floors.
///
/// # Examples
///
/// See [`Bits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BitsBound {
  /// [`MetricName::BitsLowerBound`].
  pub name: MetricName,
  /// What it depends on.
  pub basis: BitsBasis,
  /// The cluster form: the claim.
  pub cluster: BitsForm,
  /// The pooled form, every query a unit: a different estimand, named by `pooled_label`.
  pub pooled: BitsForm,
  /// The pooled form's label.
  pub pooled_label: String,
  /// The plug-in value of the queries' chance hits, cluster-weighted: what a scorer that knows no stimulus reaches;
  /// NaN when no chance was given.
  #[serde(deserialize_with = "nan_f64")]
  pub chance: f64,
  /// Every floor of the scorecard, each with its bound on the same clusters or its refusal; none outside a
  /// scorecard.
  pub floors: Vec<BitsFloor>,
}

/// The bits bound of one scoring, or why there is none.
///
/// # Examples
///
/// ```
/// use the_verdict::{Bits, ClusterKey, ClusteredHits, bits_lower_bound};
///
/// // Three subjects, scored by one model on a gallery of 64: every query ranks its positive first.
/// let hits = vec![vec![1.0; 6]; 3];
/// let input = ClusteredHits {
///   key: ClusterKey::Subject,
///   cluster: &[0, 0, 1, 1, 2, 2],
///   models: &["m", "m", "m"],
///   candidates: &[64; 6],
///   ks: &[1, 4, 16],
///   hit_at: &hits,
///   chance: None,
/// };
///
/// let Bits::Bound(bound) = bits_lower_bound(&input, 0.05) else { panic!("one model, three clusters") };
/// assert_eq!(bound.basis.clusters, 3);
/// assert!(bound.cluster.lower > 0.0 && bound.cluster.lower < 6.0, "below log2 64 with 3 clusters");
/// assert!(bound.pooled.lower >= bound.cluster.lower, "six queries give the pooled form more units");
///
/// // Each subject scored by its own model, as leave-one-subject-out folds are: refused.
/// let loso = ClusteredHits { models: &["fold 1", "fold 2", "fold 3"], ..input };
/// assert!(matches!(bits_lower_bound(&loso, 0.05), Bits::Refused(_)));
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Bits {
  /// The bound.
  Bound(Box<BitsBound>),
  /// The refusal.
  Refused(BitsRefusal),
}

impl Default for Bits {
  fn default() -> Self {
    Self::Refused(BitsRefusal::new(BitsRefusalKind::NotComputed, "no bound stored"))
  }
}

impl Bits {
  /// The bound, when one was computed.
  ///
  /// # Examples
  ///
  /// ```
  /// assert!(the_verdict::Bits::default().bound().is_none());
  /// ```
  #[must_use]
  pub fn bound(&self) -> Option<&BitsBound> {
    match self {
      Self::Bound(bound) => Some(bound),
      Self::Refused(_) => None,
    }
  }

  /// A refusal of `kind`.
  fn refused(kind: BitsRefusalKind, detail: impl Into<String>) -> Self {
    Self::Refused(BitsRefusal::new(kind, detail))
  }
}

/// A ranking's per-query hits, grouped into clusters, each with the model that scored it.
///
/// # Examples
///
/// See [`Bits`].
#[derive(Clone, Copy, Debug)]
pub struct ClusteredHits<'a> {
  /// What a cluster is.
  pub key: ClusterKey,
  /// Each query's cluster, an index into `models`.
  pub cluster: &'a [u32],
  /// Each cluster's model.
  pub models: &'a [&'a str],
  /// Each query's number of candidates, `N_q`.
  pub candidates: &'a [u32],
  /// The cut-offs of `hit_at`, which must hold every cut of [`BITS_CUTS`] below `N`.
  pub ks: &'a [u32],
  /// Per cut-off, each query's probability that its first positive is within it.
  pub hit_at: &'a [Vec<f64>],
  /// Per cut-off, each query's chance hit probability, when known.
  pub chance: Option<&'a [Vec<f64>]>,
}

/// The CDF form's lower bound on `log2 N - H(R)` over the clusters of `hits`, with the pooled form beside it, or the
/// refusal that says why it cannot be claimed.
///
/// Per cluster, the unweighted mean of its queries' hit probabilities at each cut; the unweighted mean of those over
/// clusters; one-sided Chernoff-KL lower bounds at `alpha / J` with `C` units; and the least concave majorant's upper
/// entropy. The pooled form repeats this with every query as a unit and the query-weighted mean. With probability at
/// least `1 - alpha` the cluster form is at most the bits of the cluster-equal-weighted rank law of clusters like
/// these, under this one model, on this gallery of `N`, assuming the clusters independent given the stimuli.
///
/// It is refused when the clusters were scored by different models (a leave-one-subject-out sweep), when `N`
/// differs between queries, when fewer than two clusters hold queries, and when the columns disagree. A cut the
/// ranking lacks refuses it as malformed.
///
/// # Examples
///
/// See [`Bits`].
#[must_use]
pub fn bits_lower_bound(hits: &ClusteredHits<'_>, alpha: f64) -> Bits {
  let (clusters, model, n) = match admitted(hits) {
    Ok(admitted) => admitted,
    Err(refused) => return refused,
  };

  let queries = hits.cluster.len();
  let cuts = cuts_below(n);
  let Some(columns) = cuts
    .iter()
    .map(|cut| {
      hits
        .ks
        .iter()
        .position(|k| k == cut)
        .map(|at| hits.hit_at[at].as_slice())
    })
    .collect::<Option<Vec<&[f64]>>>()
  else {
    return Bits::refused(
      BitsRefusalKind::Malformed,
      format!("the ranking lacks a cut of {cuts:?}"),
    );
  };

  let sizes = cluster_sizes(hits.cluster, hits.models.len());
  let cdfs = Cdfs {
    cluster: columns
      .iter()
      .map(|column| cluster_mean(column, hits.cluster, &sizes))
      .collect(),
    pooled: columns.iter().map(|column| crate::stats::mean(column)).collect(),
    chance: hits.chance.and_then(|chance| {
      cuts
        .iter()
        .map(|cut| {
          let at = hits.ks.iter().position(|k| k == cut)?;

          Some(cluster_mean(&chance[at], hits.cluster, &sizes))
        })
        .collect()
    }),
  };
  let units = Units {
    clusters,
    queries,
    key: hits.key,
    model,
    n,
    held_out: HeldOut::Subjects,
  };

  bound(cdfs, &units, &cuts, alpha)
}

impl fmt::Display for Bits {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let bound = match self {
      Self::Refused(refusal) => return write!(f, "bits lower bound: refused, {refusal}"),
      Self::Bound(bound) => bound,
    };

    let BitsBound {
      basis, cluster, pooled, ..
    } = &**bound;
    let cuts: Vec<String> = basis.cuts.iter().map(u32::to_string).collect();

    write!(
      f,
      "bits lower bound {:.4} bits (point {:.4}, chance {:.4})\n  claim: with probability at least {}, log2 N - H(R) \
       >= {:.4} for the {}\n  basis: {} clusters by {}, {} queries, model {}, gallery of N = {}",
      cluster.lower,
      cluster.point,
      bound.chance,
      1.0 - basis.alpha,
      cluster.lower,
      basis.estimand,
      basis.clusters,
      basis.key.name(),
      basis.queries,
      basis.model,
      basis.n,
    )?;

    if let Some(key) = &basis.gallery_key {
      write!(f, " (key {})", short_key(key))?;
    }

    write!(
      f,
      ", cuts {}, alpha {}; R is the first positive's rank; never compared across galleries\n  pooled form: {:.4} \
       bits over {} queries ({})",
      cuts.join(", "),
      basis.alpha,
      pooled.lower,
      pooled.units,
      bound.pooled_label
    )?;

    for floor in &bound.floors {
      match &floor.refused {
        Some(refusal) => write!(f, "\n  floor {}: refused, {refusal}", floor.floor)?,
        None => write!(
          f,
          "\n  floor {}: lower bound {:.4} bits (point {:.4}), same clusters, cuts and alpha",
          floor.floor, floor.lower, floor.point
        )?,
      }
    }

    Ok(())
  }
}
