//! [`rank`]: every query of a gallery through the kernel, in blocks, with the exclusion rule and chance per query;
//! [`rank_many`]: several score sources of one gallery in that same pass.

mod balanced;
mod chance;
mod many;
mod sums;

#[cfg(test)]
mod tests;

use std::sync::atomic::AtomicUsize;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

pub use balanced::Balanced;
pub(crate) use many::rank_many_counted;
pub use many::{rank_many, rank_many_with_budget};
pub use sums::CutSums;

use crate::kernel::rank_percentile;
use crate::{Gallery, ScoreSource, VerdictError};

/// The top-K cut-offs a scorecard reports, and the per-query columns every ranking a scorecard reads holds.
pub const KS: [u32; 3] = [1, 5, 10];

/// The most queries scored per task: one dense product of this many rows against the universe.
const BLOCK_ROWS: usize = 32;

/// The bytes of scores a ranking holds at once, over all its tasks; a task scores fewer rows (down to one) when the
/// universe is large enough that [`BLOCK_ROWS`] of them would not fit its share.
pub(crate) const SCORE_BUDGET_BYTES: usize = 64 << 20;

/// The chance level of each scored query: what a scorer that knows nothing of the query's stimulus expects.
///
/// On a text gallery (one candidate per text) that is a uniformly random ranking of the candidates. On a reader
/// gallery (one candidate per reading, blocks of uneven size) it is the mean of the query's own first-hit
/// expectations over the candidate stimuli read by the same candidate subjects as its own, so a scorer that tells
/// subjects apart but knows no stimulus scores at it on average.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Chance {
  /// Per K (in [`Ranking::ks`] order), the probability that the first positive is within the top K.
  pub hit_at: Vec<Vec<f64>>,
  /// The expected reciprocal rank.
  pub reciprocal: Vec<f64>,
  /// The expected rank percentile: `chance_rank_percentile(n, k)` on a text gallery.
  pub rank_percentile: Vec<f64>,
}

/// Every scored query of one gallery and score source, in query order, with the queries it could not score counted.
///
/// A query is scored only when it has enough candidates and at least one positive among them; otherwise it is
/// excluded and counted in `excluded_no_positive`, never scored zero. Exclusion depends on the gallery alone, so two
/// rankings of one gallery (a model and a floor) score the same queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ranking {
  /// The top-K cut-offs of `hit_at`.
  pub ks: Vec<u32>,
  /// The gallery query index of each scored query.
  pub queries: Vec<u32>,
  /// The reading row of each scored query.
  pub rows: Vec<u32>,
  /// The number of candidates of each scored query.
  pub candidates: Vec<u32>,
  /// The number of positives among them.
  pub positives: Vec<u32>,
  /// The expected rank of the first positive.
  pub rank: Vec<f64>,
  /// The expected reciprocal rank.
  pub reciprocal: Vec<f64>,
  /// The rank percentile, `1 - (rank - 1) / max(n - 1, 1)`.
  pub rank_percentile: Vec<f64>,
  /// Per K, the probability that the first positive is within the top K.
  pub hit_at: Vec<Vec<f64>>,
  /// Each scored query's chance level.
  pub chance: Chance,
  /// The hits at the bits cuts, summed per held-out subject, when the ranking was made for a scorecard
  /// ([`rank_for_card`]); `None` otherwise.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub sums: Option<CutSums>,
  /// The labelled queries offered.
  pub total: usize,
  /// The labelled queries excluded for lacking a positive or enough candidates.
  pub excluded_no_positive: usize,
  /// Query rows dropped for having no stimulus.
  pub unlabelled: usize,
}

impl Ranking {
  /// The number of scored queries: the denominator of every pooled value.
  #[must_use]
  pub fn scored(&self) -> usize {
    self.rows.len()
  }

  /// The per-query hit probabilities at cut-off `k`, when `k` was ranked.
  #[must_use]
  pub fn hits(&self, k: u32) -> Option<&[f64]> {
    let index = self.ks.iter().position(|&cut| cut == k)?;

    Some(&self.hit_at[index])
  }

  /// The per-query chance of a hit at cut-off `k`, when `k` was ranked.
  #[must_use]
  pub fn chance_hits(&self, k: u32) -> Option<&[f64]> {
    let index = self.ks.iter().position(|&cut| cut == k)?;

    Some(&self.chance.hit_at[index])
  }

  /// Checks that `other` scored exactly the same queries, so per-query values pair up.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Unpaired`] when it did not.
  pub fn check_paired(&self, other: &Self) -> Result<(), VerdictError> {
    if self.rows != other.rows || self.candidates != other.candidates {
      return Err(VerdictError::Unpaired(format!(
        "{} scored queries against {}, or different candidate sets",
        self.rows.len(),
        other.rows.len()
      )));
    }

    Ok(())
  }
}

/// One scored query, before the columns are assembled.
struct Scored {
  /// The gallery query index.
  query: u32,
  /// The query's subject.
  subject: u32,
  /// The reading row.
  row: u32,
  /// Candidates.
  candidates: u32,
  /// Positives among them.
  positives: u32,
  /// Expected rank.
  rank: f64,
  /// Expected reciprocal rank.
  reciprocal: f64,
  /// Hit probabilities per cut-off of the pass.
  hits: Vec<f64>,
  /// Chance hit probabilities per cut-off of the pass.
  chance_hits: Vec<f64>,
  /// Chance rank.
  chance_rank: f64,
  /// Chance reciprocal rank.
  chance_reciprocal: f64,
}

/// Ranks every query of `gallery` with scores from `source` at the cut-offs `ks`.
///
/// Queries are scored in blocks, each block a dense product against the whole universe followed by the ranking of its
/// queries, one block per task on the caller's rayon pool with no barrier between blocks. Results are collected in
/// query order, and each score is a dot product summed in an order fixed by the vector width, so nothing depends on
/// the thread count or the block size. Score memory is bounded by bytes, not by queries: 64 MiB over all tasks,
/// except that one row per task is always held.
///
/// # Errors
///
/// [`VerdictError::Shape`] when `source` does not score exactly the gallery's queries against its universe,
/// [`VerdictError::NothingScored`] when no query could be scored, and [`VerdictError::Cancelled`] when `cancel` is
/// set before a block starts.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Gallery, GallerySpec, Precomputed, ReadingColumns, Readings, rank};
///
/// // Subject A's one reading is ranked against B's two: the right text scores higher.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 1, 1],
///   task: vec![0; 3],
///   stimulus: vec![7, 7, 8],
///   length: vec![0; 3],
///   recording: None,
/// })?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
/// // One row per query, one column per universe entry (A's own reading is never a candidate).
/// let scores = Precomputed::new(vec![1.0, 0.8, 0.2], 3)?;
///
/// let ranking = rank(&gallery, &scores, &[1], &Cancel::new())?;
///
/// assert_eq!(ranking.scored(), 1);
/// assert_eq!(ranking.rank[0], 1.0);
/// assert_eq!(ranking.chance.rank_percentile[0], 0.5);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn rank(gallery: &Gallery, source: &dyn ScoreSource, ks: &[u32], cancel: &Cancel) -> Result<Ranking, VerdictError> {
  rank_with_budget(gallery, source, ks, cancel, SCORE_BUDGET_BYTES)
}

/// [`rank`] with the scores of all its tasks held to `budget` bytes instead of 64 MiB (one row per task at least).
///
/// The ranking is the same for every budget: only how many queries a task scores at once changes.
///
/// # Errors
///
/// As [`rank`].
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Gallery, GallerySpec, Precomputed, ReadingColumns, Readings, rank, rank_with_budget};
///
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 1, 1],
///   task: vec![0; 3],
///   stimulus: vec![7, 7, 8],
///   length: vec![0; 3],
///   recording: None,
/// })?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
/// let scores = Precomputed::new(vec![1.0, 0.8, 0.2], 3)?;
///
/// let tight = rank_with_budget(&gallery, &scores, &[1], &Cancel::new(), 1)?;
///
/// assert_eq!(tight, rank(&gallery, &scores, &[1], &Cancel::new())?);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn rank_with_budget(
  gallery: &Gallery,
  source: &dyn ScoreSource,
  ks: &[u32],
  cancel: &Cancel,
  budget: usize,
) -> Result<Ranking, VerdictError> {
  rank_counted(gallery, source, ks, false, cancel, budget, &AtomicUsize::new(0))
}

/// Ranks every query of `gallery` with scores from `source` as a scorecard reads it: per query at [`KS`], with the
/// hits at every bits cut below the universe summed per held-out subject ([`Ranking::sums`]) for its bits bound.
///
/// The per-query columns are [`rank`]'s at [`KS`], bit for bit; the bits cuts cost a comparison each per tied
/// position in the pass, and a few numbers per subject in the ranking.
///
/// # Errors
///
/// As [`rank`].
///
/// # Examples
///
/// See [`CutSums`].
pub fn rank_for_card(gallery: &Gallery, source: &dyn ScoreSource, cancel: &Cancel) -> Result<Ranking, VerdictError> {
  rank_counted(
    gallery,
    source,
    &KS,
    true,
    cancel,
    SCORE_BUDGET_BYTES,
    &AtomicUsize::new(0),
  )
}

/// [`rank_with_budget`], adding one to `passes` for each query whose candidates it lists, and with `sums` the hits at
/// the bits cuts summed per subject ([`rank_for_card`]).
pub(crate) fn rank_counted(
  gallery: &Gallery,
  source: &dyn ScoreSource,
  ks: &[u32],
  sums: bool,
  cancel: &Cancel,
  budget: usize,
  passes: &AtomicUsize,
) -> Result<Ranking, VerdictError> {
  // One source through the pass every ranking takes: the same blocks, the same order, the same bits.
  let mut rankings = many::rank_many_counted(gallery, &[source], ks, sums, cancel, budget, passes)?;

  rankings
    .pop()
    .ok_or_else(|| VerdictError::Shape("one source ranked into no ranking".into()))
}

/// What [`assemble`] turns into a ranking besides the scored queries: the cut-offs and the gallery's counts.
struct Shape<'a> {
  /// The per-query cut-offs.
  ks: &'a [u32],
  /// The cut-offs the pass ranked at: `ks` and, with sums, the bits cuts.
  cuts: &'a [u32],
  /// The labelled queries offered.
  total: usize,
  /// Those excluded.
  excluded: usize,
  /// Query rows without a stimulus.
  unlabelled: usize,
}

/// Turns the scored queries into columns at `shape.ks`, and into `summer`'s sums when given.
fn assemble(scored: Vec<Scored>, shape: &Shape<'_>, mut summer: Option<sums::Summer>) -> Ranking {
  let n = scored.len();
  let ks = shape.ks;

  // Where each per-query cut-off sits among the pass's cuts: in place when the pass ranked at `ks` alone.
  let at: Vec<usize> = ks
    .iter()
    .enumerate()
    .map(|(index, k)| {
      if shape.cuts == ks {
        index
      } else {
        shape.cuts.iter().position(|cut| cut == k).unwrap_or(index)
      }
    })
    .collect();

  let mut ranking = Ranking {
    ks: ks.to_vec(),
    queries: Vec::with_capacity(n),
    rows: Vec::with_capacity(n),
    candidates: Vec::with_capacity(n),
    positives: Vec::with_capacity(n),
    rank: Vec::with_capacity(n),
    reciprocal: Vec::with_capacity(n),
    rank_percentile: Vec::with_capacity(n),
    hit_at: vec![Vec::with_capacity(n); ks.len()],
    chance: Chance {
      hit_at: vec![Vec::with_capacity(n); ks.len()],
      reciprocal: Vec::with_capacity(n),
      rank_percentile: Vec::with_capacity(n),
    },
    sums: None,
    total: shape.total,
    excluded_no_positive: shape.excluded,
    unlabelled: shape.unlabelled,
  };

  for query in scored {
    let candidates = query.candidates as usize;

    ranking.queries.push(query.query);
    ranking.rows.push(query.row);
    ranking.candidates.push(query.candidates);
    ranking.positives.push(query.positives);
    ranking.rank.push(query.rank);
    ranking.reciprocal.push(query.reciprocal);
    ranking.rank_percentile.push(rank_percentile(query.rank, candidates));
    ranking.chance.reciprocal.push(query.chance_reciprocal);
    ranking
      .chance
      .rank_percentile
      .push(rank_percentile(query.chance_rank, candidates));

    for (column, &cut) in ranking.hit_at.iter_mut().zip(&at) {
      column.push(query.hits[cut]);
    }

    for (column, &cut) in ranking.chance.hit_at.iter_mut().zip(&at) {
      column.push(query.chance_hits[cut]);
    }

    if let Some(summer) = &mut summer {
      summer.add(query.subject, &query.hits, &query.chance_hits);
    }
  }

  ranking.sums = summer.map(sums::Summer::finish);

  ranking
}
