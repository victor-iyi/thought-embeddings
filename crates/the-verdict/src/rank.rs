//! [`rank`]: every query of a gallery through the kernel, in blocks, with the exclusion rule and chance per query.

use std::sync::Mutex;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;

use crate::kernel::{first_hit_into, rank_percentile, tied_block};
use crate::{Gallery, ScoreSource, VerdictError};

/// The top-K cut-offs a scorecard reports.
pub const KS: [u32; 3] = [1, 5, 10];

/// The most queries scored per task: one dense product of this many rows against the universe.
const BLOCK_ROWS: usize = 32;

/// The bytes of scores a ranking holds at once, over all its tasks; a task scores fewer rows (down to one) when the
/// universe is large enough that [`BLOCK_ROWS`] of them would not fit its share.
const SCORE_BUDGET_BYTES: usize = 64 << 20;

/// The chance level of each scored query: what a uniformly random ranking of its candidates expects.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Chance {
  /// Per K (in [`Ranking::ks`] order), the probability that the first positive is within the top K.
  pub hit_at: Vec<Vec<f64>>,
  /// The expected reciprocal rank.
  pub reciprocal: Vec<f64>,
  /// The expected rank percentile, `chance_rank_percentile(n, k)`.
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
  /// Hit probabilities per K.
  hits: Vec<f64>,
  /// Chance hit probabilities per K.
  chance_hits: Vec<f64>,
  /// Chance reciprocal rank.
  chance_reciprocal: f64,
}

/// Buffers reused across the queries of one task.
#[derive(Default)]
struct Scratch {
  /// Candidate universe indexes.
  candidates: Vec<u32>,
  /// Their scores.
  scores: Vec<f64>,
  /// Whether each is positive.
  positives: Vec<bool>,
}

/// One task's working memory: the block of universe scores and the per-query scratch.
#[derive(Default)]
struct Workspace {
  /// `rows x universe` scores of one block.
  block: Vec<f64>,
  /// Per-query buffers.
  scratch: Scratch,
}

/// Workspaces handed out to tasks and taken back, so at most as many exist as tasks run at once.
struct Workspaces {
  /// The idle ones.
  idle: Mutex<Vec<Workspace>>,
  /// Scores per block (`rows x universe`).
  scores: usize,
}

impl Workspaces {
  /// An idle workspace, or a new one sized for a block.
  fn take(&self) -> Workspace {
    let idle = self.idle.lock().ok().and_then(|mut idle| idle.pop());

    idle.unwrap_or_else(|| Workspace {
      block: vec![0.0; self.scores],
      scratch: Scratch::default(),
    })
  }

  /// Gives `workspace` back for the next task.
  fn put(&self, workspace: Workspace) {
    if let Ok(mut idle) = self.idle.lock() {
      idle.push(workspace);
    }
  }
}

/// Queries scored per task so that `threads` tasks hold at most `budget` bytes of scores, between one and
/// [`BLOCK_ROWS`].
fn block_rows(universe: usize, threads: usize, budget: usize) -> usize {
  let row_bytes = universe.saturating_mul(size_of::<f64>()).max(1);

  (budget / threads.max(1) / row_bytes).clamp(1, BLOCK_ROWS)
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
  // A source of another shape would shift every query's scores, or panic inside a task.
  source.check(gallery)?;

  let queries = gallery.query_count();
  let universe = gallery.universe_len();

  if cancel.is_cancelled() {
    return Err(VerdictError::Cancelled);
  }

  let mut scored: Vec<Scored> = Vec::with_capacity(queries);

  // With no universe no query has a candidate; there is nothing to score.
  if universe > 0 {
    let rows = block_rows(universe, rayon::current_num_threads(), budget);
    let workspaces = Workspaces {
      idle: Mutex::new(Vec::new()),
      scores: rows.min(queries) * universe,
    };
    let starts: Vec<usize> = (0..queries).step_by(rows).collect();

    let blocks: Vec<Vec<Scored>> = starts
      .par_iter()
      .map(|&first| {
        if cancel.is_cancelled() {
          return Err(VerdictError::Cancelled);
        }

        let last = (first + rows).min(queries);
        let mut workspace = workspaces.take();
        let out = &mut workspace.block[..(last - first) * universe];

        source.fill(first..last, out);

        let block = (first..last)
          .filter_map(|query| {
            let row = &out[(query - first) * universe..(query - first + 1) * universe];

            score_query(gallery, query, row, ks, &mut workspace.scratch)
          })
          .collect();

        workspaces.put(workspace);

        Ok(block)
      })
      .collect::<Result<_, VerdictError>>()?;

    scored.extend(blocks.into_iter().flatten());
  }

  let excluded = queries - scored.len();

  if scored.is_empty() {
    return Err(VerdictError::NothingScored {
      total: queries,
      excluded,
    });
  }

  Ok(assemble(scored, ks, queries, excluded, gallery.unlabelled()))
}

/// Ranks one query from its row of universe scores, or `None` when it is excluded.
fn score_query(gallery: &Gallery, query: usize, scores: &[f64], ks: &[u32], scratch: &mut Scratch) -> Option<Scored> {
  gallery.candidates(query, &mut scratch.candidates);

  let n = scratch.candidates.len();

  if n < gallery.spec().min_candidates() {
    return None;
  }

  scratch.scores.clear();
  scratch.positives.clear();

  for &candidate in &scratch.candidates {
    scratch.scores.push(scores[candidate as usize]);
    scratch.positives.push(gallery.is_positive(query, candidate as usize));
  }

  let positives = scratch.positives.iter().filter(|&&positive| positive).count();
  let mut hits = vec![0.0; ks.len()];
  let (rank, reciprocal) = first_hit_into(&scratch.scores, &scratch.positives, ks, &mut hits)?;

  let mut chance_hits = vec![0.0; ks.len()];
  let (_, chance_reciprocal) = tied_block(0, n, positives, ks, &mut chance_hits);

  // Query and universe counts are capped at u32::MAX when the gallery is built.
  let to_u32 = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);

  Some(Scored {
    query: to_u32(query),
    row: gallery.query_rows()[query],
    candidates: to_u32(n),
    positives: to_u32(positives),
    rank,
    reciprocal,
    hits,
    chance_hits,
    chance_reciprocal,
  })
}

/// Turns the scored queries into columns.
fn assemble(scored: Vec<Scored>, ks: &[u32], total: usize, excluded: usize, unlabelled: usize) -> Ranking {
  let n = scored.len();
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
    total,
    excluded_no_positive: excluded,
    unlabelled,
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
      .push(crate::chance_rank_percentile(candidates, query.positives as usize));

    for (column, hit) in ranking.hit_at.iter_mut().zip(query.hits) {
      column.push(hit);
    }

    for (column, hit) in ranking.chance.hit_at.iter_mut().zip(query.chance_hits) {
      column.push(hit);
    }
  }

  ranking
}
