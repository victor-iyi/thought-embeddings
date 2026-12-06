//! [`rank_many`]: several score sources of one gallery ranked in one blocked pass, each query's candidates and
//! positives listed once and shared by every source.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use the_store::Cancel;

use super::chance::ChanceScratch;
use super::sums::{Summer, pass_cuts};
use super::{BLOCK_ROWS, Ranking, SCORE_BUDGET_BYTES, Scored, Shape, assemble};
use crate::kernel::{first_hit_into, tied_block};
use crate::{Gallery, ScoreSource, VerdictError};

/// Buffers reused across the queries of one task.
struct Scratch {
  /// Candidate universe indexes.
  candidates: Vec<u32>,
  /// Their scores under the source being ranked.
  scores: Vec<f64>,
  /// Whether each is positive: listed once per query, read by every source.
  positives: Vec<bool>,
  /// The buffers of a reader query's chance level.
  chance: ChanceScratch,
}

impl Scratch {
  /// Scratch whose per-candidate buffers already hold a whole universe of `universe` entries, so no query of the
  /// gallery grows them.
  fn for_universe(universe: usize) -> Self {
    Self {
      candidates: Vec::with_capacity(universe),
      scores: Vec::with_capacity(universe),
      positives: Vec::with_capacity(universe),
      chance: ChanceScratch::default(),
    }
  }
}

/// One task's working memory: one slab of universe scores per source and the per-query scratch.
struct Workspace {
  /// `sources x rows x universe` scores of one block, one slab of `rows x universe` per source.
  block: Vec<f64>,
  /// Per-query buffers.
  scratch: Scratch,
}

/// Workspaces handed out to tasks and taken back, so at most as many exist as tasks run at once.
struct Workspaces {
  /// The idle ones.
  idle: Mutex<Vec<Workspace>>,
  /// Scores per block over every source (`sources x rows x universe`).
  scores: usize,
  /// The gallery's universe, which bounds every query's candidates.
  universe: usize,
}

impl Workspaces {
  /// An idle workspace, or a new one sized for a block.
  fn take(&self) -> Workspace {
    let idle = self.idle.lock().ok().and_then(|mut idle| idle.pop());

    idle.unwrap_or_else(|| Workspace {
      block: vec![0.0; self.scores],
      scratch: Scratch::for_universe(self.universe),
    })
  }

  /// Gives `workspace` back for the next task.
  fn put(&self, workspace: Workspace) {
    if let Ok(mut idle) = self.idle.lock() {
      idle.push(workspace);
    }
  }
}

/// Queries scored per task so that `threads` tasks, each holding a block of every one of `sources`, hold at most
/// `budget` bytes of scores, between one and [`BLOCK_ROWS`].
fn block_rows(universe: usize, threads: usize, sources: usize, budget: usize) -> usize {
  let row_bytes = universe.saturating_mul(size_of::<f64>()).max(1);

  (budget / threads.max(1) / sources.max(1) / row_bytes).clamp(1, BLOCK_ROWS)
}

/// Ranks every query of `gallery` with scores from each of `sources` at the cut-offs `ks`, one [`Ranking`] per
/// source, in source order.
///
/// Each ranking equals [`rank`](crate::rank) of its source, bit for bit. The sources share one pass: each block of
/// queries is filled by every source, then each query's candidates and positives are listed once and every source's
/// scores are ranked over that one list. Score memory is 64 MiB over all tasks and sources, except that one row per
/// task per source is always held.
///
/// # Errors
///
/// [`VerdictError::Shape`] for the first source (in source order) that does not score exactly the gallery's queries
/// against its universe, checked before any is filled; [`VerdictError::NothingScored`] when no query could be scored;
/// [`VerdictError::Cancelled`] when `cancel` is set before a block starts. No sources rank to an empty list.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Gallery, GallerySpec, Precomputed, ReadingColumns, Readings, rank, rank_many};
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
/// let right = Precomputed::new(vec![1.0, 0.8, 0.2], 3)?;
/// let wrong = Precomputed::new(vec![1.0, 0.2, 0.8], 3)?;
///
/// let rankings = rank_many(&gallery, &[&right, &wrong], &[1], &Cancel::new())?;
///
/// assert_eq!(rankings[0], rank(&gallery, &right, &[1], &Cancel::new())?);
/// assert_eq!((rankings[0].rank[0], rankings[1].rank[0]), (1.0, 2.0));
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn rank_many(
  gallery: &Gallery,
  sources: &[&dyn ScoreSource],
  ks: &[u32],
  cancel: &Cancel,
) -> Result<Vec<Ranking>, VerdictError> {
  rank_many_with_budget(gallery, sources, ks, cancel, SCORE_BUDGET_BYTES)
}

/// [`rank_many`] with the scores of all its tasks and sources held to `budget` bytes instead of 64 MiB (one row per
/// task per source at least).
///
/// The rankings are the same for every budget: only how many queries a task scores at once changes.
///
/// # Errors
///
/// As [`rank_many`].
pub fn rank_many_with_budget(
  gallery: &Gallery,
  sources: &[&dyn ScoreSource],
  ks: &[u32],
  cancel: &Cancel,
  budget: usize,
) -> Result<Vec<Ranking>, VerdictError> {
  rank_many_counted(gallery, sources, ks, false, cancel, budget, &AtomicUsize::new(0))
}

/// [`rank_many_with_budget`], adding one to `passes` for each query whose candidates it lists, and with `sums` each
/// ranking's hits at the bits cuts summed per subject ([`rank_for_card`](crate::rank_for_card)).
pub(crate) fn rank_many_counted(
  gallery: &Gallery,
  sources: &[&dyn ScoreSource],
  ks: &[u32],
  sums: bool,
  cancel: &Cancel,
  budget: usize,
  passes: &AtomicUsize,
) -> Result<Vec<Ranking>, VerdictError> {
  // A source of another shape would shift every query's scores, or panic inside a task: refused before any fill.
  for source in sources {
    source.check(gallery)?;
  }

  if sources.is_empty() {
    return Ok(Vec::new());
  }

  let queries = gallery.query_count();
  let universe = gallery.universe_len();
  let cuts = pass_cuts(ks, universe, sums);

  if cancel.is_cancelled() {
    return Err(VerdictError::Cancelled);
  }

  let mut scored: Vec<Vec<Scored>> = sources.iter().map(|_| Vec::with_capacity(queries)).collect();

  // With no universe no query has a candidate; there is nothing to score.
  if universe > 0 {
    let rows = block_rows(universe, rayon::current_num_threads(), sources.len(), budget);
    let slab = rows.min(queries) * universe;
    let workspaces = Workspaces {
      idle: Mutex::new(Vec::new()),
      scores: sources.len() * slab,
      universe,
    };
    let starts: Vec<usize> = (0..queries).step_by(rows).collect();

    let blocks: Vec<Vec<Vec<Scored>>> = starts
      .par_iter()
      .map(|&first| {
        if cancel.is_cancelled() {
          return Err(VerdictError::Cancelled);
        }

        let last = (first + rows).min(queries);
        let filled = (last - first) * universe;
        let mut workspace = workspaces.take();

        for (source, out) in sources.iter().zip(workspace.block.chunks_exact_mut(slab)) {
          source.fill(first..last, &mut out[..filled]);
        }

        let block = score_block(
          gallery,
          sources.len(),
          first..last,
          &workspace.block,
          slab,
          &cuts,
          &mut workspace.scratch,
          passes,
        );

        workspaces.put(workspace);

        Ok(block)
      })
      .collect::<Result<_, VerdictError>>()?;

    for block in blocks {
      for (column, found) in scored.iter_mut().zip(block) {
        column.extend(found);
      }
    }
  }

  scored
    .into_iter()
    .map(|scored| {
      let excluded = queries - scored.len();

      if scored.is_empty() {
        return Err(VerdictError::NothingScored {
          total: queries,
          excluded,
        });
      }

      let shape = Shape {
        ks,
        cuts: &cuts,
        total: queries,
        excluded,
        unlabelled: gallery.unlabelled(),
      };
      let summer = sums.then(|| Summer::new(gallery, &cuts, universe));

      Ok(assemble(scored, &shape, summer))
    })
    .collect()
}

/// Ranks the queries `block` of every source from the filled `slabs` (one of `slab` scores per source): per query the
/// candidates and positives are listed once, then each source's scores over them go through the kernel.
#[expect(
  clippy::too_many_arguments,
  reason = "one block's coordinates, its buffers and the counter"
)]
fn score_block(
  gallery: &Gallery,
  sources: usize,
  block: std::ops::Range<usize>,
  slabs: &[f64],
  slab: usize,
  ks: &[u32],
  scratch: &mut Scratch,
  passes: &AtomicUsize,
) -> Vec<Vec<Scored>> {
  let universe = gallery.universe_len();
  let mut found: Vec<Vec<Scored>> = (0..sources).map(|_| Vec::with_capacity(block.len())).collect();

  for query in block.clone() {
    if !list_candidates(gallery, query, scratch, passes) {
      continue;
    }

    let at = (query - block.start) * universe;

    for (column, scores) in found.iter_mut().zip(slabs.chunks_exact(slab)) {
      if let Some(one) = score_listed(gallery, query, &scores[at..at + universe], ks, scratch) {
        column.push(one);
      }
    }
  }

  found
}

/// Lists `query`'s candidates and whether each is positive into `scratch`; `false` when it has too few to be scored.
fn list_candidates(gallery: &Gallery, query: usize, scratch: &mut Scratch, passes: &AtomicUsize) -> bool {
  gallery.candidates(query, &mut scratch.candidates);
  passes.fetch_add(1, Ordering::Relaxed);

  if scratch.candidates.len() < gallery.spec().min_candidates() {
    return false;
  }

  scratch.positives.clear();
  scratch.positives.extend(
    scratch
      .candidates
      .iter()
      .map(|&candidate| gallery.is_positive(query, candidate as usize)),
  );

  // A reader query's exchangeable stimuli depend on the gallery alone: grouped once, read by every source.
  if !gallery.spec().is_text() {
    let stimuli = scratch.candidates.iter().map(|&candidate| {
      let candidate = candidate as usize;

      (
        gallery.universe_stimulus(candidate),
        gallery.universe_subject(candidate),
      )
    });

    scratch.chance.prepare(gallery.query_stimulus(query), stimuli);
  }

  true
}

/// Ranks one query from its row of universe scores over the candidates [`list_candidates`] listed, or `None` when it
/// has no positive.
fn score_listed(gallery: &Gallery, query: usize, scores: &[f64], ks: &[u32], scratch: &mut Scratch) -> Option<Scored> {
  let n = scratch.candidates.len();

  scratch.scores.clear();
  scratch
    .scores
    .extend(scratch.candidates.iter().map(|&candidate| scores[candidate as usize]));

  let positives = scratch.positives.iter().filter(|&&positive| positive).count();
  let mut hits = vec![0.0; ks.len()];
  let (rank, reciprocal) = first_hit_into(&scratch.scores, &scratch.positives, ks, &mut hits)?;

  // A text gallery has one candidate per text, where a uniformly random ranking is the exact chance; a reader
  // gallery has one per reading, so its chance is the exchangeable stimuli's mean under these scores.
  let mut chance_hits = vec![0.0; ks.len()];
  let (chance_rank, chance_reciprocal) = if gallery.spec().is_text() {
    tied_block(0, n, positives, ks, &mut chance_hits)
  } else {
    scratch.chance.chance(&scratch.scores, ks, &mut chance_hits)
  };

  // Query and universe counts are capped at u32::MAX when the gallery is built.
  let to_u32 = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);

  Some(Scored {
    query: to_u32(query),
    subject: gallery.query_subject(query),
    row: gallery.query_rows()[query],
    candidates: to_u32(n),
    positives: to_u32(positives),
    rank,
    reciprocal,
    hits,
    chance_hits,
    chance_rank,
    chance_reciprocal,
  })
}
