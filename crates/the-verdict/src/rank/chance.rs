//! The exact chance of a reader-gallery query: its metrics averaged over the candidate stimuli it is exchangeable
//! with, under its own scores.

use crate::kernel::{TIE_TOLERANCE, tied_block};

// Counting one block's candidates is one pass over the scores, sorting them all is about `log2 n` passes: up to this
// many exchangeable stimuli, counting each block straight from the scores costs less than the sort it saves.
/// The most exchangeable stimuli whose blocks are counted from the scores directly, without sorting them.
const DIRECT_BLOCKS: usize = 4;

/// What one query's chance needs, kept across its sources: which candidates belong to each exchangeable stimulus.
#[derive(Default)]
pub(super) struct ChanceScratch {
  /// `(stimulus, subject, candidate position)` of each candidate, sorted by stimulus then subject.
  entries: Vec<(u64, u32, u32)>,
  /// The ranges of `entries` that hold one stimulus each.
  runs: Vec<(usize, usize)>,
  /// The ranges of `entries` that are the query's exchangeable stimuli, its own among them.
  class: Vec<(usize, usize)>,
  /// The candidates' scores, NaN as negative infinity, highest first; filled only for a class above
  /// [`DIRECT_BLOCKS`].
  sorted: Vec<f64>,
  /// Each exchangeable stimulus's block: (ahead, tied, tied positives), sorted so equal blocks are expanded once.
  blocks: Vec<(usize, usize, usize)>,
  /// One block's hit probabilities per K.
  hits: Vec<f64>,
}

/// A score as the kernel ranks it: NaN last.
fn ranked(score: f64) -> f64 {
  if score.is_nan() { f64::NEG_INFINITY } else { score }
}

/// Whether `score` is tied with `best` as the kernel ties it: within the tolerance, or the same bits when `best` is
/// infinite.
fn tied_with(score: f64, best: f64) -> bool {
  if best.is_finite() {
    (score - best).abs() <= TIE_TOLERANCE
  } else {
    score.to_bits() == best.to_bits()
  }
}

impl ChanceScratch {
  /// Groups one query's candidates by stimulus and keeps the stimuli exchangeable with its own stimulus `own`: those
  /// read by the same multiset of candidate subjects. `stimuli` gives each candidate's (stimulus, subject) in order.
  ///
  /// The grouping depends on the gallery alone, so it is made once per query and read by every source. Each buffer is
  /// grown to its exact need before it is filled, so a worker's scratch reaches the size of its largest query in one
  /// allocation per buffer rather than a doubling series.
  pub(super) fn prepare(&mut self, own: u64, stimuli: impl ExactSizeIterator<Item = (u64, u32)>) {
    let Self {
      entries, runs, class, ..
    } = self;

    entries.clear();
    entries.reserve(stimuli.len());
    entries.extend(
      stimuli
        .zip(0_u32..)
        .map(|((stimulus, subject), position)| (stimulus, subject, position)),
    );
    entries.sort_unstable_by_key(|&(stimulus, subject, position)| (stimulus, subject, position));

    // The runs of one stimulus, as ranges of `entries`, counted first so each buffer is sized once.
    let stimuli = entries.chunk_by(|a, b| a.0 == b.0).count();

    runs.clear();
    runs.reserve(stimuli);

    let mut start = 0;

    for end in 1..=entries.len() {
      if end == entries.len() || entries[end].0 != entries[start].0 {
        runs.push((start, end));
        start = end;
      }
    }

    let readers = |(start, end): (usize, usize)| entries[start..end].iter().map(|entry| entry.1);
    let own_run = runs.iter().copied().find(|&(start, _)| entries[start].0 == own);

    class.clear();
    class.reserve(runs.len());

    // Readings of no stimulus (id 0) are never a positive, so they form no stimulus to exchange with.
    if let Some(own_run) = own_run {
      class.extend(
        runs
          .iter()
          .copied()
          .filter(|&run| entries[run.0].0 != 0 && readers(run).eq(readers(own_run))),
      );
    }
  }

  /// What the prepared query expects under `scores` (one per candidate, in candidate order) when nothing in them
  /// depends on its stimulus: written into `hits` (per K), with the expected rank and reciprocal rank returned.
  ///
  /// Candidates are readings, one per reading, so a stimulus that more candidate subjects read, or that sits in a
  /// smaller subject's block, is easier to hit, and a uniformly random ranking's chance is wrong for a scorer that
  /// tells subjects apart but knows no stimulus. Under that null the query's stimulus is exchangeable with every
  /// stimulus of its class, so the chance is the mean, over the class, of the first-hit expectations those stimuli's
  /// readings would have under these very scores, ties broken as the kernel breaks them.
  pub(super) fn chance(&mut self, scores: &[f64], ks: &[u32], hits: &mut [f64]) -> (f64, f64) {
    self.fill_blocks(scores, self.class.len() <= DIRECT_BLOCKS);

    let Self { blocks, hits: one, .. } = self;

    // A tied block costs its size to expand; stimuli that tie alike (a floor's 0/1 scores) share one expansion.
    blocks.sort_unstable();
    one.resize(ks.len(), 0.0);
    hits.fill(0.0);

    let (mut rank, mut reciprocal) = (0.0, 0.0);

    for same in blocks.chunk_by(|a, b| a == b) {
      let (ahead, tied, positives) = same[0];
      let (expected, inverse) = tied_block(ahead, tied, positives, ks, one);
      let weight = f64::from(u32::try_from(same.len()).unwrap_or(u32::MAX));

      rank += weight * expected;
      reciprocal += weight * inverse;

      for (total, &hit) in hits.iter_mut().zip(one.iter()) {
        *total += weight * hit;
      }
    }

    let size = f64::from(u32::try_from(blocks.len().max(1)).unwrap_or(u32::MAX));

    for hit in hits.iter_mut() {
      *hit /= size;
    }

    (rank / size, reciprocal / size)
  }

  /// Writes each exchangeable stimulus's block under `scores` into `blocks`: `(ahead, tied, tied positives)`, the
  /// kernel's blocks strictly above its best reading and tied with it. `direct` counts each block in one pass over
  /// the scores; otherwise the scores are sorted once and each block is two binary searches. Both count the same
  /// comparisons, so they give the same blocks.
  fn fill_blocks(&mut self, scores: &[f64], direct: bool) {
    let Self {
      entries,
      class,
      sorted,
      blocks,
      ..
    } = self;

    if !direct {
      sorted.clear();
      sorted.extend(scores.iter().map(|&score| ranked(score)));
      sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    }

    blocks.clear();
    blocks.extend(class.iter().map(|&(start, end)| {
      let group = &entries[start..end];
      let score = |entry: &(u64, u32, u32)| ranked(scores[entry.2 as usize]);
      let best = group.iter().map(score).fold(f64::NEG_INFINITY, f64::max);
      let above = |other: f64| other > best + TIE_TOLERANCE;
      let reached = |other: f64| {
        if best.is_finite() {
          other >= best - TIE_TOLERANCE
        } else {
          other >= best
        }
      };

      let (ahead, through) = if direct {
        scores
          .iter()
          .map(|&other| ranked(other))
          .fold((0, 0), |(ahead, through), other| {
            (ahead + usize::from(above(other)), through + usize::from(reached(other)))
          })
      } else {
        (
          sorted.partition_point(|&other| above(other)),
          sorted.partition_point(|&other| reached(other)),
        )
      };
      let tied_positives = group.iter().filter(|entry| tied_with(score(entry), best)).count();

      (ahead, through - ahead, tied_positives)
    }));
  }
}

#[cfg(test)]
mod tests {
  use super::ChanceScratch;

  #[test]
  fn counting_blocks_from_the_scores_gives_what_the_sorted_scores_give() {
    // Ties within the tolerance, exact repeats, NaN and infinities, over classes of one to many stimuli.
    let pool = [
      0.9,
      0.9,
      0.9 + 1e-9,
      0.5,
      f64::NAN,
      f64::INFINITY,
      -0.2,
      0.5,
      f64::NEG_INFINITY,
      0.1,
      0.9,
    ];
    let mut compared = 0;

    for stimuli in 1..=6_u32 {
      let scores: Vec<f64> = (0..24)
        .map(|at| pool[(at * 7 + stimuli) as usize % pool.len()])
        .collect();
      let readers = (0..24_u32).map(|at| (u64::from(at % stimuli + 1), at / 6));
      let mut scratch = ChanceScratch::default();
      scratch.prepare(1, readers);

      scratch.fill_blocks(&scores, true);
      let direct = scratch.blocks.clone();
      scratch.fill_blocks(&scores, false);

      assert_eq!(direct, scratch.blocks, "{stimuli} stimuli");
      compared += direct.len();
    }

    assert!(compared > 6, "classes of several stimuli were compared");
  }
}
