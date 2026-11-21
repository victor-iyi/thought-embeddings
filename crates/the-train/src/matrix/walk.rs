//! The order a worker walks a plan in: the plan's own where claims or local locks tell workers apart, and a
//! permutation seeded by the worker's name where a tier keeps no claims.

use std::collections::VecDeque;

use the_verdict::Stream;

/// The stream of draws a walk's shuffle reads.
const WALK_STREAM: u64 = 0;

/// The order a worker named `owner` walks a plan of `runs` runs in when the tier keeps no claims: a Fisher-Yates
/// shuffle of the plan's indices, each pick an unbiased draw of Verdict's [`Stream`] seeded by a hash of the name.
/// One name gives one order on every machine, two names two, so two workers collide only when one picks the run the
/// other is on.
///
/// # Examples
///
/// ```
/// use the_train::matrix::order;
///
/// let mut sorted = order(8, "alpha");
/// assert_eq!(order(8, "alpha"), sorted, "one name, one order");
/// assert_ne!(order(8, "alpha"), order(8, "beta"), "two names, two orders");
///
/// sorted.sort_unstable();
/// assert_eq!(sorted, (0..8).collect::<Vec<_>>(), "every run once");
/// ```
#[must_use]
pub fn order(runs: usize, owner: &str) -> Vec<usize> {
  let seed = u64::from_le_bytes(
    blake3::hash(owner.as_bytes()).as_bytes()[..8]
      .try_into()
      .unwrap_or([0; 8]),
  );
  let mut order: Vec<usize> = (0..runs).collect();
  let mut stream = Stream::new(seed, WALK_STREAM);

  // Sequential: a shuffle is one chain of swaps, and a plan is tens of runs.
  for last in (1..runs).rev() {
    let pick = usize::try_from(stream.below(last as u64 + 1)).unwrap_or(0);

    order.swap(last, pick);
  }

  order
}

/// A worker's walk: the runs still to visit, in order. Each run is visited at most once per walk.
#[derive(Debug)]
pub(super) struct Walk {
  /// The runs still to visit.
  left: VecDeque<usize>,
  /// Whether the walk switched to the owner's own order.
  permuted: bool,
}

impl Walk {
  /// A walk of `runs` runs in plan order.
  pub(super) fn new(runs: usize) -> Self {
    Self {
      left: (0..runs).collect(),
      permuted: false,
    }
  }

  /// The next run to visit, or `None` when every run was visited.
  pub(super) fn next(&mut self) -> Option<usize> {
    self.left.pop_front()
  }

  /// The run [`next`](Self::next) gives next, left unvisited.
  pub(super) fn peek(&self) -> Option<usize> {
    self.left.front().copied()
  }

  /// Puts `run` back unvisited and walks what is left in `owner`'s own order, once: what a worker does when the tier
  /// answers that it keeps no claims. `false`, with `run` left visited, when the walk was already in that order.
  pub(super) fn permute(&mut self, run: usize, owner: &str, runs: usize) -> bool {
    if self.permuted {
      return false;
    }

    self.left.push_front(run);
    self.permuted = true;
    self.left = order(runs, owner)
      .into_iter()
      .filter(|index| self.left.contains(index))
      .collect();

    true
  }
}
