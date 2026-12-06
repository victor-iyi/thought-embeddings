//! What a benchmark's counter saw: [`Ops`] in a report, the reader a [`Bencher`](super::Bencher) holds, and one
//! pass's run.

use std::fmt;
use std::rc::Rc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::alloc::Heap;

/// How many operations of one kind an iteration asked of a counted probe, exactly.
///
/// The count is the smallest of the counted runs and `range` how far the largest was from it, so an exact count has
/// a range of zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ops {
  /// What is counted, in the plural: `tier calls`, `requests`.
  pub what: String,
  /// The smallest per-iteration count over the counted runs.
  pub count: u64,
  /// Largest minus smallest; zero when every counted run asked the same.
  pub range: u64,
}

/// What a benchmark's counter reads, and what it calls its unit: held by a [`Bencher`] until its routine runs.
#[derive(Clone)]
pub(super) struct OpsReader {
  /// The unit of the count.
  pub(super) what: &'static str,
  /// The monotone counter.
  pub(super) read: Rc<dyn Fn() -> u64>,
}

impl fmt::Debug for OpsReader {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("OpsReader")
      .field("what", &self.what)
      .finish_non_exhaustive()
  }
}

impl OpsReader {
  /// Runs `work`, and how much the counter grew while it ran.
  fn around<R>(&self, work: impl FnOnce() -> R) -> (R, u64) {
    let before = (self.read)();
    let result = work();

    (result, (self.read)().saturating_sub(before))
  }

  /// The count of runs that each grew the counter by one of `deltas`; `None` when no run was read.
  pub(super) fn summed(&self, deltas: &[u64]) -> Option<Ops> {
    let smallest = deltas.iter().copied().min()?;
    let largest = deltas.iter().copied().max()?;

    Some(Ops {
      what: self.what.to_owned(),
      count: smallest,
      range: largest - smallest,
    })
  }
}

/// What one pass over the routine took and counted.
pub(super) struct Run {
  /// The time spent in the routine alone.
  pub(super) time: Duration,
  /// The heap, for a counted pass.
  pub(super) heap: Option<Heap>,
  /// What the counter grew by during the routine, for a pass that reads it.
  pub(super) ops: Option<u64>,
}

/// Runs `work`, and how much `reader`'s counter grew while it ran; `None` for the growth when there is no reader.
pub(super) fn around<R>(reader: Option<&OpsReader>, work: impl FnOnce() -> R) -> (R, Option<u64>) {
  match reader {
    Some(reader) => {
      let (result, grown) = reader.around(work);
      (result, Some(grown))
    }
    None => (work(), None),
  }
}
