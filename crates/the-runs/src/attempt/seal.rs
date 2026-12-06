//! The seal of a segment: the stretch closed and published, the join advanced, the pins moved, then the `sealed` line.

use the_store::{Artifact, Outcome, Store};

use crate::artifacts::{StatePart, publish_segment};
use crate::error::RunsError;
use crate::event::{Event, Why};
use crate::journal::EventSink;
use crate::pins::{self, Keep};
use crate::segment::chain::Joined;

/// What a seal closes the open stretch with.
#[derive(Clone, Copy, Debug)]
pub struct Seal<'a> {
  /// Why the stretch is sealed.
  pub why: Why,
  /// The units done: the unit of `state`, and of the `sealed` line.
  pub unit: u64,
  /// The full state the segment names, at `unit`; a synthetic seal may name none.
  pub state: Option<&'a Artifact>,
  /// A best state that rides along, weights only, with its unit.
  pub best: Option<(&'a Artifact, u64)>,
  /// Which states stay pinned.
  pub keep: Keep,
}

/// A segment sealed by [`seal`].
#[derive(Clone, Debug)]
pub struct Sealed {
  /// The segment.
  pub segment: Artifact,
  /// Its ordinal.
  pub ordinal: u64,
  /// The `seq` of its last line.
  pub upto: u64,
  /// The attempts whose lost tails it keeps.
  pub lost: Vec<u32>,
  /// What the store answered: `Created`, or a write of ours it already held.
  pub outcome: Outcome,
}

/// Seals `sink`'s open stretch as the segment `joined` seals next, naming `seal.state` and `seal.best`.
///
/// The segment is published into `local` and the stretch's files are removed; `joined` moves on after it. Then the
/// pins move (`head`, then `last` for the state and `best` for the best), so a reader that sees the `sealed` line
/// finds the segment pinned. After a [`Why::Stop`] or [`Why::End`] seal no `sealed` line is written: nothing follows
/// in that attempt, and the line would only be a tail the next attempt keeps as lost work.
///
/// # Errors
///
/// [`RunsError::EmptyStretch`] when the stretch holds no line; [`RunsError::Superseded`] when another writer sealed
/// this ordinal after the same segment; the errors of the store, the pins and the journal.
pub fn seal(
  local: &Store,
  joined: &mut Joined,
  sink: &mut EventSink,
  epoch: &str,
  seal: &Seal<'_>,
) -> Result<Sealed, RunsError> {
  let run = joined.run;
  let stretch = sink.seal(seal.why)?;
  let upto = stretch.seq.1;
  let ordinal = joined.ordinal;
  let lost: Vec<u32> = stretch.lost.iter().map(|(number, _)| *number).collect();

  let (segment, outcome) = publish_segment(
    local,
    &run,
    joined,
    epoch,
    &stretch,
    seal.state,
    seal.best.map(|(best, _)| best),
  )?;

  stretch.discard()?;
  joined.advance(&segment);

  pins::sealed(local, &run, &segment.manifest.key)?;

  if let Some(state) = seal.state {
    pins::published(local, &run, &state.manifest.key, seal.unit, StatePart::Full, seal.keep)?;
  }

  if let Some((best, unit)) = seal.best {
    pins::published(local, &run, &best.manifest.key, unit, StatePart::Weights, seal.keep)?;
  }

  if !matches!(seal.why, Why::Stop | Why::End) {
    sink.emit(
      seal.unit,
      Event::Sealed {
        ordinal,
        upto,
        segment: segment.manifest.key,
        output: segment.manifest.output,
      },
    )?;
  }

  Ok(Sealed {
    segment,
    ordinal,
    upto,
    lost,
    outcome,
  })
}
