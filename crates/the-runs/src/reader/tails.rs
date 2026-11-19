//! Lines kept as lost work: the tails an artifact keeps under `lost/`, the local copies of segments that lost, and the
//! `sealed` lines that name such a copy.

use std::collections::BTreeMap;

use the_store::{Artifact, Key, Store};

use super::{Pending, Source, events_of};
use crate::artifacts::read_json;
use crate::error::RunsError;
use crate::event::Event;
use crate::segment::chain::Chain;
use crate::segment::{EVENTS, LOST_DIR, SEGMENT_JSON, SegmentFile, lost_path};

/// The lost tails `artifact` holds, by attempt number, with their paths: its files named as [`lost_path`] names them.
pub(crate) fn kept_tails(artifact: &Artifact) -> impl Iterator<Item = (u32, &str)> {
  artifact.manifest.files.iter().filter_map(|file| {
    let number = file
      .path
      .strip_prefix(LOST_DIR)?
      .strip_prefix("/attempt-")?
      .strip_suffix(".jsonl.zst")?
      .parse()
      .ok()?;

    // Only the exact spelling: `attempt-01` is not attempt 1's tail.
    (lost_path(number) == file.path).then_some((number, file.path.as_str()))
  })
}

/// Reads the tails of `artifact` for the attempts `numbers` into `pending`, each line lost and of its tail's attempt.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] for a tail that does not read.
pub(super) fn tails(
  artifact: &Artifact,
  numbers: impl IntoIterator<Item = u32>,
  pending: &mut Vec<Pending>,
) -> Result<(), RunsError> {
  for number in numbers {
    for line in events_of(artifact, &lost_path(number))? {
      pending.push(Pending {
        line,
        source: Source::Artifact(artifact.manifest.key),
        attempt: number,
        lost: true,
      });
    }
  }

  Ok(())
}

/// Reads every local copy of a segment that lost (`chain.losers`) still in `store`'s local side into `pending`, lost.
///
/// A reader holds no lock: a copy set aside or collected since the walk is skipped, not an error.
///
/// # Errors
///
/// The store's errors, and those of a file that does not read.
pub(super) fn losers(store: &Store, chain: &Chain, pending: &mut Vec<Pending>) -> Result<(), RunsError> {
  let local = store.without_tier();

  for loser in &chain.losers {
    let Some(artifact) = local
      .get(&loser.key)?
      .filter(|artifact| artifact.manifest.output == loser.output)
    else {
      continue;
    };
    let attempt = read_json::<SegmentFile>(&artifact, SEGMENT_JSON)?.attempt.number;

    for line in events_of(&artifact, EVENTS)? {
      pending.push(Pending {
        line,
        source: Source::Artifact(loser.key),
        attempt,
        lost: true,
      });
    }
  }

  Ok(())
}

/// Marks lost every `sealed` line of `pending` that names another copy than the one `chain` holds at its ordinal.
///
/// The line belongs to the copy it names: when that copy lost, the line is part of the work that lost with it, though
/// it sits in the attempt's live journal rather than in the copy. A `sealed` line whose ordinal the chain does not hold
/// (past a fork, after the segments were collected, or sealed after the walk) is left as it was read, and returned
/// as its ordinal and output.
pub(super) fn superseded(chain: &Chain, pending: &mut [Pending]) -> Vec<(u64, Key)> {
  let held: BTreeMap<u64, Key> = chain.links.iter().map(|link| (link.ordinal, link.output)).collect();
  let mut unheld = Vec::new();

  for item in pending {
    let Event::Sealed { ordinal, output, .. } = &item.line.event else {
      continue;
    };

    match held.get(ordinal) {
      Some(chain) if chain != output => item.lost = true,
      Some(_) => {}
      None => unheld.push((*ordinal, *output)),
    }
  }

  unheld
}
