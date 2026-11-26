//! The one reader of a run's events: sealed segments (by the chain, or the record once there is one) merged with the
//! live stretch by sequence number, every line saying where it came from and whether its work was done again.
//!
//! The record keeps the lost tails its segments kept, so a run reads the same before its record is published and
//! after: the lines its finish adds are the only difference.
//!
//! It finds segments with [`chain::read`], which moves nothing: a reader holds no lock and may run while a trainer
//! is live on the same store. [`RunReader::refresh`] reads only what is new since, and [`RunFollower`] follows a live
//! run over it.

mod follow;
mod live;
mod options;
mod refresh;
mod tails;
pub(crate) mod wake;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

use rayon::prelude::*;
use the_store::{Artifact, Blob, Key, Store};

use crate::artifacts::RUN_KIND;
use crate::error::{RunsError, io};
use crate::event::{Event, Line};
use crate::journal::parse_line;
use crate::live::{self as live_folder, Observed};
use crate::probe::SystemSample;
use crate::segment::chain::{self, Chain, Sides};
use crate::segment::{EVENTS, SYSTEM};

pub use follow::{FOLLOW_EVERY, FOLLOW_GAP, Followed, Following, RunFollower};
pub use options::ReadOptions;
pub use refresh::Refreshed;
pub(crate) use tails::kept_tails;

/// Where a line was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
  /// A published artifact: a segment, or the record.
  Artifact(Key),
  /// The live folder's journal.
  Journal,
}

/// One line as the reader yields it.
#[derive(Clone, Debug)]
pub struct ReadLine {
  /// The line.
  pub line: Line,
  /// Where it was read.
  pub source: Source,
  /// The attempt that wrote it; 0 when nothing says.
  pub attempt: u32,
  /// Its work was done again by a later attempt, or it comes from (or is the `sealed` line of) a local copy that lost.
  pub lost: bool,
}

/// A run's events and system samples, read once and brought up to date with [`refresh`](Self::refresh).
#[derive(Debug)]
pub struct RunReader {
  /// The run's key.
  run: Key,
  /// The numerics epoch the run is keyed by.
  epoch: String,
  /// What it reads beyond the events.
  options: ReadOptions,
  /// Which sides the chain was walked on.
  sides: Sides,
  /// The chain as [`chain::read`] found it, and the links a refresh added.
  chain: Chain,
  /// The record, when the run is finished.
  record: Option<Key>,
  /// What the live folder says, if there is one.
  observed: Option<Observed>,
  /// Every line, by sequence number.
  lines: Vec<ReadLine>,
  /// Every system sample, in time order.
  system: Vec<SystemSample>,
  /// What was read of the live folder, so a refresh reads only what is new.
  journal: live::Journal,
  /// What each attempt restored (`None`: the beginning), as the lines were marked by.
  restored: BTreeMap<u32, Option<u64>>,
  /// `sealed` lines naming an ordinal the chain did not hold when they were read: their ordinal and output.
  unheld: Vec<(u64, Key)>,
}

/// One line before it is marked.
struct Pending {
  /// The line.
  line: Line,
  /// Where it was read.
  source: Source,
  /// The attempt that wrote it.
  attempt: u32,
  /// Already known lost: a tail, a losing copy, or a `sealed` line naming one.
  lost: bool,
}

impl RunReader {
  /// Reads `run`, trained under `epoch`, from `store`: the record's log and the tails it keeps when the record
  /// exists, else the chain's segments; the local copies that lost while the store still has them; then the live
  /// stretch.
  ///
  /// # Errors
  ///
  /// The errors of [`chain::read`], the store's errors, and [`RunsError::Io`] or [`RunsError::Json`] for a file that
  /// does not read. A whole line of the live folder that is not an event or a sample is skipped, with a warning.
  pub fn open(store: &Store, run: &Key, epoch: &str) -> Result<Self, RunsError> {
    Self::open_with(store, run, epoch, ReadOptions::default())
  }

  /// [`open`](Self::open), reading what `options` asks beyond the events; [`refresh`](Self::refresh) keeps to it.
  /// With `system: false` no system file is opened, sealed or live.
  ///
  /// # Errors
  ///
  /// As [`open`](Self::open).
  pub fn open_with(store: &Store, run: &Key, epoch: &str, options: ReadOptions) -> Result<Self, RunsError> {
    let sides = if store.has_remote() {
      Sides::LocalAndTier
    } else {
      Sides::Local
    };
    let chain = chain::read(store, run, epoch, sides)?;

    let record = store.get(run)?.filter(|record| record.manifest.recipe.kind == RUN_KIND);
    let mut pending = Vec::new();
    let mut system = Vec::new();

    // Tails before the lines they share `seq` numbers with, as a segment's are read before its own events.
    if let Some(record) = &record {
      let numbers: Vec<u32> = kept_tails(record).map(|(number, _)| number).collect();
      tails::tails(record, numbers, &mut pending)?;

      for line in events_of(record, EVENTS)? {
        pending.push(Pending {
          line,
          source: Source::Artifact(record.manifest.key),
          attempt: 0,
          lost: false,
        });
      }

      if options.system {
        system.extend(samples_of(record)?);
      }
    } else {
      sealed(store, &chain, options, &mut pending, &mut system)?;
    }

    tails::losers(store, &chain, &mut pending)?;

    let dir = live_folder::folder(store, run)?;
    let observed = live_folder::observe(store, run)?;
    let (current, id) = live_folder::read_open(&dir)?.map_or((0, None), |open| (open.attempt, Some(open.id)));
    let lost = lost_attempt(&chain, &pending, current);

    // The live stretch starts past the chain's head; for an attempt that lost a race, past its own last link that
    // the chain holds, since everything it wrote after that was never sealed into the chain. Its own links are known
    // by the attempt's id: the machine that won may have numbered its attempt the same.
    let head = chain
      .links
      .iter()
      .rev()
      .filter(|link| !lost || link.attempt().is_some_and(|attempt| Some(attempt.id) == id))
      .find_map(|link| link.seq().map(|(_, last)| (link.ordinal, last)));

    let mut journal = live::Journal::new(current, id, lost, head, system.len(), options.system);
    let fresh = journal.read(&dir, true, &mut pending)?;
    journal.place(&mut system, fresh);

    let unheld = tails::superseded(&chain, &mut pending);

    let mut restored = chain
      .links
      .iter()
      .filter_map(|link| link.attempt())
      .map(|attempt| (attempt.number, attempt.restored.map(|parent| parent.unit)))
      .collect();
    let lines = mark(pending, &mut restored);

    Ok(Self {
      run: *run,
      epoch: epoch.to_owned(),
      options,
      sides,
      chain,
      record: record.map(|record| record.manifest.key),
      observed,
      lines,
      system,
      journal,
      restored,
      unheld,
    })
  }

  /// The run's key.
  #[must_use]
  pub fn run(&self) -> &Key {
    &self.run
  }

  /// The chain as the walk found it, with the links a refresh read since.
  #[must_use]
  pub fn chain(&self) -> &Chain {
    &self.chain
  }

  /// The record's key, when the run is finished.
  #[must_use]
  pub fn record(&self) -> Option<&Key> {
    self.record.as_ref()
  }

  /// What the live folder says, if there is one.
  #[must_use]
  pub fn observed(&self) -> Option<&Observed> {
    self.observed.as_ref()
  }

  /// Every line, by sequence number; a lost line sits beside the one that did its work again.
  #[must_use]
  pub fn lines(&self) -> &[ReadLine] {
    &self.lines
  }

  /// Every system sample: the sealed ones (the record's, or the chain's segments') first, then the live folder's.
  #[must_use]
  pub fn system(&self) -> &[SystemSample] {
    &self.system
  }

  /// How many samples of [`system`](Self::system), the last ones, were read from the live folder rather than from a
  /// published artifact.
  #[must_use]
  pub fn live_samples(&self) -> usize {
    self.journal.live_samples()
  }
}

/// Reads every segment of `chain` before its first fork, with the tails it keeps, into `pending` and `system`.
///
/// # Errors
///
/// The store's errors, and those of a file that does not read.
fn sealed(
  store: &Store,
  chain: &Chain,
  options: ReadOptions,
  pending: &mut Vec<Pending>,
  system: &mut Vec<SystemSample>,
) -> Result<(), RunsError> {
  // In chain order, losers after (read by the caller): a line's place is set by its `seq`, and ties keep this order.
  // A fork is reported by the chain, never merged across: the links from the first one on are not read.
  let fork = chain.forks.first().map_or(u64::MAX, |fork| fork.ordinal);
  let links: Vec<&chain::Link> = chain.links.iter().take_while(|link| link.ordinal < fork).collect();

  // Each segment is read and decompressed on the caller's pool. The pieces come back in chain order and the first
  // failure in that order is the one reported, so the result is the same whatever the thread count.
  let pieces: Vec<_> = links.par_iter().map(|link| segment(store, link, options)).collect();
  let pieces = pieces.into_iter().collect::<Result<Vec<_>, _>>()?;

  for piece in pieces.into_iter().flatten() {
    pending.extend(piece.lines);
    system.extend(piece.samples);
  }

  Ok(())
}

/// What one sealed segment holds.
struct Segment {
  /// Its lines, its kept tails first.
  lines: Vec<Pending>,
  /// Its system samples.
  samples: Vec<SystemSample>,
}

/// The segment `link` names, read as `options` asks; `None` for a link that names no segment, or whose copy the store
/// no longer holds.
///
/// # Errors
///
/// The store's errors, and those of a file that does not read.
fn segment(store: &Store, link: &chain::Link, options: ReadOptions) -> Result<Option<Segment>, RunsError> {
  if link.segment.is_none() {
    return Ok(None);
  }

  // The link is asked of the store again rather than taken from the walk: the holder of the run's lock may set a
  // local copy aside in between, and the fresh `get` then skips it instead of failing on a folder that moved.
  let Some(artifact) = store
    .get(&link.key)?
    .filter(|artifact| artifact.manifest.output == link.output)
  else {
    return Ok(None);
  };

  read_segment(&artifact, link, options)
}

/// The segment `link` names, read from its copy `artifact` as `options` asks; `None` for a link that names no segment.
///
/// # Errors
///
/// Those of a file that does not read.
fn read_segment(artifact: &Artifact, link: &chain::Link, options: ReadOptions) -> Result<Option<Segment>, RunsError> {
  let (Some(segment), Some(attempt)) = (&link.segment, link.attempt()) else {
    return Ok(None);
  };

  let mut lines = Vec::new();
  tails::tails(artifact, segment.lost.iter().copied(), &mut lines)?;

  for line in events_of(artifact, EVENTS)? {
    lines.push(Pending {
      line,
      source: Source::Artifact(link.key),
      attempt: attempt.number,
      lost: false,
    });
  }

  let samples = if options.system {
    samples_of(artifact)?
  } else {
    Vec::new()
  };

  Ok(Some(Segment { lines, samples }))
}

/// Whether the live attempt `current` sealed a local copy that lost to the tier's: its loser's lines, read into
/// `pending` already, name it.
fn lost_attempt(chain: &Chain, pending: &[Pending], current: u32) -> bool {
  current > 0
    && pending.iter().any(|item| {
      item.attempt == current
        && matches!(item.source, Source::Artifact(key) if chain.losers.iter().any(|loser| loser.key == key))
    })
}

/// Marks lost lines and sorts by sequence number.
///
/// A line is lost when a later attempt restored a unit below the line's, or restored nothing; and when it was read
/// lost already (a kept tail, a copy that lost, a `sealed` line naming a copy that lost). An attempt is known from
/// the segments that name it, else from the `open` and `resume` lines of the stream (the record, the journal).
/// `restored` holds what each attempt the segments name restored; every `resume` line adds what its attempt
/// restored, a lost one's included.
fn mark(mut pending: Vec<Pending>, restored: &mut BTreeMap<u32, Option<u64>>) -> Vec<ReadLine> {
  // A tail kept twice (by two segments, or by a segment and the live folder it was not yet removed from) is read
  // once: an attempt gives each of its lines a `seq` of its own, so a lost line is known by the two.
  let mut seen = BTreeSet::new();
  pending.retain(|item| !item.lost || seen.insert((item.attempt, item.line.seq)));

  // Attempts named by the stream itself: the record's lines, and the journal's, carry no attempt of their own. A line
  // read lost already names its attempt and is not part of that stream: a tail's `resume` line renumbers nothing.
  let mut attempt = 0;

  for item in &mut pending {
    if item.lost {
      continue;
    }

    match &item.line.event {
      Event::Open(open) => attempt = open.attempt,
      Event::Resume { attempt: number, .. } => attempt = *number,
      _ => {}
    }

    if item.attempt == 0 {
      item.attempt = attempt;
    }
  }

  // What each attempt restored: `None` for the beginning.
  for item in &pending {
    if let Event::Resume {
      attempt,
      restored: from,
      ..
    } = &item.line.event
    {
      restored.insert(*attempt, from.map(|parent| parent.unit));
    }
  }

  let mut lines: Vec<ReadLine> = pending.into_iter().map(|item| marked(item, restored)).collect();
  lines.sort_by_key(|line| line.line.seq);

  lines
}

/// One line, marked lost when it was read lost or a later attempt in `restored` did its work again.
fn marked(item: Pending, restored: &BTreeMap<u32, Option<u64>>) -> ReadLine {
  // A line of no known attempt is never said to be redone.
  let redone = item.attempt > 0
    && restored
      .range(item.attempt + 1..)
      .any(|(_, unit)| unit.is_none_or(|unit| unit < item.line.u));

  ReadLine {
    lost: item.lost || redone,
    line: item.line,
    source: item.source,
    attempt: item.attempt,
  }
}

/// The event lines of `artifact`'s compressed file `name`, read a line at a time; none when it has no such file.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it does not read.
fn events_of(artifact: &Artifact, name: &str) -> Result<Vec<Line>, RunsError> {
  let mut lines = Vec::new();

  each_line(artifact, name, |raw, path| {
    if let Some(line) = parse_line(raw, path)? {
      lines.push(line);
    }

    Ok(())
  })?;

  Ok(lines)
}

/// The system samples of `artifact`, read a line at a time; none when it has no system file.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it does not read.
fn samples_of(artifact: &Artifact) -> Result<Vec<SystemSample>, RunsError> {
  let mut samples = Vec::new();

  #[cfg(test)]
  if artifact.manifest.files.iter().any(|file| file.path == SYSTEM) {
    tests::opened::system(&artifact.dir.join(SYSTEM));
  }

  each_line(artifact, SYSTEM, |raw, path| {
    samples.push(serde_json::from_slice(raw).map_err(crate::error::json(path))?);

    Ok(())
  })?;

  Ok(samples)
}

/// Calls `each` with every whole line of `artifact`'s compressed file `name`, newline dropped, decompressing as it
/// goes into one reused buffer; a torn last line is left out. Nothing happens when its manifest lists no such file.
///
/// # Errors
///
/// [`RunsError::Io`] if it cannot be read, and what `each` returns.
fn each_line(
  artifact: &Artifact,
  name: &str,
  mut each: impl FnMut(&[u8], &Path) -> Result<(), RunsError>,
) -> Result<(), RunsError> {
  if !artifact.manifest.files.iter().any(|file| file.path == name) {
    return Ok(());
  }

  let path = artifact.path(name)?;
  let mut reader = BufReader::new(Blob::open(&path)?);
  let mut buffer = Vec::new();

  loop {
    buffer.clear();

    if reader.read_until(b'\n', &mut buffer).map_err(io(&path))? == 0 {
      break;
    }

    let Some(line) = buffer.strip_suffix(b"\n") else {
      break;
    };

    if !line.is_empty() {
      each(line, &path)?;
    }
  }

  Ok(())
}

#[cfg(test)]
mod tests;
