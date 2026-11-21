//! `the runs verify`: a run's lineage walked with no training and no change to the store.
//!
//! It reads the run once with the one reader, whose walk is [`chain::read`](crate::segment::chain::read) (never
//! `reconcile`), and checks what the chain, the events, the bill and the report say about one another. A break is
//! reported with its ordinal; a local copy that lost to the tier's is reported apart, as a loser the run's next start
//! on this machine sets aside. Nothing is moved.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use rayon::prelude::*;
use the_store::{Key, Manifest, Store};

use super::open::{epoch, resolve};
use super::{report, sources};
use crate::artifacts::{BILL, Bill, read_json, report_recipe};
use crate::error::RunsError;
use crate::event::{Event, Purpose};
use crate::live;
use crate::pins::Pin;
use crate::reader::{ReadOptions, RunReader, Source};
use crate::segment::chain::Loser;

/// What a check found broken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Broken {
  /// The segment names another output hash for the segment before it than the chain holds.
  Link {
    /// The output it names.
    named: Option<Key>,
    /// The output the chain holds there.
    held: Option<Key>,
  },
  /// The segment names a state whose stored output differs from the one it states.
  State {
    /// The state's key.
    state: Key,
    /// The output the segment states.
    stated: Key,
    /// The output the store holds.
    stored: Key,
  },
  /// An attempt says it restored a segment or a state the chain does not hold as stated.
  Restored {
    /// The attempt.
    attempt: u32,
    /// The segment it names.
    segment: Key,
    /// The state it names.
    state: Key,
  },
  /// Sequence numbers are not dense across segments.
  Sequence {
    /// The first `seq` the segment should hold.
    expected: u64,
    /// The one it holds.
    found: u64,
  },
  /// A selection names no score event of its scorecard used for selection.
  Selection {
    /// The `seq` it names.
    of: u64,
    /// The scorecard it names.
    scorecard: Key,
  },
  /// A bill line's content hash is not what the store holds for its key now.
  Bill {
    /// The input.
    input: Key,
    /// The content the bill states.
    stated: Key,
    /// The output the store holds.
    stored: Key,
  },
  /// The report names another record than the stored one.
  Report {
    /// The record output the report names.
    stated: Key,
    /// The record output the store holds.
    stored: Key,
  },
}

/// One break of a run's lineage: where, by ordinal when it belongs to a segment, and what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Break {
  /// The segment's ordinal; `None` for the bill, the report, or a line of the record or the journal.
  pub ordinal: Option<u64>,
  /// The artifact the break was found in.
  pub key: Key,
  /// What is broken.
  pub broken: Broken,
}

impl fmt::Display for Break {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self.ordinal {
      Some(ordinal) => write!(f, "segment {ordinal} ({}): ", self.key)?,
      None => write!(f, "{}: ", self.key)?,
    }

    match &self.broken {
      Broken::Link { named, held } => write!(f, "names {named:?} before it, the chain holds {held:?}"),
      Broken::State { state, stated, stored } => write!(f, "state {state} is stated as {stated}, stored as {stored}"),
      Broken::Restored {
        attempt,
        segment,
        state,
      } => write!(
        f,
        "attempt {attempt} restored {segment} and {state}, which the chain does not hold so"
      ),
      Broken::Sequence { expected, found } => write!(f, "its first seq is {found}, {expected} was due"),
      Broken::Selection { of, scorecard } => write!(f, "a selection names seq {of} and {scorecard}, no such score"),
      Broken::Bill { input, stated, stored } => {
        write!(f, "input {input} was read as {stated}, the store holds {stored}")
      }
      Broken::Report { stated, stored } => write!(f, "the report scored record {stated}, the store holds {stored}"),
    }
  }
}

/// What `verify` found.
#[derive(Clone, Debug)]
pub struct LineageReport {
  /// The run.
  pub run: Key,
  /// The numerics epoch it is keyed by.
  pub epoch: String,
  /// The links of its chain.
  pub links: usize,
  /// The attempts its segments name, in order.
  pub attempts: Vec<u32>,
  /// The score events read.
  pub scores: usize,
  /// The record, when the run is finished.
  pub record: Option<Key>,
  /// Every break, by ordinal where it has one.
  pub breaks: Vec<Break>,
  /// Local copies that lost at their ordinal: not forks; the run's next start on this machine sets them aside.
  pub losers: Vec<Loser>,
}

impl LineageReport {
  /// Whether nothing is broken. Losers are not breaks.
  #[must_use]
  pub fn is_clean(&self) -> bool {
    self.breaks.is_empty()
  }
}

/// Walks a run's lineage with no training and no change to the store: [`chain::read`](crate::segment::chain::read),
/// never `reconcile`.
///
/// Checks that each segment's stated state outputs equal the stored ones (where the state still exists), that each
/// segment names the output of the segment before it, that every attempt's `restored` names a segment of the chain
/// and the state that segment states, that sequence numbers are dense across segments, that every selection not lost
/// names a score of its scorecard used for selection, that the bill's content hashes equal what the store holds now, and
/// that a report names the output hash of the stored record.
///
/// # Errors
///
/// The errors of [`resolve`](super::resolve), [`RunsError::NoEpoch`], and those of [`RunReader::open`] and of a
/// bill or report that does not read.
pub fn verify(store: &Store, id: &str) -> Result<LineageReport, RunsError> {
  let run = resolve(store, id)?;
  let epoch = epoch(store, &run)?;
  // No check looks at a system sample.
  let reader = RunReader::open_with(store, &run, &epoch, ReadOptions { system: false })?;
  let chain = reader.chain();

  let mut breaks: Vec<Break> = chain
    .forks
    .iter()
    .map(|fork| Break {
      ordinal: Some(fork.ordinal),
      key: fork.key,
      broken: Broken::Link {
        named: fork.named,
        held: fork.held,
      },
    })
    .collect();

  check_links(store, &reader, &mut breaks)?;
  check_selections(&reader, &mut breaks);
  check_bill(store, &run, &mut breaks)?;

  let record = reader.record().copied();
  check_report(store, &run, &epoch, record.as_ref(), &mut breaks)?;

  let mut attempts: Vec<u32> = Vec::new();

  for number in chain
    .links
    .iter()
    .filter_map(|link| link.attempt().map(|attempt| attempt.number))
  {
    if attempts.last() != Some(&number) {
      attempts.push(number);
    }
  }

  let scores = reader
    .lines()
    .iter()
    .filter(|line| matches!(line.line.event, Event::Score { .. }))
    .count();

  Ok(LineageReport {
    run,
    epoch,
    links: chain.links.len(),
    attempts,
    scores,
    record,
    breaks,
    losers: chain.losers.clone(),
  })
}

/// [`verify`] of each of `ids`, side by side on the caller's pool: every report in the order of `ids`.
///
/// # Errors
///
/// The error of the lowest index that failed, as [`verify`] gives it, whatever the number of threads.
///
/// # Panics
///
/// In debug builds, on an async runtime thread: it blocks.
pub fn verify_many<S: AsRef<str> + Sync>(store: &Store, ids: &[S]) -> Result<Vec<LineageReport>, RunsError> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "`verify_many` blocks, and this is an async runtime thread"
  );

  // Collected by index first: a `Result` collected straight from a parallel iterator keeps whichever error came first.
  let reports: Vec<Result<LineageReport, RunsError>> = ids.par_iter().map(|id| verify(store, id.as_ref())).collect();

  reports.into_iter().collect()
}

/// The state, restored and sequence checks of every link.
///
/// # Errors
///
/// The store's errors.
fn check_links(store: &Store, reader: &RunReader, breaks: &mut Vec<Break>) -> Result<(), RunsError> {
  let chain = reader.chain();
  let mut expected = Some(0);
  let mut restored = BTreeSet::new();

  // In chain order: the sequence check carries what the link before it ended at.
  for link in &chain.links {
    for stated in [link.state(), link.best()].into_iter().flatten() {
      if let Some(manifest) = store.manifest(&stated.key)?
        && manifest.output != stated.output
      {
        breaks.push(Break {
          ordinal: Some(link.ordinal),
          key: link.key,
          broken: Broken::State {
            state: stated.key,
            stated: stated.output,
            stored: manifest.output,
          },
        });
      }
    }

    if let Some(attempt) = link.attempt()
      && let Some(parent) = attempt.restored
      && restored.insert(attempt.number)
    {
      let holds = chain.links.iter().any(|named| {
        named.key == parent.segment
          && named.ordinal == parent.ordinal
          && named.state().is_some_and(|state| state.key == parent.state)
      });

      if !holds {
        breaks.push(Break {
          ordinal: Some(link.ordinal),
          key: link.key,
          broken: Broken::Restored {
            attempt: attempt.number,
            segment: parent.segment,
            state: parent.state,
          },
        });
      }
    }

    match link.seq() {
      Some((first, last)) => {
        if let Some(due) = expected
          && due != first
        {
          breaks.push(Break {
            ordinal: Some(link.ordinal),
            key: link.key,
            broken: Broken::Sequence {
              expected: due,
              found: first,
            },
          });
        }

        expected = Some(last + 1);
      }
      // A link this store cannot read here says nothing of its numbers: the next one starts the count again.
      None => expected = None,
    }
  }

  Ok(())
}

/// Every selection the chain's lineage keeps names a score event of its scorecard used for selection.
///
/// A lost selection is work a later attempt did again, or that lost a race: the run's lineage does not rest on it, and
/// its score may sit in a copy this store no longer reads, so it is not checked.
fn check_selections(reader: &RunReader, breaks: &mut Vec<Break>) {
  let ordinals: BTreeMap<Key, u64> = reader
    .chain()
    .links
    .iter()
    .map(|link| (link.key, link.ordinal))
    .collect();
  let scores: BTreeSet<(u64, Key)> = reader
    .lines()
    .iter()
    .filter_map(|line| match &line.line.event {
      Event::Score {
        purpose: Purpose::Selection,
        scorecard,
        ..
      } => Some((line.line.seq, *scorecard)),
      _ => None,
    })
    .collect();

  for line in reader.lines().iter().filter(|line| !line.lost) {
    let Event::Selection { of, scorecard, .. } = &line.line.event else {
      continue;
    };

    if scores.contains(&(*of, *scorecard)) {
      continue;
    }

    let (ordinal, key) = match line.source {
      Source::Artifact(key) => (ordinals.get(&key).copied(), key),
      Source::Journal => (None, *reader.run()),
    };

    breaks.push(Break {
      ordinal,
      key,
      broken: Broken::Selection {
        of: *of,
        scorecard: *scorecard,
      },
    });
  }
}

/// The bill's content hashes equal what this store holds for each input now.
///
/// # Errors
///
/// The store's errors, and those of a bill that does not read.
fn check_bill(store: &Store, run: &Key, breaks: &mut Vec<Break>) -> Result<(), RunsError> {
  let local = store.without_tier();
  let Some(key) = bill_of(store, run)? else {
    return Ok(());
  };
  let Some(artifact) = store.get(&key)? else {
    return Ok(());
  };

  let bill: Bill = read_json(&artifact, BILL)?;

  // One manifest read per line; a bill is a few tens of lines.
  for line in bill.lines {
    let Some(manifest) = local.manifest(&line.key)? else {
      continue;
    };

    if line.content != manifest.output && !group_hashes(&manifest).contains(&line.content) {
      breaks.push(Break {
        ordinal: None,
        key,
        broken: Broken::Bill {
          input: line.key,
          stated: line.content,
          stored: manifest.output,
        },
      });
    }
  }

  Ok(())
}

/// The bill of `run`: its pin, else what the live folder's `open.json` or the record's card names.
///
/// # Errors
///
/// The store's errors, and those of a file that does not read.
fn bill_of(store: &Store, run: &Key) -> Result<Option<Key>, RunsError> {
  if let Some(bill) = store.pinned(&Pin::Inputs.name(run))? {
    return Ok(Some(bill));
  }

  if let Some(open) = live::read_open(&live::folder(store, run)?)? {
    return Ok(Some(open.inputs));
  }

  Ok(sources::record(store, run)?.and_then(|(_, card)| card.inputs))
}

/// Every group hash a bill line may state for `manifest`: one per folder prefix of its files.
fn group_hashes(manifest: &Manifest) -> BTreeSet<Key> {
  let mut prefixes = BTreeSet::new();

  for file in &manifest.files {
    for (at, _) in file.path.match_indices('/') {
      prefixes.insert(&file.path[..=at]);
    }
  }

  prefixes.into_iter().map(|prefix| manifest.group_hash(prefix)).collect()
}

/// A report names the output hash of the stored record.
///
/// # Errors
///
/// The store's errors, and those of a report that does not read.
fn check_report(
  store: &Store,
  run: &Key,
  epoch: &str,
  record: Option<&Key>,
  breaks: &mut Vec<Break>,
) -> Result<(), RunsError> {
  let Some(record) = record.map(|record| store.manifest(record)).transpose()?.flatten() else {
    return Ok(());
  };

  let key = match store.pinned(&Pin::Report.name(run))? {
    Some(key) => key,
    None => report_recipe(run, epoch)?.key(),
  };
  let Some(report) = report::read(store, &key)? else {
    return Ok(());
  };

  let (scored, stated) = (report.record.run, report.record.output);

  if scored != *run || stated != record.output {
    breaks.push(Break {
      ordinal: None,
      key,
      broken: Broken::Report {
        stated,
        stored: record.output,
      },
    });
  }

  Ok(())
}
