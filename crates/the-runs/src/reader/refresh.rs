//! Bringing a reader up to date: the links sealed since and the whole lines appended to the live folder, read alone;
//! or the run read again whole when what changed is more than an append (a new attempt, a record, a race lost).

use std::collections::{BTreeSet, HashSet};

use the_store::{Artifact, Store};

use super::{Pending, ReadLine, RunReader, Source, marked, read_segment, tails};
use crate::artifacts::{RUN_KIND, read_json, segment_recipe};
use crate::error::RunsError;
use crate::live as live_folder;
use crate::segment::chain::{Held, Link, Sides};
use crate::segment::{SEGMENT_JSON, SegmentFile};

/// What a [`RunReader::refresh`] found.
#[derive(Clone, Debug, Default)]
pub struct Refreshed {
  /// The lines the reader holds now and did not hold before, by sequence number.
  pub added: Vec<ReadLine>,
  /// Whether the run was read again whole rather than past what was read: a new attempt began, the record was
  /// published, or the chain holds a fork or a copy that lost. A finished run is never read again: its record is the
  /// whole of it.
  pub reread: bool,
}

impl RunReader {
  /// Brings the reader up to the run as `store` holds it now, and returns the lines it did not hold before.
  ///
  /// While the same attempt writes, only what is new is read: the segments sealed since (walked from the last link
  /// read, by key) and the whole lines appended to the live folder's files past the bytes read. Otherwise the run is
  /// read again whole, as [`open`](Self::open) reads it. Either way the reader then holds exactly what a fresh
  /// [`open`](Self::open) would: the same lines, sources, attempts and marks, and the same samples. Only the chain's
  /// [`held`](crate::segment::chain::Link::held) and `unpushed` say what was true when each link was read.
  ///
  /// [`observed`](Self::observed) is what the live folder said before anything was read: when it says no trainer
  /// holds the run, the reader holds every line that run wrote.
  ///
  /// # Errors
  ///
  /// The errors of [`open`](Self::open).
  pub fn refresh(&mut self, store: &Store) -> Result<Refreshed, RunsError> {
    // Seen first: once no trainer holds the run, nothing read after this can change before a new start.
    let observed = live_folder::observe(store, &self.run)?;

    // A finished run's record is the whole of it: nothing it holds changes.
    if self.record.is_some() {
      self.observed = observed;

      return Ok(Refreshed::default());
    }

    let refreshed = match self.append(store)? {
      Some(added) => Refreshed { added, reread: false },
      None => self.reread(store)?,
    };

    self.observed = observed;

    Ok(refreshed)
  }

  /// Reads the run again whole; the lines added are those whose `seq` and attempt the reader did not hold.
  ///
  /// # Errors
  ///
  /// The errors of [`open`](Self::open).
  fn reread(&mut self, store: &Store) -> Result<Refreshed, RunsError> {
    let held: HashSet<(u64, u32)> = self.lines.iter().map(|line| (line.line.seq, line.attempt)).collect();
    let fresh = Self::open_with(store, &self.run, &self.epoch, self.options)?;

    let added = fresh
      .lines
      .iter()
      .filter(|line| !held.contains(&(line.line.seq, line.attempt)))
      .cloned()
      .collect();

    *self = fresh;

    Ok(Refreshed { added, reread: true })
  }

  /// Reads only what was appended since the last read; `None` when the run must be read again whole.
  ///
  /// # Errors
  ///
  /// The store's errors, and those of a file that does not read.
  fn append(&mut self, store: &Store) -> Result<Option<Vec<ReadLine>>, RunsError> {
    let chain = &self.chain;
    let appendable = self.journal.current > 0
      && !self.journal.lost
      && chain.losers.is_empty()
      && chain.forks.is_empty()
      && chain.head().is_none_or(|head| head.segment.is_some());

    if !appendable {
      return Ok(None);
    }

    let local = store.without_tier();

    if local
      .manifest(&self.run)?
      .is_some_and(|manifest| manifest.recipe.kind == RUN_KIND)
    {
      return Ok(None);
    }

    let dir = live_folder::folder(store, &self.run)?;
    let same = live_folder::read_open(&dir)?
      .is_some_and(|open| open.attempt == self.journal.current && Some(open.id) == self.journal.id);

    if !same {
      return Ok(None);
    }

    let Some(links) = self.next_links(store, &local)? else {
      return Ok(None);
    };

    // A `sealed` line read before its segment was found must name the copy the chain now holds.
    let named_other = links.iter().any(|(link, _)| {
      self
        .unheld
        .iter()
        .any(|(ordinal, output)| *ordinal == link.ordinal && *output != link.output)
    });

    if named_other {
      return Ok(None);
    }

    let mut pending = Vec::new();

    for (link, artifact) in links {
      self.absorb(link, &artifact, &mut pending)?;
    }

    let fresh = self.journal.read(&dir, false, &mut pending)?;
    self.journal.place(&mut self.system, fresh);

    let held: BTreeSet<u64> = self.chain.links.iter().map(|link| link.ordinal).collect();
    self.unheld.retain(|(ordinal, _)| !held.contains(ordinal));
    self.unheld.extend(tails::superseded(&self.chain, &mut pending));

    let mut added: Vec<ReadLine> = pending.into_iter().map(|item| marked(item, &self.restored)).collect();
    added.sort_by_key(|line| line.line.seq);
    merge(&mut self.lines, added.clone());

    Ok(Some(added))
  }

  /// The links past the newest one read, walked by key on the local side (and asked of the tier when the reader
  /// walks it too), with their artifacts; `None` when one is not a plain next link of this attempt.
  ///
  /// # Errors
  ///
  /// The store's errors, and [`RunsError::Json`] for a `segment.json` that does not read.
  fn next_links(&self, store: &Store, local: &Store) -> Result<Option<Vec<(Link, Artifact)>>, RunsError> {
    let tier = self.sides == Sides::LocalAndTier && store.has_remote();
    let mut previous = self.chain.head().map(|head| (head.ordinal, head.key, head.output));
    let mut links = Vec::new();

    // In order: each key is a function of the one before it.
    loop {
      let ordinal = previous.map_or(0, |(ordinal, _, _)| ordinal + 1);
      let key = segment_recipe(&self.run, ordinal, previous.map(|(_, key, _)| key), &self.epoch)?.key();
      let mine = local.manifest(&key)?;
      let theirs = if tier { store.tier_manifest(&key)? } else { None };

      let held = match (&mine, &theirs) {
        (None, None) => break,
        (Some(mine), Some(theirs)) if mine.output == theirs.output => Held::Both,
        (Some(_), None) => Held::Local,
        _ => return Ok(None),
      };

      let Some(artifact) = local.get(&key)? else {
        return Ok(None);
      };
      let segment: SegmentFile = read_json(&artifact, SEGMENT_JSON)?;
      let follows = segment.previous.map(|named| named.output) == previous.map(|(_, _, output)| output);

      if !follows || Some(segment.attempt.id) != self.journal.id {
        return Ok(None);
      }

      let output = artifact.manifest.output;
      previous = Some((ordinal, key, output));
      links.push((
        Link {
          ordinal,
          key,
          output,
          held,
          segment: Some(segment),
        },
        artifact,
      ));
    }

    Ok(Some(links))
  }

  /// Takes in the segment `link` names, read from `artifact`: a line the reader holds from the live folder is now
  /// read from the segment; a line it does not hold goes to `pending`; its samples replace the live ones of its
  /// stretch; and the link joins the chain.
  ///
  /// # Errors
  ///
  /// Those of a file that does not read.
  fn absorb(&mut self, link: Link, artifact: &Artifact, pending: &mut Vec<Pending>) -> Result<(), RunsError> {
    let Some(piece) = read_segment(artifact, &link, self.options)? else {
      return Ok(());
    };

    let key = link.key;
    let mut tails_seen = BTreeSet::new();

    for item in piece.lines {
      match self.find(item.line.seq, item.attempt) {
        // The first copy read keeps its source: a tail an earlier segment kept stays that segment's.
        Some(at) => {
          if self.lines[at].source == Source::Journal {
            self.lines[at].source = Source::Artifact(key);
          }
        }
        None if item.lost && !tails_seen.insert((item.attempt, item.line.seq)) => {}
        None => pending.push(item),
      }
    }

    if let Some(attempt) = link.attempt() {
      self
        .restored
        .entry(attempt.number)
        .or_insert(attempt.restored.map(|parent| parent.unit));
    }

    let last = link.seq().map_or(0, |(_, last)| last);
    self.journal.sealed(link.ordinal, last, piece.samples, &mut self.system);

    if link.held == Held::Local && self.sides == Sides::LocalAndTier {
      self.chain.unpushed.push(key);
    }

    self.chain.links.push(link);

    Ok(())
  }

  /// The place of the line of `seq` written by `attempt`, if the reader holds it.
  fn find(&self, seq: u64, attempt: u32) -> Option<usize> {
    let from = self.lines.partition_point(|line| line.line.seq < seq);

    self.lines[from..]
      .iter()
      .take_while(|line| line.line.seq == seq)
      .position(|line| line.attempt == attempt)
      .map(|at| from + at)
  }
}

/// Merges `added`, sorted by `seq`, into `lines`, sorted the same way; a line already held goes before an added one
/// of the same `seq`, as a fresh reading orders them.
fn merge(lines: &mut Vec<ReadLine>, added: Vec<ReadLine>) {
  let Some(first) = added.first().map(|line| line.line.seq) else {
    return;
  };

  // Nearly always an append: new lines come after every line held.
  let at = lines.partition_point(|line| line.line.seq <= first);
  let after = lines.split_off(at);
  lines.reserve(after.len() + added.len());

  let mut held = after.into_iter().peekable();
  let mut added = added.into_iter().peekable();

  loop {
    let take_held = match (held.peek(), added.peek()) {
      (Some(old), Some(new)) => old.line.seq <= new.line.seq,
      (Some(_), None) => true,
      (None, Some(_)) => false,
      (None, None) => break,
    };

    let next = if take_held { held.next() } else { added.next() };
    lines.extend(next);
  }
}
