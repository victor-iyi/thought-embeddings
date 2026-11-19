//! The column store: each recently read run's series, by name, built once from its reader and extended by the tailer;
//! bounded in runs and bytes, least recently read out first. A later attempt's `resume` lets a run's columns go, so the
//! next request reads which of their points that attempt does again.

mod reduce;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use the_runs::event::{Event, Line};
use the_runs::reader::{ReadLine, Source as ReadSource};
use the_store::Key;

pub use reduce::{Sent, reduce};

/// One value of a series: where it sits on each axis, the value, and the line it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
  /// Units done.
  pub u: u64,
  /// The epoch, when the program has one.
  pub epoch: Option<u64>,
  /// Unix seconds.
  pub t: f64,
  /// The value; NaN for a value written as `null`.
  pub y: f64,
  /// The line's sequence number.
  pub seq: u64,
  /// Its work was done again, or it comes from a copy that lost.
  pub lost: bool,
  /// The attempt that wrote it; 0 when nothing says.
  pub attempt: u32,
  /// The artifact it was read from; `None` for the live folder's journal.
  pub artifact: Option<Key>,
}

/// The axis a series is drawn on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
  /// Units done.
  Units,
  /// Epochs.
  Epochs,
  /// Wall time.
  Time,
}

impl Axis {
  /// The axis a request names: `units`, `epochs` or `time`.
  #[must_use]
  pub fn parse(text: &str) -> Option<Self> {
    match text {
      "units" => Some(Self::Units),
      "epochs" => Some(Self::Epochs),
      "time" => Some(Self::Time),
      _ => None,
    }
  }

  /// Where `point` sits on this axis; `None` when it has no place (no epoch).
  #[expect(clippy::cast_precision_loss, reason = "units and epochs are counts far below 2^52")]
  #[must_use]
  pub fn x(self, point: &Point) -> Option<f64> {
    match self {
      Self::Units => Some(point.u as f64),
      Self::Epochs => point.epoch.map(|epoch| epoch as f64),
      Self::Time => Some(point.t),
    }
  }
}

/// One run's columns.
#[derive(Debug, Default)]
pub struct RunColumns {
  /// Each series by name, in sequence order.
  series: BTreeMap<String, Vec<Point>>,
  /// The newest sequence number held.
  last_seq: Option<u64>,
  /// The bytes held.
  bytes: usize,
  /// When it was last read out, by the store's own clock.
  used: u64,
  /// Where a tail of the run's live stretch files starts so that it reads no line these columns hold and misses
  /// none: each file's end of whole lines before the columns were read.
  tail_from: BTreeMap<PathBuf, u64>,
  /// The run has a record: it gains no line, and its columns need no tail.
  sealed: bool,
  /// Which insert kept these columns: a tail that read on before them catches up from `tail_from` first.
  generation: u64,
  /// The newest attempt whose lines they hold: a `resume` of a later one makes some of them lost.
  attempt: u32,
}

/// The bytes one point takes in its vector.
const POINT_BYTES: usize = size_of::<Point>();

/// The bytes a series takes beside its points: its map entry and its vector's header.
const SERIES_BYTES: usize = 64;

impl RunColumns {
  /// The columns of every line a reader read, each vector cut to its length.
  #[must_use]
  pub fn from_lines(lines: &[ReadLine]) -> Self {
    let mut columns = Self::default();

    // In the reader's order: a lost line sits beside the one that did its work again.
    for line in lines {
      let artifact = match line.source {
        ReadSource::Artifact(key) => Some(key),
        ReadSource::Journal => None,
      };
      columns.push_attempt(&line.line, line.lost, artifact, line.attempt);

      if !line.lost {
        columns.attempt = columns.attempt.max(line.attempt);
      }
    }

    columns.shrink();

    columns
  }

  /// The same columns, read from a journal whose live stretch files ended at `tail_from` (by file) before the read;
  /// `sealed` when the run has a record.
  #[must_use]
  pub(crate) fn tailed_from(mut self, tail_from: BTreeMap<PathBuf, u64>, sealed: bool) -> Self {
    self.tail_from = tail_from;
    self.sealed = sealed;

    self
  }

  /// Frees every vector's spare capacity, and counts the bytes again.
  fn shrink(&mut self) {
    let mut bytes = 0;

    for (name, points) in &mut self.series {
      points.shrink_to_fit();
      bytes += SERIES_BYTES + name.len() + points.capacity() * POINT_BYTES;
    }

    self.bytes = bytes;
  }

  /// Adds the values of `line`, read from `artifact` (or the journal), of an attempt nothing names.
  pub fn push(&mut self, line: &Line, lost: bool, artifact: Option<Key>) {
    self.push_attempt(line, lost, artifact, 0);
  }

  /// Adds the values of `line`, written by `attempt` and read from `artifact` (or the journal).
  fn push_attempt(&mut self, line: &Line, lost: bool, artifact: Option<Key>, attempt: u32) {
    // The bytes are each vector's capacity, not its length: a vector grows by doubling.
    let mut add = |name: &str, y: f64, epoch: Option<u64>| {
      let point = Point {
        u: line.u,
        epoch,
        t: line.t,
        y,
        seq: line.seq,
        lost,
        attempt,
        artifact,
      };

      // The name is allocated only for a series not held yet.
      if !self.series.contains_key(name) {
        self.bytes += SERIES_BYTES + name.len();
        self.series.insert(name.to_owned(), Vec::new());
      }

      let Some(points) = self.series.get_mut(name) else {
        return;
      };
      let before = points.capacity();
      points.push(point);
      self.bytes += (points.capacity() - before) * POINT_BYTES;
    };
    let mut prefixed = String::new();

    match &line.event {
      Event::Scalars { epoch, v } => {
        for (name, value) in v {
          add(name.as_str(), *value, *epoch);
        }
      }
      Event::Counter { v } => {
        for (name, value) in v {
          prefixed.clear();
          prefixed.push_str("counter/");
          prefixed.push_str(name);

          #[expect(
            clippy::cast_precision_loss,
            reason = "a counter is drawn as a float; counts past 2^52 do not occur"
          )]
          add(&prefixed, *value as f64, None);
        }
      }
      Event::Episode { v } => {
        for (name, value) in v {
          prefixed.clear();
          prefixed.push_str("episode/");
          prefixed.push_str(name);

          add(&prefixed, *value, None);
        }
      }
      _ => {}
    }

    if !lost {
      self.last_seq = Some(self.last_seq.map_or(line.seq, |last| last.max(line.seq)));
    }
  }

  /// The bytes held.
  #[cfg(test)]
  #[must_use]
  pub fn bytes(&self) -> usize {
    self.bytes
  }

  /// The names of every series held.
  #[must_use]
  pub fn names(&self) -> Vec<&str> {
    self.series.keys().map(String::as_str).collect()
  }

  /// The points of series `name`.
  #[must_use]
  pub fn series(&self, name: &str) -> &[Point] {
    self.series.get(name).map_or(&[], Vec::as_slice)
  }
}

/// The columns of recently read runs: at most `runs` runs and `bytes` bytes, least recently read out first.
#[derive(Debug)]
pub struct Columns {
  /// The most runs kept.
  max_runs: usize,
  /// The most bytes kept.
  max_bytes: usize,
  /// Each kept run's columns.
  runs: HashMap<Key, RunColumns>,
  /// The bytes of every kept run, kept as runs come, grow and go.
  total: usize,
  /// A counter that orders reads.
  clock: u64,
  /// A counter that names each insert.
  generations: u64,
}

/// What a tail needs of kept columns that can still grow: which insert kept them, and where their read ended.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Growing<'a> {
  /// Which insert kept them.
  pub(crate) generation: u64,
  /// Each live stretch file's end of whole lines before the columns were read.
  pub(crate) tail_from: &'a BTreeMap<PathBuf, u64>,
}

impl Columns {
  /// An empty store bounded at `runs` runs and `bytes` bytes.
  #[must_use]
  pub fn new(runs: usize, bytes: usize) -> Self {
    Self {
      max_runs: runs,
      max_bytes: bytes,
      runs: HashMap::new(),
      total: 0,
      clock: 0,
      generations: 0,
    }
  }

  /// The runs kept.
  #[cfg(test)]
  #[must_use]
  pub fn len(&self) -> usize {
    self.runs.len()
  }

  /// Whether no run is kept.
  #[cfg(test)]
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.runs.is_empty()
  }

  /// The bytes kept.
  #[cfg(test)]
  #[must_use]
  pub fn bytes(&self) -> usize {
    self.total
  }

  /// Lets `run`'s columns go, if kept.
  fn remove(&mut self, run: &Key) -> Option<RunColumns> {
    let columns = self.runs.remove(run)?;
    self.total -= columns.bytes;

    Some(columns)
  }

  /// The kept runs that can still gain lines, each with where a new tail of its journal starts.
  pub(crate) fn growing(&self) -> impl Iterator<Item = (&Key, Growing<'_>)> {
    self.runs.keys().filter_map(|run| Some((run, self.growing_one(run)?)))
  }

  /// `run`'s kept columns, when they can still gain lines.
  pub(crate) fn growing_one(&self, run: &Key) -> Option<Growing<'_>> {
    let columns = self.runs.get(run).filter(|columns| !columns.sealed)?;

    Some(Growing {
      generation: columns.generation,
      tail_from: &columns.tail_from,
    })
  }

  /// Whether `run`'s columns are kept.
  #[must_use]
  pub fn holds(&self, run: &Key) -> bool {
    self.runs.contains_key(run)
  }

  /// `run`'s columns, marked as just read; `None` when they are not kept.
  pub fn read(&mut self, run: &Key) -> Option<&RunColumns> {
    self.clock += 1;
    let clock = self.clock;
    let columns = self.runs.get_mut(run)?;
    columns.used = clock;

    Some(columns)
  }

  /// Keeps `columns` as `run`'s, marked as just read, then lets the least recently read runs go until both bounds
  /// hold. Columns that pass the byte bound on their own are not kept at all, and are handed back.
  pub fn insert(&mut self, run: Key, mut columns: RunColumns) -> Option<RunColumns> {
    self.generations += 1;
    columns.generation = self.generations;

    self.keep(run, columns)
  }

  /// [`Columns::insert`] for columns already counted under their generation.
  fn keep(&mut self, run: Key, mut columns: RunColumns) -> Option<RunColumns> {
    if columns.bytes > self.max_bytes || self.max_runs == 0 {
      self.remove(&run);
      return Some(columns);
    }

    self.clock += 1;
    columns.used = self.clock;
    self.total += columns.bytes;

    if let Some(replaced) = self.runs.insert(run, columns) {
      self.total -= replaced.bytes;
    }

    while self.runs.len() > self.max_runs || self.total > self.max_bytes {
      let Some(oldest) = self
        .runs
        .iter()
        .filter(|(key, _)| **key != run)
        .min_by_key(|(_, columns)| columns.used)
        .map(|(key, _)| *key)
      else {
        break;
      };

      self.remove(&oldest);
    }

    None
  }

  /// Adds a line the tailer read from `run`'s journal, when `run` is kept and the line is newer than what it holds;
  /// a run that then passes the byte bound lets the least recently read others go, or goes itself.
  #[cfg(test)]
  pub fn extend(&mut self, run: &Key, line: &Line) {
    self.grow(run, None, line);
  }

  /// Adds a line the tailer read from `run`'s journal, as a tail caught up with the columns of insert `generation`.
  /// Columns kept by a later insert are left alone: the tail may have read past lines they lack, and it adds lines only
  /// once it has caught up.
  pub(crate) fn extend_kept(&mut self, run: &Key, generation: u64, line: &Line) {
    self.grow(run, Some(generation), line);
  }

  /// Adds `line` to `run`'s kept columns, when kept under `generation` (any, for `None`) and newer than they hold.
  fn grow(&mut self, run: &Key, generation: Option<u64>, line: &Line) {
    let Some(columns) = self.runs.get_mut(run) else {
      return;
    };

    // A later attempt does again what the earlier one left unsealed, and the tail cannot tell which of the held
    // points that is: the next request reads the run again, and its reader marks them.
    if let Event::Resume { attempt, .. } = &line.event
      && *attempt > columns.attempt
    {
      self.remove(run);
      return;
    }

    if generation.is_some_and(|generation| generation != columns.generation) {
      return;
    }

    if columns.last_seq.is_some_and(|last| line.seq <= last) {
      return;
    }

    let before = columns.bytes;
    columns.push(line, false, None);
    self.total += columns.bytes - before;

    if self.total > self.max_bytes {
      let columns = self.remove(run).unwrap_or_default();
      let _ = self.keep(*run, columns);
    }
  }
}
