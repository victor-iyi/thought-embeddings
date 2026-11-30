//! The column store: each recently read run's view (its series by name, and the lines, chain and record its reader
//! read), built once from its reader and extended by the tailer; bounded in runs and bytes, least recently read out
//! first. A later attempt's `resume` lets a run's view go, so the next request reads which of its lines that attempt
//! does again.

mod reduce;
#[cfg(test)]
mod tests;
mod view;

use std::collections::HashMap;

use serde::Serialize;
use serde_json::value::RawValue;
use the_runs::event::{Event, Line};
use the_store::{Closed, Key};

pub use reduce::{Sent, reduce};
pub use view::RunColumns;
pub(crate) use view::ViewLine;

use crate::api::now::Note;

/// What the tail made of a line before it took the column store's lock: its encoding, where it made one, and what
/// [`Note::of`] found on it, so neither is done under the lock.
///
/// # Examples
///
/// Shown in use by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tailed<'a> {
  /// The line as the journal writes it, without its newline; `None` to encode it here.
  pub(crate) text: Option<&'a RawValue>,
  /// What the line says needs attention.
  pub(crate) note: Option<Note>,
}

impl Tailed<'_> {
  /// Nothing made beforehand: `line` is noted here, and encoded when it is held.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
  #[cfg(test)]
  fn of(line: &Line) -> Self {
    Self {
      text: None,
      note: Note::of(line),
    }
  }
}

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

/// The axis a series is drawn on, by the name a request and a reply give it (`units`, `epochs`, `time`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Closed)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
  /// Units done.
  Units,
  /// Epochs.
  Epochs,
  /// Wall time.
  Time,
}

impl Axis {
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

/// What a tail needs of a kept view that can still grow: which insert kept it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Growing {
  /// Which insert kept it.
  pub(crate) generation: u64,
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

  /// The kept runs that can still gain lines, each with the insert that kept it.
  pub(crate) fn growing(&self) -> impl Iterator<Item = (&Key, Growing)> {
    self.runs.keys().filter_map(|run| Some((run, self.growing_one(run)?)))
  }

  /// `run`'s kept columns, when they can still gain lines.
  pub(crate) fn growing_one(&self, run: &Key) -> Option<Growing> {
    let columns = self.runs.get(run).filter(|columns| !columns.sealed)?;

    Some(Growing {
      generation: columns.generation,
    })
  }

  /// Whether `run`'s columns are kept.
  #[cfg(test)]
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

  /// `run`'s view, marked as just read, when kept and, for `lines`, holding its lines; else `None`.
  pub(crate) fn serving(&mut self, run: &Key, lines: bool) -> Option<&RunColumns> {
    let held = self.runs.get(run).is_some_and(|columns| !lines || columns.has_lines());

    if !held {
      return None;
    }

    self.read(run)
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
    self.grow(run, None, line, Tailed::of(line));
  }

  /// Adds a line the tailer read from `run`'s journal, as a tail caught up with the columns of insert `generation`.
  /// Columns kept by a later insert are left alone: the tail may have read past lines they lack, and it adds lines only
  /// once it has caught up.
  #[cfg(test)]
  pub(crate) fn extend_kept(&mut self, run: &Key, generation: u64, line: &Line) {
    self.grow(run, Some(generation), line, Tailed::of(line));
  }

  /// [`Columns::extend_kept`] for a line the tail encoded and noted already, as `tailed` holds it: neither is done
  /// again under the lock.
  ///
  /// # Examples
  ///
  /// Shown through the tailer by the `#[cfg(test)]` test `kept_columns_miss_no_line_written_while_they_were_built`.
  pub(crate) fn extend_tailed(&mut self, run: &Key, generation: u64, line: &Line, tailed: Tailed<'_>) {
    self.grow(run, Some(generation), line, tailed);
  }

  /// Adds `line` to `run`'s kept columns, when kept under `generation` (any, for `None`) and newer than they hold,
  /// with what `tailed` made of it.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
  fn grow(&mut self, run: &Key, generation: Option<u64>, line: &Line, tailed: Tailed<'_>) {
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
    columns.push_tailed(line, tailed.text, tailed.note);
    self.total = self.total + columns.bytes - before;

    if self.total > self.max_bytes {
      let columns = self.remove(run).unwrap_or_default();
      let _ = self.keep(*run, columns);
    }
  }
}
