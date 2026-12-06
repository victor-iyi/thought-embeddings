//! One run's view: its series by name, and while it holds them, every line its reader read (each encoded once, as a
//! reply sends it), its chain, its record and what `/api/now` reads of its lines. The tailer extends both; a seal or an
//! end lets the lines and the chain go, since their sources move, and keeps the series.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::value::RawValue;
use the_runs::RunReader;
use the_runs::event::{Event, Line};
use the_runs::reader::{ReadLine, Source as ReadSource};
use the_runs::segment::chain::Chain;
use the_store::Key;

use super::Point;
use crate::api::now::{Note, in_trail};
use crate::error::DashError;

/// One line of a view: as the reader read it, and as a reply sends it.
#[derive(Debug)]
pub(crate) struct ViewLine {
  /// The line, where it was read, its attempt, and whether it was lost.
  pub(crate) line: ReadLine,
  /// The line as the journal writes it, without its newline.
  pub(crate) text: Box<RawValue>,
}

/// The bytes a line of a view counts beside its text, which counts twice: once as the encoded reply, once in the
/// parsed line it came from.
const LINE_BYTES: usize = size_of::<ViewLine>();

/// What a reader read beside the series: the lines, the chain, the record, and the notes `/api/now` reads.
#[derive(Debug)]
struct Held {
  /// Every line, in the reader's order.
  lines: Vec<ViewLine>,
  /// The chain as the reader walked it.
  chain: Chain,
  /// The record, once the run is finished.
  record: Option<Key>,
  /// The lines `/api/now` reads, kept as lines come.
  notes: Notes,
}

// Not counted in a view's bytes: at most two indexes and a note a line, beside a line's own bytes, which are counted.
/// What `/api/now` reads of a view's lines, kept as each line comes, so a request walks only the lines it shows and
/// parses none of them again.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
#[derive(Debug, Default)]
struct Notes {
  /// The lines a trail shows (score, selection and state; lost ones too), as indexes into the lines.
  trail: Vec<usize>,
  /// The lines that are not lost and say something needs attention, as indexes into the lines, each with its note.
  attention: Vec<(usize, Note)>,
  /// The largest unit of a line that is not lost.
  last_unit: u64,
  /// The largest unit a `state` line that is not lost names.
  last_state_unit: u64,
}

impl Notes {
  /// Notes line `at`, `line`, as it comes after every line before it; `note` is what [`Note::of`] found on it.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
  fn note(&mut self, at: usize, line: &ReadLine, note: Option<Note>) {
    if in_trail(&line.line) {
      self.trail.push(at);
    }

    if line.lost {
      return;
    }

    self.last_unit = self.last_unit.max(line.line.u);

    if let Event::State { unit, .. } = &line.line.event {
      self.last_state_unit = self.last_state_unit.max(*unit);
    }

    if let Some(note) = note {
      self.attention.push((at, note));
    }
  }
}

/// One run's view.
#[derive(Debug, Default)]
pub struct RunColumns {
  /// Each series by name, in sequence order; shared, so a request takes a series under the column store's lock and
  /// reduces it once the lock is let go.
  series: BTreeMap<String, Arc<Vec<Point>>>,
  /// The lines, the chain and the record; `None` for series alone, or once a seal or an end let them go.
  held: Option<Held>,
  /// The newest sequence number held.
  pub(super) last_seq: Option<u64>,
  /// The bytes held.
  pub(super) bytes: usize,
  /// When it was last read out, by the store's own clock.
  pub(super) used: u64,
  /// The run has a record: it gains no line, and its view needs no tail.
  pub(super) sealed: bool,
  /// Which insert kept this view: a tail that read on before it catches up first.
  pub(super) generation: u64,
  /// The newest attempt whose lines it holds: a `resume` of a later one makes some of them lost.
  pub(super) attempt: u32,
}

/// The bytes one point takes in its vector.
const POINT_BYTES: usize = size_of::<Point>();

/// The bytes a series takes beside its points: its map entry and its vector's header.
const SERIES_BYTES: usize = 64;

impl RunColumns {
  /// The series of every line a reader read, each vector cut to its length; no line is held.
  #[must_use]
  pub fn from_lines(lines: &[ReadLine]) -> Self {
    let mut columns = Self::default();

    // In the reader's order: a lost line sits beside the one that did its work again.
    for line in lines {
      columns.push_read(line);
    }

    columns.shrink();

    columns
  }

  /// The whole view of what `reader` read: the series, every line encoded once, the chain and the record.
  ///
  /// # Errors
  ///
  /// The errors of [`crate::api::encoded`] for a line that does not encode.
  pub(crate) fn from_reader(reader: &RunReader) -> Result<Self, DashError> {
    let mut columns = Self::from_lines(reader.lines());
    let lines = reader
      .lines()
      .iter()
      .map(|line| {
        Ok(ViewLine {
          line: line.clone(),
          text: crate::api::encoded(&line.line)?,
        })
      })
      .collect::<Result<Vec<_>, DashError>>()?;

    let mut notes = Notes::default();

    for (at, line) in lines.iter().enumerate() {
      notes.note(at, &line.line, Note::of(&line.line.line));
    }

    columns.bytes += lines.iter().map(line_bytes).sum::<usize>();
    columns.sealed = reader.record().is_some();
    columns.held = Some(Held {
      lines,
      chain: reader.chain().clone(),
      record: reader.record().copied(),
      notes,
    });

    Ok(columns)
  }

  /// Adds the values of `line` as the reader read it.
  fn push_read(&mut self, line: &ReadLine) {
    let artifact = match line.source {
      ReadSource::Artifact(key) => Some(key),
      ReadSource::Journal => None,
    };
    self.push_attempt(&line.line, line.lost, artifact, line.attempt);

    if !line.lost {
      self.attempt = self.attempt.max(line.attempt);
    }
  }

  /// Marks the view as one of a run with a record, or not.
  #[cfg(test)]
  pub(crate) fn with_sealed(mut self, sealed: bool) -> Self {
    self.sealed = sealed;

    self
  }

  /// Frees every vector's spare capacity, and counts the bytes again.
  fn shrink(&mut self) {
    let mut bytes = 0;

    for (name, points) in &mut self.series {
      // Unique while the view is built: nothing is copied.
      let points = Arc::make_mut(points);
      points.shrink_to_fit();
      bytes += SERIES_BYTES + name.len() + points.capacity() * POINT_BYTES;
    }

    if let Some(held) = &self.held {
      bytes += held.lines.iter().map(line_bytes).sum::<usize>();
    }

    self.bytes = bytes;
  }

  /// Adds the values of `line`, read from `artifact` (or the journal), of an attempt nothing names.
  #[cfg(test)]
  pub fn push(&mut self, line: &Line, lost: bool, artifact: Option<Key>) {
    self.push_attempt(line, lost, artifact, 0);
  }

  /// Adds a line the tailer read from the journal: to the series, and to the lines while they are held, as a fresh
  /// reader gives it (the view's newest attempt, not lost, from the journal), with `text` its encoding when the
  /// caller has it, else encoded here, and `note` what [`Note::of`] found on it. A `sealed` or `end` line lets the
  /// lines, the chain and the record go: their sources moved.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
  pub(super) fn push_tailed(&mut self, line: &Line, text: Option<&RawValue>, note: Option<Note>) {
    self.push_attempt(line, false, None, self.attempt);

    // The lines a seal moved into its segment are read from there now: their points say so, as a fresh read's do.
    let moved = match &line.event {
      Event::Sealed { upto, segment, .. } => Some((*upto, *segment)),
      Event::End { run: Some(record), .. } => Some((line.seq, *record)),
      _ => None,
    };

    if let Some((upto, artifact)) = moved {
      let shifted = |point: &Point| point.artifact.is_none() && point.seq <= upto;

      for points in self.series.values_mut() {
        // A series a request still reduces is copied only when one of its points moves.
        if !points.iter().any(shifted) {
          continue;
        }

        for point in unique(points, &mut self.bytes)
          .iter_mut()
          .filter(|point| shifted(point))
        {
          point.artifact = Some(artifact);
        }
      }
    }

    if matches!(line.event, Event::Sealed { .. } | Event::End { .. }) {
      if let Some(held) = self.held.take() {
        self.bytes -= held.lines.iter().map(line_bytes).sum::<usize>();
      }

      return;
    }

    let Some(held) = &mut self.held else {
      return;
    };
    let text = match text {
      Some(text) => text.to_owned(),
      None => match crate::api::encoded(line) {
        Ok(text) => text,
        Err(_) => return,
      },
    };
    let line = ViewLine {
      line: ReadLine {
        line: line.clone(),
        source: ReadSource::Journal,
        attempt: self.attempt,
        lost: false,
      },
      text,
    };

    self.bytes += line_bytes(&line);
    held.notes.note(held.lines.len(), &line.line, note);
    held.lines.push(line);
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
        self.series.insert(name.to_owned(), Arc::default());
      }

      let Some(points) = self.series.get_mut(name) else {
        return;
      };
      let points = unique(points, &mut self.bytes);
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
  #[cfg(test)]
  #[must_use]
  pub fn series(&self, name: &str) -> &[Point] {
    self.series.get(name).map_or(&[], |points| points.as_slice())
  }

  /// The points of series `name`, shared: taken under the column store's lock in constant time and read once the
  /// lock is let go; `None` for a series the view does not hold. Shown by the `#[cfg(test)]` test
  /// `a_shared_series_stays_as_taken_while_the_view_grows`.
  pub(crate) fn shared_series(&self, name: &str) -> Option<Arc<Vec<Point>>> {
    self.series.get(name).map(Arc::clone)
  }

  /// Whether the view holds the lines, the chain and the record, which the line routes read.
  pub(crate) fn has_lines(&self) -> bool {
    self.held.is_some()
  }

  /// Every line the reader read and the tailer added, in the reader's order; none when they are not held.
  pub(crate) fn lines(&self) -> &[ViewLine] {
    self.held.as_ref().map_or(&[], |held| held.lines.as_slice())
  }

  /// The chain as the reader walked it; `None` when it is not held.
  pub(crate) fn chain(&self) -> Option<&Chain> {
    self.held.as_ref().map(|held| &held.chain)
  }

  /// The record, once the run is finished; `None` too when the lines are not held.
  pub(crate) fn record(&self) -> Option<&Key> {
    self.held.as_ref().and_then(|held| held.record.as_ref())
  }

  /// The lines a trail shows (score, selection and state, lost ones too), in the reader's order; none when the lines
  /// are not held.
  pub(crate) fn trail_lines(&self) -> impl Iterator<Item = &ViewLine> {
    self.noted_lines(|notes| &notes.trail)
  }

  /// The lines that are not lost and say something needs attention, each with its note, in the reader's order; none
  /// when the lines are not held.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_tailed_score_with_no_floor_needs_attention_once_noted`.
  pub(crate) fn attention_lines(&self) -> impl Iterator<Item = (&ViewLine, Note)> {
    let (lines, at): (&[ViewLine], &[(usize, Note)]) = match &self.held {
      Some(held) => (&held.lines, &held.notes.attention),
      None => (&[], &[]),
    };

    at.iter().filter_map(|(at, note)| Some((lines.get(*at)?, *note)))
  }

  /// The largest unit of a line that is not lost, and the largest a `state` line that is not lost names; zeros when
  /// the lines are not held.
  pub(crate) fn last_units(&self) -> (u64, u64) {
    self
      .held
      .as_ref()
      .map_or((0, 0), |held| (held.notes.last_unit, held.notes.last_state_unit))
  }

  /// The lines at the indexes `of` picks from the notes.
  fn noted_lines(&self, of: impl FnOnce(&Notes) -> &Vec<usize>) -> impl Iterator<Item = &ViewLine> {
    let (lines, at): (&[ViewLine], &[usize]) = match &self.held {
      Some(held) => (&held.lines, of(&held.notes)),
      None => (&[], &[]),
    };

    at.iter().filter_map(|at| lines.get(*at))
  }
}

/// `points`, made unique to this view (copied when a request still reduces the shared series), with `bytes` kept
/// equal to what the view holds.
fn unique<'a>(points: &'a mut Arc<Vec<Point>>, bytes: &mut usize) -> &'a mut Vec<Point> {
  let before = points.capacity();
  let points = Arc::make_mut(points);
  *bytes = *bytes - before * POINT_BYTES + points.capacity() * POINT_BYTES;

  points
}

/// The bytes `line` counts in a view.
fn line_bytes(line: &ViewLine) -> usize {
  LINE_BYTES + 2 * line.text.get().len()
}
