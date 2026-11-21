//! One run's view: its series by name, and while it holds them, every line its reader read (each encoded once, as a
//! reply sends it), its chain and its record. The tailer extends both; a seal or an end lets the lines and the chain
//! go, since their sources move, and keeps the series.

use std::collections::BTreeMap;

use serde_json::value::RawValue;
use the_runs::RunReader;
use the_runs::event::{Event, Line};
use the_runs::reader::{ReadLine, Source as ReadSource};
use the_runs::segment::chain::Chain;
use the_store::Key;

use super::Point;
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

/// What a reader read beside the series: the lines, the chain and the record.
#[derive(Debug)]
struct Held {
  /// Every line, in the reader's order.
  lines: Vec<ViewLine>,
  /// The chain as the reader walked it.
  chain: Chain,
  /// The record, once the run is finished.
  record: Option<Key>,
}

/// One run's view.
#[derive(Debug, Default)]
pub struct RunColumns {
  /// Each series by name, in sequence order.
  series: BTreeMap<String, Vec<Point>>,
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

    columns.bytes += lines.iter().map(line_bytes).sum::<usize>();
    columns.sealed = reader.record().is_some();
    columns.held = Some(Held {
      lines,
      chain: reader.chain().clone(),
      record: reader.record().copied(),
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
  /// reader gives it (the view's newest attempt, not lost, from the journal). A `sealed` or `end` line lets the lines,
  /// the chain and the record go: their sources moved.
  pub(super) fn push_tailed(&mut self, line: &Line) {
    self.push_attempt(line, false, None, self.attempt);

    // The lines a seal moved into its segment are read from there now: their points say so, as a fresh read's do.
    let moved = match &line.event {
      Event::Sealed { upto, segment, .. } => Some((*upto, *segment)),
      Event::End { run: Some(record), .. } => Some((line.seq, *record)),
      _ => None,
    };

    if let Some((upto, artifact)) = moved {
      for points in self.series.values_mut() {
        for point in points
          .iter_mut()
          .filter(|point| point.artifact.is_none() && point.seq <= upto)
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
    let Ok(text) = crate::api::encoded(line) else {
      return;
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
}

/// The bytes `line` counts in a view.
fn line_bytes(line: &ViewLine) -> usize {
  LINE_BYTES + 2 * line.text.get().len()
}
