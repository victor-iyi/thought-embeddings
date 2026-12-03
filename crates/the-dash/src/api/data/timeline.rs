//! A stream's own clock: each span placed at its recorded start when the source gives one, else right after the
//! span before it, so a source that releases only the stretches around its stimuli still reads end to end. Between
//! two spans is a gap (the source's own pause) or a join (two stretches laid side by side, their pause unknown).

use serde::Serialize;
use the_ir::Recording;
use the_ir::layout::{NONE, span};

use super::bad;
use crate::error::DashError;

/// One span on the stream's clock.
///
/// # Examples
///
/// Crate-private: built by [`Timeline::of`], one per span of the stream, in its order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Piece {
  /// Its first sample's time, in seconds.
  pub(super) t0: f64,
  /// Its rows.
  pub(super) rows: usize,
  /// Whether its start is the one the source recorded, rather than laid after the span before it.
  pub(super) known: bool,
}

/// What lies between two spans inside a range: `from` the end of one to `to` the start of the next (equal at a join).
///
/// # Examples
///
/// Crate-private: listed by [`Timeline::gaps`] into every signal read's header.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(super) struct Gap {
  /// Where the span before it ends, in seconds.
  pub(super) from: f64,
  /// Where the next span starts, in seconds.
  pub(super) to: f64,
  /// Whether the pause is the source's own (the next start is recorded), rather than a join of unknown length.
  pub(super) known: bool,
}

/// The rows of one span that a range covers.
///
/// # Examples
///
/// Crate-private: yielded by [`Timeline::within`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Covered {
  /// The span, as an index of the stream's spans.
  pub(super) span: usize,
  /// Its first row in the range.
  pub(super) first: usize,
  /// The row after its last in the range.
  pub(super) end: usize,
  /// The span's first sample's time, in seconds.
  pub(super) t0: f64,
}

/// A stream's spans on its clock.
///
/// # Examples
///
/// Crate-private: `Timeline::of(&recording, stream)` places a stream's spans; the tests below show the rules.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Timeline {
  /// Samples per second.
  pub(super) rate_hz: f64,
  /// One per span, in the stream's order.
  pub(super) pieces: Vec<Piece>,
}

impl Timeline {
  /// Stream `stream` of `recording`, its spans placed.
  ///
  /// # Errors
  ///
  /// The recording's own errors for a stream it does not hold.
  pub(super) fn of(recording: &Recording, stream: usize) -> Result<Self, DashError> {
    let rate_hz = recording
      .streams()
      .get(stream)
      .map(|found| found.meta.rate_hz)
      .ok_or_else(|| bad(format!("the recording has no stream {stream}")))?;
    let spans = recording.spans(stream)?;

    Ok(Self::place(
      rate_hz,
      spans.iter().map(|row| (row[span::START_NS], row[span::ROWS])),
    ))
  }

  /// Spans of `(start in ns or NONE, rows)` placed at `rate_hz`.
  #[expect(clippy::cast_precision_loss, reason = "nanoseconds and rows far below 2^53")]
  fn place(rate_hz: f64, spans: impl Iterator<Item = (i64, i64)>) -> Self {
    let mut cursor = 0.0_f64;
    let pieces = spans
      .map(|(start_ns, rows)| {
        let rows = usize::try_from(rows).unwrap_or_default();
        let recorded = (start_ns != NONE).then_some(start_ns as f64 * 1e-9);

        // A recorded start before the span ahead's end would overlap it: laid after it instead, and not called known.
        let (t0, known) = match recorded {
          Some(t0) if t0 >= cursor => (t0, true),
          _ => (cursor, false),
        };

        cursor = t0 + rows as f64 / rate_hz;

        Piece { t0, rows, known }
      })
      .collect();

    Self { rate_hz, pieces }
  }

  /// Where the last span ends, in seconds.
  pub(super) fn duration(&self) -> f64 {
    self.pieces.last().map_or(0.0, |piece| self.end(piece))
  }

  /// Where `piece` ends, in seconds.
  #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
  pub(super) fn end(&self, piece: &Piece) -> f64 {
    piece.t0 + piece.rows as f64 / self.rate_hz
  }

  /// The time of row `row` of span `span`, in seconds; `None` for a span the stream does not hold.
  pub(super) fn time(&self, span: usize, row: f64) -> Option<f64> {
    self.pieces.get(span).map(|piece| piece.t0 + row / self.rate_hz)
  }

  /// The rows of each span that `[t0, t1)` covers, in order; spans it misses are left out.
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to the span's rows"
  )]
  pub(super) fn within(&self, t0: f64, t1: f64) -> impl Iterator<Item = Covered> + '_ {
    self.pieces.iter().enumerate().filter_map(move |(span, piece)| {
      #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
      let rows = piece.rows as f64;
      let row = |t: f64| ((t - piece.t0) * self.rate_hz).ceil().clamp(0.0, rows) as usize;
      let (first, end) = (row(t0), row(t1));

      (first < end).then_some(Covered {
        span,
        first,
        end,
        t0: piece.t0,
      })
    })
  }

  /// The gaps and joins that lie inside `[t0, t1]`, in order.
  pub(super) fn gaps(&self, t0: f64, t1: f64) -> Vec<Gap> {
    self
      .pieces
      .windows(2)
      .map(|pair| Gap {
        from: self.end(&pair[0]),
        to: pair[1].t0,
        known: pair[1].known,
      })
      .filter(|gap| gap.to >= t0 && gap.from <= t1)
      .collect()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn unknown_starts_lie_end_to_end_and_recorded_ones_keep_their_pause() {
    let timeline = Timeline::place(100.0, [(NONE, 100), (NONE, 50), (3_000_000_000, 100)].into_iter());
    let starts: Vec<(f64, bool)> = timeline.pieces.iter().map(|piece| (piece.t0, piece.known)).collect();

    assert_eq!(starts, [(0.0, false), (1.0, false), (3.0, true)]);
    assert_eq!(timeline.duration(), 4.0);
    assert_eq!(
      timeline.gaps(0.0, 10.0),
      [
        Gap {
          from: 1.0,
          to: 1.0,
          known: false
        },
        Gap {
          from: 1.5,
          to: 3.0,
          known: true
        },
      ]
    );
  }

  #[test]
  fn a_recorded_start_that_would_overlap_is_laid_after_the_span_ahead() {
    let timeline = Timeline::place(10.0, [(0, 20), (1_000_000_000, 10)].into_iter());

    assert_eq!(
      timeline.pieces[1],
      Piece {
        t0: 2.0,
        rows: 10,
        known: false
      }
    );
  }

  #[test]
  fn a_range_covers_the_rows_whose_time_lies_in_it() {
    let timeline = Timeline::place(10.0, [(NONE, 10), (NONE, 10)].into_iter());
    let covered: Vec<(usize, usize, usize)> = timeline
      .within(0.55, 1.2)
      .map(|covered| (covered.span, covered.first, covered.end))
      .collect();

    assert_eq!(covered, [(0, 6, 10), (1, 0, 2)]);
    assert_eq!(timeline.within(5.0, 6.0).count(), 0, "past the end");
    assert_eq!(timeline.time(1, 3.0), Some(1.3));
  }
}
