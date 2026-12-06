//! A recording's stream resampled to another rate: one store artifact per (recording, stream, rate), the only view
//! besides fits that stores new samples rather than indexes.
//!
//! Each span is resampled on its own (a span is one unbroken stretch of recording), so its rows map to the output's
//! by the [`Ratio`] alone: the output rows of input rows `[a, b)` of a span are `[ratio.at(a), ratio.at(b))`.
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`RESAMPLED_SAMPLES`] | `(rows, channels)` f32 | every span's output rows, span after span |
//! | [`RESAMPLED_SPANS`] | `(spans, 2)` i64 | each span's first output row and its output row count |

mod filter;

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::{IrError, Recording, layout::span};
use the_store::{Cancel, FileEntry, Key, Npy, NpyTable, NpyWriter, Recipe, producer};

use filter::Polyphase;
pub(crate) use filter::{Ratio, lowpass_cutoff};

use crate::batch::batches;
use crate::error::ViewError;
use crate::produce::produce;
use crate::table::{at, code, open_rows};
use crate::view::View;

/// The resampled samples' file name.
pub const RESAMPLED_SAMPLES: &str = "samples.npy";

/// The resampled spans' file name.
pub const RESAMPLED_SPANS: &str = "spans.npy";

// Closures hash no source code, so a change to what this module writes for the same recording and rate must bump
// this; the filter's tests and the SciPy parity test pin its output.
/// The resampling producer's version.
pub const RESAMPLED_VERSION: u32 = 1;

/// Columns of the resampled spans table.
pub mod resampled_span {
  /// The span's first row in the resampled samples.
  pub const FIRST: usize = 0;
  /// The span's rows after resampling.
  pub const ROWS: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["first", "rows"];
}

// A piece is the unit of parallel work: small enough that one long continuous span still spreads over every core, large
// enough that each piece pays for its dispatch.
/// The most output rows one piece of work computes.
const PIECE_ROWS: u64 = 4096;

// Pieces are computed a batch at a time and appended in order, so a build holds one batch of output whatever the
// recording's length: at 128 channels, 32 MiB.
/// The output rows a batch of pieces may hold before it is closed.
const BATCH_OUT_ROWS: u64 = 1 << 16;

/// One recording's stream, resampled and mapped.
#[derive(Debug)]
pub(crate) struct Resampled {
  /// The artifact's key.
  key: Key,
  /// The ratio from the recording's rate.
  ratio: Ratio,
  /// Values per row.
  channels: usize,
  /// The resampled samples, mapped.
  samples: Npy,
  /// Each span's first output row and row count.
  spans: NpyTable<i64, { resampled_span::WIDTH }>,
}

impl Resampled {
  /// The artifact's key.
  pub(crate) fn key(&self) -> Key {
    self.key
  }

  /// The output rows of input rows `[offset, offset + rows)` of span `span`, counted from the span's start, as the
  /// first output row and the count; `None` if they pass the span's output.
  ///
  /// The count follows from `rows` alone, never from where the stretch starts, so stretches of one length (the
  /// windows of an onset spec) have one length after resampling too.
  pub(crate) fn map(&self, span: usize, offset: u64, rows: u64) -> Option<(usize, usize)> {
    let row = self.spans.rows().get(span)?;
    let (first, count) = (self.ratio.at(offset), self.ratio.at(rows));
    let end = first.checked_add(count)?;

    // The mapped stretch lies inside the span's output, which the check at open proved lies in the samples.
    (end <= row[resampled_span::ROWS].cast_unsigned()).then(|| {
      (
        at(row[resampled_span::FIRST]) + usize::try_from(first).unwrap_or(usize::MAX),
        usize::try_from(count).unwrap_or(0),
      )
    })
  }

  /// Span `span`'s output rows, as its first row in the samples and its row count.
  pub(crate) fn span(&self, span: usize) -> Option<(usize, usize)> {
    let row = self.spans.rows().get(span)?;

    Some((at(row[resampled_span::FIRST]), at(row[resampled_span::ROWS])))
  }

  /// Output rows `[first, first + rows)` as `rows x channels` f32.
  pub(crate) fn rows(&self, first: usize, rows: usize) -> Result<&[f32], ViewError> {
    let all = self.samples.as_slice::<f32>()?;

    first
      .checked_mul(self.channels)
      .zip(rows.checked_mul(self.channels))
      .and_then(|(start, len)| all.get(start..start.checked_add(len)?))
      .ok_or_else(|| ViewError::Request(format!("resampled rows {first}..+{rows} are past the artifact's end")))
  }

  /// Maps a built artifact and checks that its spans tile its samples in order.
  fn open(dir: &Path, key: Key, ratio: Ratio, channels: usize, spans: usize) -> Result<Self, ViewError> {
    let samples = Npy::open(dir.join(RESAMPLED_SAMPLES))?;
    samples.as_slice::<f32>()?;

    let table = open_rows::<i64, { resampled_span::WIDTH }>(dir, RESAMPLED_SPANS)?;
    let invalid = |what: String| ViewError::Ir(IrError::invalid(dir, what));

    if samples.shape()
      != [
        samples.shape().first().copied().unwrap_or(0),
        code(channels).cast_unsigned(),
      ]
    {
      return Err(invalid(format!(
        "{RESAMPLED_SAMPLES} has shape {:?}, expected width {channels}",
        samples.shape()
      )));
    }

    if table.len() != spans {
      return Err(invalid(format!(
        "{RESAMPLED_SPANS} has {} rows for {spans} spans",
        table.len()
      )));
    }

    let mut next = 0_i64;

    for row in table.rows() {
      if row[resampled_span::FIRST] != next || row[resampled_span::ROWS] < 0 {
        return Err(invalid(format!(
          "{RESAMPLED_SPANS} row {row:?} does not follow row {next}"
        )));
      }

      next += row[resampled_span::ROWS];
    }

    if next.cast_unsigned() != samples.shape()[0] {
      return Err(invalid(format!(
        "the spans cover {next} rows of {}",
        samples.shape()[0]
      )));
    }

    Ok(Self {
      key,
      ratio,
      channels,
      samples,
      spans: table,
    })
  }
}

/// One piece of a build: output rows `[first, first + rows)` of span `span`.
#[derive(Debug, Clone, Copy)]
struct Piece {
  /// The span.
  span: usize,
  /// The first output row, counted from the span's start.
  first: u64,
  /// Output rows.
  rows: u64,
}

/// Writes `recording`'s stream `stream` resampled by `ratio`, low-passed at `lowpass_hz` when given, into `dir`.
///
/// Spans are cut into pieces of at most [`PIECE_ROWS`] output rows; a batch of pieces is computed on all cores and
/// appended in order, so the bytes do not depend on the thread count. `cancel` is polled before each batch and piece.
fn write(
  recording: &Recording,
  stream: usize,
  (ratio, lowpass_hz): (Ratio, Option<f64>),
  cancel: &Cancel,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let rate_hz = recording.streams()[stream].meta.rate_hz;
  let cutoff = lowpass_hz
    .map(|hz| lowpass_cutoff(ratio, rate_hz, hz))
    .transpose()
    .map_err(ViewError::Request)?
    .flatten();
  let filter = Polyphase::with_cutoff(ratio, cutoff);
  let channels = recording.streams()[stream].meta.montage.channels.len();
  let spans = recording.spans(stream)?;

  let mut table = Vec::with_capacity(spans.len());
  let mut pieces = Vec::new();
  let mut first = 0_u64;

  for (index, row) in spans.iter().enumerate() {
    let rows = ratio.at(row[span::ROWS].cast_unsigned());
    table.push([
      code(usize::try_from(first).unwrap_or(usize::MAX)),
      code(usize::try_from(rows).unwrap_or(usize::MAX)),
    ]);
    first += rows;

    let mut at = 0;

    while at < rows {
      let len = PIECE_ROWS.min(rows - at);
      pieces.push(Piece {
        span: index,
        first: at,
        rows: len,
      });
      at += len;
    }
  }

  let mut writer = NpyWriter::<f32>::create(dir, RESAMPLED_SAMPLES, &[code(channels).cast_unsigned()])?;
  let weights: Vec<u64> = pieces.iter().map(|piece| piece.rows).collect();

  for range in batches(&weights, BATCH_OUT_ROWS) {
    cancel.check()?;

    let computed = pieces[range]
      .par_iter()
      .map_init(Vec::new, |scratch, piece| -> Result<Vec<f32>, ViewError> {
        cancel.check()?;

        let input = recording.span_samples(stream, piece.span)?;
        let mut out = vec![0.0; usize::try_from(piece.rows).unwrap_or(0) * channels];
        filter.apply(input, channels, piece.first, &mut out, scratch);

        Ok(out)
      })
      .collect::<Result<Vec<_>, _>>()?;

    for out in &computed {
      writer.write(out)?;
    }
  }

  let samples = writer.finish()?;
  let spans = NpyWriter::write_rows(dir, RESAMPLED_SPANS, &table)?;

  Ok(vec![samples, spans])
}

impl View {
  // A build ends in a publish (a durable commit of several flushes) that needs no core, so a caller resampling
  // several recordings starts the next one as soon as this one's samples are computed.
  /// The selected recording at `position` in the index, its stream `stream` resampled from its own rate by the
  /// ratio, low-passed at the cutoff in Hz when one is given: built on all cores the first time, mapped after.
  ///
  /// `computed` is called once the samples are computed and only the publish is left, from the thread that built
  /// them, and again when this returns `Ok`: a caller that waits for the first call keeps it and ignores the second.
  /// It is not called when the build fails.
  ///
  /// # Errors
  ///
  /// As the store and the IR fail.
  pub(crate) fn resampled(
    &self,
    position: usize,
    stream: usize,
    (ratio, lowpass_hz): (Ratio, Option<f64>),
    computed: &(dyn Fn() + Sync),
  ) -> Result<Arc<Resampled>, ViewError> {
    #[cfg(test)]
    let _flight = self.flights.enter_flight();

    self.cancel().check()?;

    let entry = &self.dataset().index().recordings[position];
    let recording = self.recording(position)?;
    let meta = &recording.streams()[stream].meta;
    let channels = meta.montage.channels.len();

    // A low-pass joins the parameters only when given, so every resampled stream without one keeps its key.
    let recipe = Recipe::new("view.resampled", producer!("the-view/resampled", RESAMPLED_VERSION)).input(entry.key);
    let recipe = match lowpass_hz {
      None => recipe.params(&(&meta.name, ratio.up, ratio.down))?,
      Some(hz) => recipe.params(&(&meta.name, ratio.up, ratio.down, hz))?,
    };

    let (artifact, _) = produce(self.store(), &recipe, |dir| {
      let written = {
        #[cfg(test)]
        let _computing = self.flights.enter_compute();

        write(&recording, stream, (ratio, lowpass_hz), self.cancel(), dir)
      };

      if written.is_ok() {
        computed();
      }

      written
    })?;

    let spans = recording.spans(stream)?.len();

    let opened = Arc::new(Resampled::open(&artifact.dir, artifact.key(), ratio, channels, spans)?);

    computed();

    Ok(opened)
  }
}

/// How many resampling builds ran at once, and how many were in flight (asked for and not yet returned), and the
/// most of each seen: what the tests of a frame's pipeline read.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct Flights {
  /// Builds computing samples now.
  computing: std::sync::atomic::AtomicUsize,
  /// Calls of [`View::resampled`] under way now.
  in_flight: std::sync::atomic::AtomicUsize,
  /// The most builds seen computing at once.
  pub(crate) most_computing: std::sync::atomic::AtomicUsize,
  /// The most calls seen in flight at once.
  pub(crate) most_in_flight: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl Flights {
  /// Counts one more build computing until the guard drops.
  fn enter_compute(&self) -> Leave<'_> {
    Leave::enter(&self.computing, &self.most_computing)
  }

  /// Counts one more call in flight until the guard drops.
  fn enter_flight(&self) -> Leave<'_> {
    Leave::enter(&self.in_flight, &self.most_in_flight)
  }
}

/// Takes one off a [`Flights`] counter when dropped.
#[cfg(test)]
struct Leave<'a>(&'a std::sync::atomic::AtomicUsize);

#[cfg(test)]
impl<'a> Leave<'a> {
  /// One more on `now`, with `most` raised to it.
  fn enter(now: &'a std::sync::atomic::AtomicUsize, most: &std::sync::atomic::AtomicUsize) -> Self {
    let held = now.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    most.fetch_max(held, std::sync::atomic::Ordering::SeqCst);

    Self(now)
  }
}

#[cfg(test)]
impl Drop for Leave<'_> {
  fn drop(&mut self) {
    self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
  }
}
