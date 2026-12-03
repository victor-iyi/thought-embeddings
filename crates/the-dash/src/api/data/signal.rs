//! The frequency reads: one channel's spectrogram as a `u8` image of power in dB, and every channel's band power over
//! a range, both computed by the views' own spectral code over each span the range covers, never across a gap.

use serde_json::json;
use the_ir::{Recording, Unit};
use the_view::{Band, Bands, Measure};

use super::timeline::Timeline;
use super::{bad, symbol};
use crate::error::DashError;
use crate::http::binary::{self, Column};
use crate::http::response::Response;

// Eighty decibels below the loudest bin is a hundred-millionth of its power: anything quieter is the floor.
/// The deepest dB below an image's top that its colours span.
const DYNAMIC_DB: f64 = 80.0;

/// The image value of a cell with no frame: a gap, or a window holding a NaN.
pub(super) const NO_POWER: u8 = 0;

/// The most channels one band power read measures.
const MAX_BAND_CHANNELS: usize = 512;

/// The unit of a power density of samples in `unit`.
const fn density(unit: Unit) -> &'static str {
  match unit {
    Unit::Microvolt => "µV²/Hz",
    Unit::Volt => "V²/Hz",
    Unit::Tesla => "T²/Hz",
    Unit::TeslaPerMetre => "(T/m)²/Hz",
    Unit::Pixel => "px²/Hz",
    Unit::Millisecond => "ms²/Hz",
    Unit::Arbitrary => "a.u.²/Hz",
  }
}

/// One frame of one piece: its centre's time and its power per bin.
struct Frame<'a> {
  /// Its centre, in seconds.
  t: f64,
  /// Its power per bin.
  power: &'a [f64],
}

/// The power in dB of each of `px` columns over `[t0, t1)`, `bins` per column, from `pieces` (a span's start, end and
/// frames); a column in no span is NaN.
///
/// A column takes the mean power of the frames centred in it; a column with none takes the nearest frame of its span.
fn pool(pieces: &[(f64, f64, Vec<Frame<'_>>)], (t0, t1): (f64, f64), px: usize, bins: usize) -> Vec<f64> {
  #[expect(clippy::cast_precision_loss, reason = "at most MAX_PX columns")]
  let step = (t1 - t0) / px as f64;
  let mut db = vec![f64::NAN; px * bins];
  let mut sums = vec![0.0_f64; bins];

  for (column, cell) in db.chunks_mut(bins).enumerate() {
    #[expect(clippy::cast_precision_loss, reason = "a pixel column")]
    let (from, to) = (t0 + column as f64 * step, t0 + (column + 1) as f64 * step);
    let centre = f64::midpoint(from, to);
    let Some((_, _, frames)) = pieces.iter().find(|(a, b, _)| centre >= *a && centre < *b) else {
      continue;
    };

    // Frames rise in time, so the ones centred in the column are one run found by two binary searches.
    let (first, end) = (
      frames.partition_point(|frame| frame.t < from),
      frames.partition_point(|frame| frame.t < to),
    );
    let inside = &frames[first..end.max(first)];
    sums.fill(0.0);

    if inside.is_empty() {
      // Fewer frames than columns: the nearest frame of this span (one of the two around the column) stands for it.
      let Some(nearest) = frames[first.saturating_sub(1)..(first + 1).min(frames.len())]
        .iter()
        .min_by(|a, b| (a.t - centre).abs().total_cmp(&(b.t - centre).abs()))
      else {
        continue;
      };

      sums.copy_from_slice(nearest.power);
    } else {
      for frame in inside {
        for (sum, power) in sums.iter_mut().zip(frame.power) {
          *sum += power;
        }
      }

      #[expect(clippy::cast_precision_loss, reason = "a frame count")]
      let count = inside.len() as f64;

      for sum in &mut sums {
        *sum /= count;
      }
    }

    for (out, power) in cell.iter_mut().zip(&sums) {
      *out = 10.0 * power.log10();
    }
  }

  db
}

/// The spectrogram of `channel` of stream `stream` over `[t0, t1)` in `px` columns, windows of `nfft` samples.
///
/// A column takes the mean power of the frames centred in it; a column with none takes the nearest frame of the span
/// it lies in, and a column in no span (a gap) is [`NO_POWER`].
///
/// # Errors
///
/// A 400 for a window the views refuse or longer than the range, and the IR's errors.
pub(super) fn spectrogram(
  recording: &Recording,
  stream: usize,
  clock: &Timeline,
  channel: usize,
  (t0, t1): (f64, f64),
  px: usize,
  nfft: usize,
) -> Result<Response, DashError> {
  let montage = &recording.streams()[stream].meta.montage;
  let width = montage.channels.len();
  let mut computed = Vec::new();

  for part in clock.within(t0, t1) {
    let samples = recording.span_samples(stream, part.span)?;
    let spectrogram = the_view::spectrogram(
      &samples[part.first * width..part.end * width],
      width,
      channel,
      clock.rate_hz,
      nfft,
    )?;

    #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
    let (from, to) = (
      part.t0 + part.first as f64 / clock.rate_hz,
      part.t0 + part.end as f64 / clock.rate_hz,
    );
    computed.push((part, from, to, spectrogram));
  }

  let Some(first) = computed
    .iter()
    .map(|(_, _, _, found)| found)
    .find(|found| found.frames() > 0)
  else {
    return Err(bad(format!(
      "the range holds no window of {nfft} samples: widen it or shorten `nfft`"
    )));
  };
  let (bins, hop, bin_hz) = (first.bins(), first.hop(), first.bin_hz());

  // Each piece's frames by centre time, in order.
  let pieces: Vec<(f64, f64, Vec<Frame<'_>>)> = computed
    .iter()
    .map(|(part, from, to, found)| {
      let frames = (0..found.frames())
        .filter_map(|frame| {
          #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
          let t =
            part.t0 + (part.first + found.start(frame)) as f64 / clock.rate_hz + (nfft / 2) as f64 / clock.rate_hz;

          Some(Frame {
            t,
            power: found.frame(frame)?,
          })
        })
        .collect();

      (*from, *to, frames)
    })
    .collect();

  let db = pool(&pieces, (t0, t1), px, bins);

  let top = db
    .iter()
    .copied()
    .filter(|value| value.is_finite())
    .fold(f64::NEG_INFINITY, f64::max);
  let floor = db
    .iter()
    .copied()
    .filter(|value| value.is_finite())
    .fold(f64::INFINITY, f64::min)
    .max(top - DYNAMIC_DB);
  let span = (top - floor).max(f64::EPSILON);

  // 1 to 255 spans the floor to the top; 0 is a cell with no frame. A bin of no power at all (the 0 Hz bin once each
  // frame's mean is removed) is -inf dB: below every floor, so it takes the floor's colour, not the gap's.
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 1..=255"
  )]
  let image: Vec<u8> = db
    .iter()
    .map(|&value| {
      if value.is_finite() {
        (1.0 + 254.0 * ((value - floor) / span).clamp(0.0, 1.0)).round() as u8
      } else if value == f64::NEG_INFINITY {
        1
      } else {
        NO_POWER
      }
    })
    .collect();

  let found = &montage.channels[channel];
  let header = json!({
    "stream": recording.streams()[stream].meta.name, "channel": { "index": channel, "name": found.name,
      "kind": found.kind, "unit": found.unit, "symbol": symbol(found.unit) },
    "t0": t0, "t1": t1, "px": px, "bins": bins, "nfft": nfft, "hop": hop, "bin_hz": bin_hz,
    "rate_hz": clock.rate_hz, "window": "hann", "db": [floor, top], "unit": density(found.unit),
    "missing": NO_POWER, "layout": "columns x bins, column-major, bin 0 = 0 Hz", "gaps": clock.gaps(t0, t1),
  });

  Ok(binary::response(&header, &[("image", Column::from(&image[..]))]))
}

/// Every channel's band power of stream `stream` over `[t0, t1)`: `log10` of the mean power in each classic band the
/// stream's rate can hold, `channels x bands` as `f32`, NaN for a channel with a NaN sample.
///
/// # Errors
///
/// A 400 when no classic band fits under the stream's Nyquist frequency, when the range holds too many rows or
/// none, and the IR's errors.
pub(super) fn bands(
  recording: &Recording,
  stream: usize,
  clock: &Timeline,
  (t0, t1): (f64, f64),
) -> Result<Response, DashError> {
  let montage = &recording.streams()[stream].meta.montage;
  let width = montage.channels.len();

  if width > MAX_BAND_CHANNELS {
    return Err(bad(format!(
      "the stream has {width} channels, more than the {MAX_BAND_CHANNELS} a read measures"
    )));
  }

  // The classic bands below Nyquist, less a transition: a slow stream (gaze at 60 Hz) keeps the low bands.
  let nyquist = clock.rate_hz / 2.0;
  let kept: Vec<Band> = Bands::classic()
    .bands()
    .iter()
    .filter(|band| band.high_hz <= nyquist)
    .cloned()
    .collect();

  if kept.is_empty() {
    return Err(bad(format!(
      "no classic band fits under {nyquist} Hz, the stream's Nyquist frequency"
    )));
  }

  let bands = Bands::new(kept).measure(Measure::Power);
  let pieces: Vec<&[f32]> = clock
    .within(t0, t1)
    .map(|part| {
      let samples = recording.span_samples(stream, part.span)?;

      Ok(&samples[part.first * width..part.end * width])
    })
    .collect::<Result<_, DashError>>()?;

  let channels: Vec<usize> = (0..width).collect();
  let power = the_view::band_power(&pieces, width, &channels, clock.rate_hz, &bands)?;

  #[expect(clippy::cast_possible_truncation, reason = "a log of a power, read as f32")]
  let log: Vec<f32> = power.iter().map(|&value| value.log10() as f32).collect();
  let rows: usize = pieces.iter().map(|piece| piece.len() / width).sum();

  let header = json!({
    "stream": recording.streams()[stream].meta.name, "t0": t0, "t1": t1, "rows": rows, "rate_hz": clock.rate_hz,
    "bands": bands.bands(), "measure": "power", "unit": "log10 of each channel's unit squared",
    "channels": montage.channels.iter().enumerate().map(|(index, channel)| json!({ "index": index,
      "name": channel.name, "kind": channel.kind, "unit": channel.unit, "symbol": symbol(channel.unit),
      "position": channel.position,
      "status": channel.status })).collect::<Vec<_>>(),
    "frame": montage.frame, "layout": "channels x bands, channel-major", "gaps": clock.gaps(t0, t1),
  });

  Ok(binary::response(&header, &[("log_power", Column::from(&log[..]))]))
}
