//! A waveform read: per channel, the smallest and largest sample in each pixel column (so a spike survives any zoom),
//! or every sample when the range holds no more rows than columns; each channel quantised to `i16` with its own scale
//! and offset, a value with no sample marked [`MISSING`].

use serde_json::json;
use the_ir::Recording;

use super::timeline::Timeline;
use super::{MAX_WAVE_VALUES, bad, symbol};
use crate::error::DashError;
use crate::http::binary::{self, Column};
use crate::http::response::Response;

/// The `i16` that marks a column or sample with no value: a gap, or NaN samples only.
pub(super) const MISSING: i16 = i16::MIN;

/// The largest magnitude a quantised value takes, so [`MISSING`] is never a value.
const LEVELS: f32 = 32_767.0;

/// How one channel's values were quantised: a value is `q * scale + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Quantised {
  /// Units per step.
  pub(super) scale: f32,
  /// The value of step 0.
  pub(super) offset: f32,
}

/// `values` quantised to `i16` into `out`, NaN as [`MISSING`]; the steps span the finite values' range.
pub(super) fn quantise(values: &[f32], out: &mut Vec<i16>) -> Quantised {
  let (lo, hi) = values
    .iter()
    .filter(|value| value.is_finite())
    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &value| {
      (lo.min(value), hi.max(value))
    });

  let quantised = if lo < hi {
    Quantised {
      scale: (hi - lo) / (2.0 * LEVELS),
      offset: f32::midpoint(lo, hi),
    }
  } else {
    Quantised {
      scale: 1.0,
      offset: if lo.is_finite() { lo } else { 0.0 },
    }
  };

  out.extend(values.iter().map(|&value| {
    if value.is_finite() {
      // Clamped to the levels, so the cast cannot wrap.
      #[expect(clippy::cast_possible_truncation, reason = "clamped to the i16 levels")]
      let step = ((value - quantised.offset) / quantised.scale)
        .round()
        .clamp(-LEVELS, LEVELS) as i16;

      step
    } else {
      MISSING
    }
  }));

  quantised
}

/// The waveform of `channels` of stream `stream` over `[t0, t1)` in `px` columns.
///
/// # Errors
///
/// A 400 when the range covers more than [`MAX_WAVE_VALUES`] values, and the IR's errors.
pub(super) fn read(
  recording: &Recording,
  stream: usize,
  clock: &Timeline,
  channels: &[usize],
  (t0, t1): (f64, f64),
  px: usize,
) -> Result<Response, DashError> {
  let montage = &recording.streams()[stream].meta.montage;
  let width = montage.channels.len();
  let covered: Vec<_> = clock.within(t0, t1).collect();
  let rows: usize = covered.iter().map(|covered| covered.end - covered.first).sum();

  if rows.saturating_mul(width) > MAX_WAVE_VALUES {
    return Err(bad(format!(
      "{rows} rows of {width} channels pass {MAX_WAVE_VALUES} values: narrow the range"
    )));
  }

  let exact = rows <= px;
  let columns = if exact { rows } else { px };
  let count = channels.len();

  // Channel-major, so each channel's values are one run the page draws from.
  let (mut low, mut high) = (vec![f32::NAN; count * columns], vec![f32::NAN; count * columns]);
  let mut times = Vec::with_capacity(if exact { rows } else { 0 });
  #[expect(clippy::cast_precision_loss, reason = "a pixel count, far below 2^52")]
  let scale = px as f64 / (t1 - t0);

  // One pass over time-major rows, in order, under a heavy permit. Channels side by side on rayon (each channel's columns
  // one task) were measured with the `dash/signals/wave` benchmark and did not reliably pay for their dispatch: the
  // read is bound by the mapped pages' first touch, not the comparisons.
  for part in &covered {
    let samples = recording.span_samples(stream, part.span)?;

    for row in part.first..part.end {
      #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
      let t = part.t0 + row as f64 / clock.rate_hz;

      #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the columns"
      )]
      let column = if exact {
        times.len()
      } else {
        (((t - t0) * scale).max(0.0) as usize).min(px - 1)
      };

      if exact {
        #[expect(clippy::cast_possible_truncation, reason = "seconds within a range, read as f32")]
        times.push((t - t0) as f32);
      }

      let values = &samples[row * width..(row + 1) * width];

      for (k, &channel) in channels.iter().enumerate() {
        let value = values[channel];
        let at = k * columns + column;

        // `min` and `max` ignore a NaN on either side: an empty cell takes the first sample, a NaN sample is skipped.
        low[at] = low[at].min(value);
        high[at] = high[at].max(value);
      }
    }
  }

  let mut infos = Vec::with_capacity(count);
  let (mut low_q, mut high_q) = (Vec::with_capacity(low.len()), Vec::with_capacity(high.len()));

  for (k, &channel) in channels.iter().enumerate() {
    let cells = k * columns..(k + 1) * columns;

    // Both runs share one scale, so a column's min and max read back on the same steps.
    let both: Vec<f32> = low[cells.clone()].iter().chain(&high[cells.clone()]).copied().collect();
    let mut steps = Vec::with_capacity(both.len());
    let quantised = quantise(&both, &mut steps);

    low_q.extend_from_slice(&steps[..columns]);
    high_q.extend_from_slice(&steps[columns..]);

    let found = &montage.channels[channel];
    infos.push(
      json!({ "index": channel, "name": found.name, "kind": found.kind, "unit": found.unit,
      "symbol": symbol(found.unit), "status": found.status, "scale": quantised.scale, "offset": quantised.offset }),
    );
  }

  let header = json!({
    "stream": recording.streams()[stream].meta.name, "rate_hz": clock.rate_hz, "t0": t0, "t1": t1, "px": px,
    "mode": if exact { "exact" } else { "minmax" }, "rows": rows, "columns": columns, "missing": MISSING,
    "channels": infos, "gaps": clock.gaps(t0, t1),
  });

  // Exact samples are one value per row, each at its own time from `t0`.
  let sent = if exact {
    vec![("value", Column::from(&low_q[..])), ("t", Column::from(&times[..]))]
  } else {
    vec![("min", Column::from(&low_q[..])), ("max", Column::from(&high_q[..]))]
  };

  Ok(binary::response(&header, &sent))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn quantised_values_read_back_within_half_a_step_and_nan_is_missing() {
    let values = [-3.0, 0.5, 7.25, f32::NAN, 2.0];
    let mut steps = Vec::new();
    let quantised = quantise(&values, &mut steps);

    assert_eq!(steps[3], MISSING);

    for (value, step) in values.iter().zip(&steps).filter(|(value, _)| value.is_finite()) {
      let back = f32::from(*step) * quantised.scale + quantised.offset;

      assert!(
        (back - value).abs() <= quantised.scale / 2.0 + 1e-6,
        "{value} read back as {back}"
      );
    }

    assert_eq!(
      (steps[0], steps[2]),
      (-32_767, 32_767),
      "the range's ends are the extreme steps"
    );
  }

  #[test]
  fn a_constant_or_empty_channel_reads_back_exactly() {
    let mut steps = Vec::new();

    assert_eq!(
      quantise(&[4.0, 4.0], &mut steps),
      Quantised {
        scale: 1.0,
        offset: 4.0
      }
    );
    assert_eq!(steps, [0, 0]);

    steps.clear();
    quantise(&[f32::NAN], &mut steps);
    assert_eq!(steps, [MISSING]);
  }
}
