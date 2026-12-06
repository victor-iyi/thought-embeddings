//! A rational resampling ratio and the polyphase FIR filter that applies it, with the design `SciPy`'s
//! `resample_poly` uses by default, so the two agree on the same input.

// The design is `SciPy`'s default, kept so a result can be checked against it: a Kaiser window of beta 5 and half
// `HALF_PER_RATE` taps per unit of the larger of up and down.
/// The Kaiser window's beta.
const BETA: f64 = 5.0;

/// Taps on each side of the centre, per unit of the larger of the ratio's two terms.
const HALF_PER_RATE: u64 = 10;

// A Kaiser window of beta 5 has a transition band about 5.85 / half wide, in units of the cutoff's own scale, so this
// many taps per side over the cutoff puts the band within a quarter of the cutoff: a 40 Hz low-pass stops by 50 Hz.
/// Taps on each side of the centre per unit of the inverse low-pass cutoff (as a fraction of the upsampled Nyquist).
const HALF_PER_LOWPASS: f64 = 12.0;

// Beyond this the filter has hundreds of thousands of taps; such a rate is better reached in two steps.
/// The largest term a ratio may have once reduced.
pub(crate) const MAX_TERM: u64 = 10_000;

/// A resampling ratio `up / down` in lowest terms: the output rate over the input rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ratio {
  /// The upsampling factor.
  pub(crate) up: u64,
  /// The downsampling factor.
  pub(crate) down: u64,
}

/// `hz` in thousandths of a hertz, if it is a whole number of them below 2^53.
fn milli(hz: f64) -> Option<u64> {
  let scaled = hz * 1000.0;
  let rounded = scaled.round();

  // A rate is positive and finite, so the rounded value is a whole number in u64's range below 2^53.
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "checked positive, whole and below 2^53"
  )]
  let whole = rounded as u64;

  (hz.is_finite() && hz > 0.0 && (scaled - rounded).abs() <= 1e-9 * scaled.max(1.0) && rounded < 2_f64.powi(53))
    .then_some(whole)
}

impl Ratio {
  /// The ratio from `from_hz` to `to_hz`.
  ///
  /// # Errors
  ///
  /// A message if a rate is not finite and positive, is not a whole number of millihertz, or the reduced ratio has a
  /// term above [`MAX_TERM`].
  pub(crate) fn between(from_hz: f64, to_hz: f64) -> Result<Self, String> {
    let (Some(from), Some(to)) = (milli(from_hz), milli(to_hz)) else {
      return Err(format!(
        "cannot resample {from_hz} Hz to {to_hz} Hz: rates must be positive whole numbers of millihertz"
      ));
    };

    let common = gcd(from, to);
    let (up, down) = (to / common, from / common);

    if up.max(down) > MAX_TERM {
      return Err(format!(
        "cannot resample {from_hz} Hz to {to_hz} Hz: the ratio {up}/{down} needs a filter too long to apply; \
         resample in two steps"
      ));
    }

    Ok(Self { up, down })
  }

  /// Whether the ratio changes nothing.
  pub(crate) fn is_identity(self) -> bool {
    self.up == self.down
  }

  /// The output row a span's input row `row` begins at: `ceil(row * up / down)`.
  ///
  /// The output rows of a stretch of input rows `[a, b)` are `[at(a), at(b))`: those whose instant falls in it.
  pub(crate) fn at(self, row: u64) -> u64 {
    let scaled = u128::from(row) * u128::from(self.up);

    // At most `row * up / down` rounded up, so no wider than `row * MAX_TERM`.
    u64::try_from(scaled.div_ceil(u128::from(self.down))).unwrap_or(u64::MAX)
  }
}

/// The greatest common divisor.
fn gcd(mut a: u64, mut b: u64) -> u64 {
  while b != 0 {
    (a, b) = (b, a % b);
  }

  a
}

/// The modified Bessel function of the first kind, order zero, by its power series.
fn bessel_i0(x: f64) -> f64 {
  let quarter = x * x / 4.0;
  let (mut term, mut sum) = (1.0_f64, 1.0_f64);

  for k in 1..500_u32 {
    term *= quarter / f64::from(k * k);
    sum += term;

    if term < sum * 1e-17 {
      break;
    }
  }

  sum
}

/// `sin(pi x) / (pi x)`, 1 at 0.
fn sinc(x: f64) -> f64 {
  if x == 0.0 {
    return 1.0;
  }

  let px = std::f64::consts::PI * x;

  px.sin() / px
}

/// The cutoff of a low-pass at `lowpass_hz` on a recording at `from_hz` resampled by `ratio`, as a fraction of the
/// upsampled Nyquist rate (`firwin`'s scale), when it is below the one the rate change needs; `None` when the rate
/// change filters as much already, so the low-pass changes nothing.
///
/// # Errors
///
/// A message if `lowpass_hz` is not finite and positive.
pub(crate) fn lowpass_cutoff(ratio: Ratio, from_hz: f64, lowpass_hz: f64) -> Result<Option<f64>, String> {
  if !(lowpass_hz.is_finite() && lowpass_hz > 0.0) {
    return Err(format!("a low-pass at {lowpass_hz} Hz: it must be finite and positive"));
  }

  // Both terms are at most MAX_TERM, exact in f64.
  #[expect(clippy::cast_precision_loss, reason = "small whole numbers, exact in f64")]
  let (up, rate) = (ratio.up as f64, ratio.up.max(ratio.down) as f64);
  let cutoff = 2.0 * lowpass_hz / (from_hz * up);

  Ok((cutoff < 1.0 / rate).then_some(cutoff))
}

/// The polyphase filter for one [`Ratio`]: a low-pass FIR at the lower of the two Nyquist rates (or at a lower
/// cutoff, when one is asked for), scaled by `up`.
#[derive(Debug, Clone)]
pub(crate) struct Polyphase {
  /// The ratio.
  ratio: Ratio,
  /// Taps on each side of the centre.
  half: i64,
  /// The taps, `2 * half + 1` of them.
  taps: Vec<f64>,
}

impl Polyphase {
  /// The filter `SciPy`'s `resample_poly(x, up, down)` designs: `firwin(2 half + 1, 1 / max(up, down),
  /// window=('kaiser', 5.0))`, scaled to sum to `up`.
  #[cfg(test)]
  pub(crate) fn new(ratio: Ratio) -> Self {
    Self::with_cutoff(ratio, None)
  }

  /// The filter `SciPy`'s `resample_poly(x, up, down)` designs, its cutoff lowered to `cutoff` (from
  /// [`lowpass_cutoff`]) and its taps lengthened so the transition stays within a quarter of the cutoff; `None` is
  /// `SciPy`'s design exactly.
  pub(crate) fn with_cutoff(ratio: Ratio, cutoff: Option<f64>) -> Self {
    let rate = ratio.up.max(ratio.down);

    // The longer of the two designs' lengths; the low-pass's is a few hundred taps at most for any EEG rate.
    #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_sign_loss,
      reason = "a positive tap count far below u64::MAX"
    )]
    let half = cutoff
      .map_or(HALF_PER_RATE * rate, |cutoff| {
        (HALF_PER_LOWPASS / cutoff).ceil().min(1e9) as u64
      })
      .max(HALF_PER_RATE * rate);
    let count = 2 * half + 1;

    // Both are at most a few times 10^9, exact in f64.
    #[expect(clippy::cast_precision_loss, reason = "small whole numbers, exact in f64")]
    let (cutoff, centre, last) = (cutoff.unwrap_or(1.0 / rate as f64), half as f64, (count - 1) as f64);

    let norm = bessel_i0(BETA);

    let mut taps: Vec<f64> = (0..count)
      .map(|n| {
        #[expect(clippy::cast_precision_loss, reason = "a tap index, exact in f64")]
        let n = n as f64;

        let ratio = 2.0 * n / last - 1.0;
        let window = bessel_i0(BETA * (1.0 - ratio * ratio).max(0.0).sqrt()) / norm;

        cutoff * sinc(cutoff * (n - centre)) * window
      })
      .collect();

    let sum: f64 = taps.iter().sum();

    // SciPy scales the design to unit gain at zero frequency, then by `up` for the zeros upsampling inserts.
    #[expect(clippy::cast_precision_loss, reason = "a ratio term, exact in f64")]
    let gain = ratio.up as f64 / sum;

    for tap in &mut taps {
      *tap *= gain;
    }

    Self {
      ratio,
      half: i64::try_from(half).unwrap_or(i64::MAX),
      taps,
    }
  }

  /// Output rows `first..` of one stretch of `input` (`rows x channels`, row-major), written to `out` (a whole number
  /// of rows) as `SciPy`'s `resample_poly` would along axis 0, with zeros past both ends.
  ///
  /// `scratch` is reused between calls; it holds one row of f64 sums.
  pub(crate) fn apply(&self, input: &[f32], channels: usize, first: u64, out: &mut [f32], scratch: &mut Vec<f64>) {
    let rows = i64::try_from(input.len() / channels.max(1)).unwrap_or(i64::MAX);
    let (up, down) = (
      i64::try_from(self.ratio.up).unwrap_or(1),
      i64::try_from(self.ratio.down).unwrap_or(1),
    );

    scratch.clear();
    scratch.resize(channels, 0.0);

    for (offset, row) in out.chunks_exact_mut(channels).enumerate() {
      let k = i64::try_from(first).unwrap_or(i64::MAX) + i64::try_from(offset).unwrap_or(i64::MAX);
      let centre = k * down + self.half;

      // Input rows j with 0 <= k down - j up + half <= 2 half.
      let low = ((centre - 2 * self.half).max(0) + up - 1) / up;
      let high = (centre.div_euclid(up)).min(rows - 1);

      scratch.fill(0.0);

      for j in low..=high {
        let tap = self.taps[usize::try_from(centre - j * up).unwrap_or(0)];
        let at = usize::try_from(j).unwrap_or(0) * channels;

        for (sum, &value) in scratch.iter_mut().zip(&input[at..at + channels]) {
          *sum += tap * f64::from(value);
        }
      }

      for (value, &sum) in row.iter_mut().zip(scratch.iter()) {
        // A weighted sum of f32 samples with gain near one stays in f32's range.
        #[expect(clippy::cast_possible_truncation, reason = "a filtered f32 sample fits an f32")]
        let narrowed = sum as f32;
        *value = narrowed;
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn ratios_reduce_and_refuse_what_cannot_be_applied() -> Result<(), String> {
    assert_eq!(Ratio::between(500.0, 250.0)?, Ratio { up: 1, down: 2 });
    assert_eq!(Ratio::between(1000.0, 256.0)?, Ratio { up: 32, down: 125 });
    assert_eq!(Ratio::between(128.0, 128.0)?, Ratio { up: 1, down: 1 });
    assert_eq!(Ratio::between(1017.25, 1017.25)?, Ratio { up: 1, down: 1 });

    assert!(Ratio::between(500.0, f64::NAN).is_err());
    assert!(Ratio::between(0.0, 250.0).is_err());
    assert!(
      Ratio::between(500.0, 1.0e-4).is_err(),
      "not a whole number of millihertz"
    );
    assert!(Ratio::between(10_007.0, 10_009.0).is_err(), "terms above the bound");

    Ok(())
  }

  #[test]
  fn an_input_stretch_maps_to_the_output_rows_whose_instants_fall_in_it() {
    let half = Ratio { up: 1, down: 2 };
    assert_eq!([half.at(0), half.at(1), half.at(2), half.at(3)], [0, 1, 1, 2]);

    let odd = Ratio { up: 32, down: 125 };
    assert_eq!(odd.at(125), 32);
    assert_eq!(odd.at(1), 1, "the first output instant after input row 0");
  }

  #[test]
  fn the_filter_has_unit_gain_scaled_by_up_and_is_symmetric() {
    let filter = Polyphase::new(Ratio { up: 2, down: 3 });
    let sum: f64 = filter.taps.iter().sum();

    assert!((sum - 2.0).abs() < 1e-12);
    assert_eq!(filter.taps.len(), 61);

    for (a, b) in filter.taps.iter().zip(filter.taps.iter().rev()) {
      assert!((a - b).abs() < 1e-15);
    }
  }

  #[test]
  fn a_low_pass_only_counts_below_the_rate_change_and_lengthens_the_filter() -> Result<(), String> {
    let down = Ratio { up: 1, down: 5 };

    assert_eq!(
      lowpass_cutoff(down, 500.0, 60.0)?,
      None,
      "100 Hz already stops at 50 Hz"
    );
    assert_eq!(lowpass_cutoff(down, 500.0, 40.0)?, Some(0.16));
    assert!(lowpass_cutoff(down, 500.0, f64::NAN).is_err() && lowpass_cutoff(down, 500.0, 0.0).is_err());

    let same = Ratio { up: 1, down: 1 };
    let filter = Polyphase::with_cutoff(same, lowpass_cutoff(same, 1000.0, 40.0)?);
    let sum: f64 = filter.taps.iter().sum();

    assert_eq!(filter.taps.len(), 2 * 150 + 1);
    assert!((sum - 1.0).abs() < 1e-12, "unit gain at zero frequency");
    assert_eq!(Polyphase::with_cutoff(down, None).taps, Polyphase::new(down).taps);

    Ok(())
  }

  #[test]
  fn a_constant_signal_stays_constant_away_from_the_edges() {
    let filter = Polyphase::new(Ratio { up: 1, down: 2 });
    let input = vec![3.0_f32; 400 * 2];
    let mut out = vec![0.0_f32; 200 * 2];

    filter.apply(&input, 2, 0, &mut out, &mut Vec::new());

    for row in out[40..360].as_chunks::<2>().0 {
      assert!((row[0] - 3.0).abs() < 1e-4 && (row[1] - 3.0).abs() < 1e-4, "{row:?}");
    }

    let mut tail = vec![0.0_f32; 10 * 2];
    filter.apply(&input, 2, 100, &mut tail, &mut Vec::new());
    assert_eq!(tail, out[200..220], "rows computed apart equal rows computed together");
  }
}
