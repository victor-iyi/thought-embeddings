//! The band power of one channel of one run of valid rows: its mean removed, a zero-phase band-pass in the frequency
//! domain, the analytic signal (Hilbert), and its envelope summed over each segment's rows.
//!
//! A run is zero-padded past the filter's tail, so the band-pass, a circular convolution here, does not wrap the run's
//! end onto its start. Its mean is removed first, so the step from its level to the padding's zeros makes no power.

use std::collections::HashMap;
use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::{Band, Measure};

// A raised-cosine edge of width `w` Hz has an impulse response that decays as 1/t^3. With four periods of 1/w seconds
// past a run, even a run of a hundred rows keeps its mean envelope within 1e-3 of a filter padded without limit (the
// test below holds it to that); two periods would allow several times more.
/// How many edge periods (`1 / transition` seconds) of padding follow a run.
const TAIL_PERIODS: f64 = 4.0;

/// The rows of padding the filter's tail needs at `rate_hz` with edges falling over `transition_hz`.
pub(crate) fn tail(rate_hz: f64, transition_hz: f64) -> usize {
  // Both are checked finite and positive; a rate times a few seconds is far below usize::MAX.
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive count of rows"
  )]
  let rows = (TAIL_PERIODS * rate_hz / transition_hz).ceil() as usize;

  rows
}

/// The smallest length of the form `2^a 3^b 5^c` at or above both `2 n` and `n + tail`: the run, padded past the
/// filter's tail, at a length the FFT is fast at.
pub(crate) fn fft_len(n: usize, tail: usize) -> usize {
  let target = (2 * n).max(n + tail).max(2);
  let mut best = usize::MAX;
  let mut five = 1_usize;

  while five < best {
    let mut three = five;

    while three < best {
      let mut length = three;

      while length < target {
        length *= 2;
      }

      best = best.min(length);
      three = three.saturating_mul(3);
    }

    five = five.saturating_mul(5);
  }

  best
}

/// The band-pass gain at `hz`: 1 inside `[low, high]`, falling to 0 over `transition` outside each edge along a raised
/// cosine, 0 beyond.
pub(crate) fn gain(band: &Band, transition: f64, hz: f64) -> f64 {
  let fall = |past: f64| {
    if past >= transition {
      0.0
    } else {
      f64::midpoint(1.0, (std::f64::consts::PI * past / transition).cos())
    }
  };

  if hz < band.low_hz {
    fall(band.low_hz - hz)
  } else if hz > band.high_hz {
    fall(hz - band.high_hz)
  } else {
    1.0
  }
}

/// What one transform length needs: its plans, and each band's gains over the bins where they are not zero.
pub(crate) struct Plan {
  /// The transform's length.
  len: usize,
  /// The real-to-complex transform.
  forward: Arc<dyn RealToComplex<f64>>,
  /// The inverse complex transform.
  inverse: Arc<dyn Fft<f64>>,
  /// Per band: its first bin with a gain, and the gains from there.
  gains: Vec<(usize, Vec<f64>)>,
}

/// Plans by length, made on one thread and shared by every task: a long run's plan and gains exist once, not once per
/// worker.
pub(crate) struct Plans {
  /// Real-to-complex plans.
  real: RealFftPlanner<f64>,
  /// Complex plans.
  complex: FftPlanner<f64>,
  /// What each length needs.
  made: HashMap<usize, Arc<Plan>>,
}

impl Plans {
  /// No plan yet.
  pub(crate) fn new() -> Self {
    Self {
      real: RealFftPlanner::new(),
      complex: FftPlanner::new(),
      made: HashMap::new(),
    }
  }

  /// The plan for `len` at `rate_hz` over `bands`, made once.
  #[expect(clippy::cast_precision_loss, reason = "lengths and bins far below 2^53")]
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bins clamped to the spectrum"
  )]
  pub(crate) fn plan(&mut self, len: usize, rate_hz: f64, bands: &[Band], transition: f64) -> Arc<Plan> {
    if let Some(plan) = self.made.get(&len) {
      return Arc::clone(plan);
    }

    let step = rate_hz / len as f64;
    let top = len / 2;

    let gains = bands
      .iter()
      .map(|band| {
        let first = (((band.low_hz - transition) / step).floor().max(0.0) as usize).min(top);
        let last = (((band.high_hz + transition) / step).ceil() as usize).min(top);

        (
          first,
          (first..=last)
            .map(|bin| gain(band, transition, bin as f64 * step))
            .collect(),
        )
      })
      .collect();

    let plan = Arc::new(Plan {
      len,
      forward: self.real.plan_fft_forward(len),
      inverse: self.complex.plan_fft_inverse(len),
      gains,
    });

    self.made.insert(len, Arc::clone(&plan));

    plan
  }
}

/// A worker's buffers, reused from task to task.
#[derive(Default)]
pub(crate) struct Scratch {
  /// The padded input.
  input: Vec<f64>,
  /// Its spectrum.
  spectrum: Vec<Complex<f64>>,
  /// One band's analytic signal.
  analytic: Vec<Complex<f64>>,
  /// Scratch for the transforms.
  work: Vec<Complex<f64>>,
}

/// Sums of `measure` of each band's envelope over each of `segments` (first row, rows) of one run of a channel,
/// written to `out` as `segments x bands`, segment-major. The run's mean is removed first.
///
/// # Errors
///
/// A message if a segment ends past the run, or the transform refuses its buffers (which a plan made for its length
/// never does).
///
/// # Panics
///
/// If `out` is not `segments.len() * bands` long, or `plan` is for a length below the run's.
#[expect(
  clippy::cast_precision_loss,
  reason = "a transform length and a row count, far below 2^53"
)]
pub(crate) fn sums(
  plan: &Plan,
  scratch: &mut Scratch,
  samples: &[f64],
  measure: Measure,
  segments: &[(usize, usize)],
  out: &mut [f64],
) -> Result<(), String> {
  let (n, len, bands) = (samples.len(), plan.len, plan.gains.len());

  assert_eq!(out.len(), segments.len() * bands, "one sum per segment and band");
  assert!(len >= n, "the plan holds the run");

  if let Some(&(first, rows)) = segments.iter().find(|&&(first, rows)| first + rows > n) {
    return Err(format!(
      "a segment of rows {first}..{} ends past its run of {n} rows",
      first + rows
    ));
  }

  let mean = if n == 0 {
    0.0
  } else {
    samples.iter().sum::<f64>() / n as f64
  };

  scratch.input.clear();
  scratch.input.extend(samples.iter().map(|&value| value - mean));
  scratch.input.resize(len, 0.0);
  scratch.spectrum.clear();
  scratch.spectrum.resize(len / 2 + 1, Complex::default());

  let (forward_work, inverse_work) = (plan.forward.get_scratch_len(), plan.inverse.get_inplace_scratch_len());
  scratch.work.resize(forward_work.max(inverse_work), Complex::default());

  plan
    .forward
    .process_with_scratch(
      &mut scratch.input,
      &mut scratch.spectrum,
      &mut scratch.work[..forward_work],
    )
    .map_err(|error| error.to_string())?;

  out.fill(0.0);
  let scale = 1.0 / len as f64;

  for (b, (first, gains)) in plan.gains.iter().enumerate() {
    // The analytic signal's spectrum: positive frequencies doubled, negative ones zero, DC and Nyquist kept once.
    scratch.analytic.clear();
    scratch.analytic.resize(len, Complex::default());

    for (offset, &g) in gains.iter().enumerate().filter(|&(_, &g)| g != 0.0) {
      let bin = first + offset;
      let once = bin == 0 || (len.is_multiple_of(2) && bin == len / 2);

      scratch.analytic[bin] = scratch.spectrum[bin] * (g * if once { 1.0 } else { 2.0 });
    }

    plan
      .inverse
      .process_with_scratch(&mut scratch.analytic, &mut scratch.work[..inverse_work]);

    for (s, &(start, rows)) in segments.iter().enumerate() {
      let window = &scratch.analytic[start..start + rows];

      out[s * bands + b] = match measure {
        Measure::Amplitude => window.iter().map(|value| value.norm_sqr().sqrt() * scale).sum(),
        Measure::Power => window.iter().map(|value| value.norm_sqr() * scale * scale).sum(),
      };
    }
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A band from `low` to `high` Hz.
  fn band(low: f64, high: f64) -> Band {
    Band {
      name: "test".into(),
      low_hz: low,
      high_hz: high,
    }
  }

  /// `samples`' sums over `segments` for `bands`, as one task computes them.
  fn run(
    samples: &[f64],
    rate: f64,
    bands: &[Band],
    measure: Measure,
    segments: &[(usize, usize)],
  ) -> Result<Vec<f64>, String> {
    let len = fft_len(samples.len(), tail(rate, 1.0));
    let plan = Plans::new().plan(len, rate, bands, 1.0);
    let mut out = vec![0.0; segments.len() * bands.len()];

    sums(&plan, &mut Scratch::default(), samples, measure, segments, &mut out)?;

    Ok(out)
  }

  #[test]
  fn lengths_are_fast_and_cover_the_run_and_the_filters_tail() {
    assert_eq!(fft_len(1, 0), 2);
    assert_eq!(fft_len(100, 0), 200);
    assert_eq!(fft_len(101, 0), 216);
    assert_eq!(fft_len(100, 2000), 2160, "a short run padded past the tail");
    assert_eq!(tail(500.0, 1.0), 2000);

    for n in 1..300 {
      let len = fft_len(n, 50);
      let mut rest = len;

      for factor in [2, 3, 5] {
        while rest.is_multiple_of(factor) {
          rest /= factor;
        }
      }

      assert!(len >= 2 * n && len >= n + 50 && rest == 1, "{n}: {len}");
    }
  }

  #[test]
  fn the_gain_passes_the_band_and_falls_along_a_raised_cosine() {
    let alpha = band(8.0, 13.0);

    assert_eq!(gain(&alpha, 2.0, 10.0), 1.0);
    assert!(
      (gain(&alpha, 2.0, 7.0) - 0.5).abs() < 1e-12,
      "half way down the transition"
    );
    assert_eq!(gain(&alpha, 2.0, 5.0), 0.0);
  }

  #[test]
  fn a_sine_in_a_band_has_its_amplitude_there_and_nearly_none_elsewhere() -> Result<(), String> {
    let rate = 500.0;

    let sine = |offset: f64| -> Vec<f64> {
      (0..2000_i32)
        .map(|t| offset + 3.0 * (2.0 * std::f64::consts::PI * 10.0 * f64::from(t) / rate).sin())
        .collect()
    };

    let samples = sine(50.0);
    let bands = [band(8.0, 13.0), band(20.0, 30.0), band(1.0, 4.0)];
    let middle = run(&samples, rate, &bands, Measure::Amplitude, &[(500, 1000)])?;

    assert!(
      (middle[0] / 1000.0 - 3.0).abs() < 1e-3,
      "alpha amplitude {}",
      middle[0] / 1000.0
    );
    assert!(middle[1] / 1000.0 < 1e-3, "beta amplitude {}", middle[1] / 1000.0);

    // An offset changes nothing, not even at the run's edge: the mean is removed before the zero padding.
    let edge = run(&samples, rate, &bands, Measure::Amplitude, &[(0, 100)])?;
    let level = run(&sine(0.0), rate, &bands, Measure::Amplitude, &[(0, 100)])?;

    for (with, without) in edge.iter().zip(&level) {
      assert!(
        (with - without).abs() < 1e-6 * without.abs().max(1.0),
        "{with} against {without}"
      );
    }

    let power = run(&samples, rate, &bands, Measure::Power, &[(500, 1000)])?;
    assert!((power[0] / 1000.0 - 9.0).abs() < 1e-2, "power is the squared envelope");

    assert!(
      run(&samples, rate, &bands, Measure::Power, &[(1990, 20)]).is_err(),
      "past the run"
    );

    Ok(())
  }

  #[test]
  fn the_padded_tail_keeps_a_short_run_within_a_thousandth_of_an_unlimited_filter() -> Result<(), String> {
    let rate = 500.0;
    let bands = [band(4.0, 8.0), band(8.0, 13.0), band(13.0, 30.0)];

    // A deterministic noise-like run of 106 rows, about a fixation's length.
    let mut state = 12_345_u64;
    let samples: Vec<f64> = (0..106)
      .map(|_| {
        state = state
          .wrapping_mul(6_364_136_223_846_793_005)
          .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(state >> 40).unwrap_or(0)) / f64::from(1_u32 << 24) - 0.5
      })
      .collect();

    let measure = |len: usize| -> Result<Vec<f64>, String> {
      let plan = Plans::new().plan(len, rate, &bands, 1.0);
      let mut out = vec![0.0; bands.len()];
      sums(
        &plan,
        &mut Scratch::default(),
        &samples,
        Measure::Amplitude,
        &[(0, 106)],
        &mut out,
      )?;

      Ok(out)
    };

    let padded = measure(fft_len(106, tail(rate, 1.0)))?;
    let unlimited = measure(fft_len(106, 200_000))?;

    for (got, reference) in padded.iter().zip(&unlimited) {
      assert!((got - reference).abs() <= 1e-3 * reference, "{got} against {reference}");
    }

    Ok(())
  }
}
