//! Tests of the band power kernel: transform lengths, the gain, a sine's amplitude, and the padded tail.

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

  sums(
    &plan,
    &mut Scratch::default(),
    samples,
    None,
    measure,
    segments,
    &mut out,
  )?;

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
      None,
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
