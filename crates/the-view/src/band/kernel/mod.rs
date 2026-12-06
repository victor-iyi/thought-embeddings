//! The band power of one channel of one run of valid rows: its mean removed, a zero-phase band-pass in the frequency
//! domain, the analytic signal (Hilbert), and its envelope summed over each segment's rows.
//!
//! A run is zero-padded past the filter's tail, so the band-pass, a circular convolution here, does not wrap the run's
//! end onto its start. Its mean is removed first, so the step from its level to the padding's zeros makes no power.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::{Band, Measure};

// A raised-cosine edge of width `w` Hz has an impulse response that decays as 1/t^3. With four periods of 1/w seconds
// past a run, even a run of a hundred rows keeps its mean envelope within 1e-3 of a filter padded without limit (the
// test below holds it to that); two periods would allow several times more.
/// How many edge periods (`1 / transition` seconds) of padding follow a run.
const TAIL_PERIODS: f64 = 4.0;

/// Distinct lengths the shared real planner keeps plans for before it starts afresh.
const MAX_SHARED_LENGTHS: usize = 64;

/// The real-to-complex planner every band and spectrogram transform shares, and the lengths it holds plans for.
static SHARED_REAL: LazyLock<Mutex<(RealFftPlanner<f64>, HashSet<usize>)>> =
  LazyLock::new(|| Mutex::new((RealFftPlanner::new(), HashSet::new())));

/// The forward real transform of `len` samples, planned once per process while at most [`MAX_SHARED_LENGTHS`]
/// lengths are held.
pub(crate) fn real_forward(len: usize) -> Arc<dyn RealToComplex<f64>> {
  // A plan is a table of twiddles: the lock is held for a lookup, or once per length for the planning.
  let mut shared = SHARED_REAL.lock().unwrap_or_else(PoisonError::into_inner);
  let (planner, lengths) = &mut *shared;

  if lengths.insert(len) && lengths.len() > MAX_SHARED_LENGTHS {
    *planner = RealFftPlanner::new();
    lengths.clear();
    lengths.insert(len);
  }

  planner.plan_fft_forward(len)
}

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
  /// Complex plans.
  complex: FftPlanner<f64>,
  /// What each length needs.
  made: HashMap<usize, Arc<Plan>>,
}

impl Plans {
  /// No plan yet.
  pub(crate) fn new() -> Self {
    Self {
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
      forward: real_forward(len),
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
/// written to `out` as `segments x bands`, segment-major. The run's mean is removed first: `mean`, for a block cut
/// from a longer run, or else the mean of `samples`.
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
  mean: Option<f64>,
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

  let mean = match mean {
    Some(mean) => mean,
    None if n == 0 => 0.0,
    None => samples.iter().sum::<f64>() / n as f64,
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
mod tests;
