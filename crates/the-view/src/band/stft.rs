//! What a reader of one stretch of a recording sees of its frequencies: one channel's short-time power spectrum
//! (Hann windows, a quarter window apart), and each channel's band power over the stretch, measured by the same
//! kernel as every view's band power, so the two never disagree on what a band holds.

use rayon::prelude::*;
use rustfft::num_complex::Complex;

use super::Bands;
use super::kernel::{Plans, Scratch, fft_len, real_forward, sums, tail};
use crate::error::ViewError;

/// The shortest window a spectrogram takes, in samples.
///
/// # Examples
///
/// ```
/// assert!(the_view::MIN_NFFT < the_view::MAX_NFFT);
/// ```
pub const MIN_NFFT: usize = 16;

// A 4096-sample window is eight seconds at 500 Hz: finer frequency steps than any band needs, and a frame's spectrum
// still fits a few pages.
/// The longest window a spectrogram takes, in samples.
///
/// # Examples
///
/// ```
/// assert_eq!(the_view::MAX_NFFT, 4096);
/// ```
pub const MAX_NFFT: usize = 4096;

// Four times the widest screen in pixels: more frames than that are pooled away before anyone sees them.
/// The most frames one spectrogram holds; a longer stretch widens the hop instead.
///
/// # Examples
///
/// ```
/// assert_eq!(the_view::MAX_FRAMES, 16_384);
/// ```
pub const MAX_FRAMES: usize = 16_384;

// Band power of a stretch is one transform per channel and piece at twice its length: about two minutes at 1 kHz keeps
// a 306-channel read well under a second on a laptop's cores.
/// The most rows of one stream a band power read measures.
///
/// # Examples
///
/// ```
/// assert_eq!(the_view::MAX_BAND_ROWS, 131_072);
/// ```
pub const MAX_BAND_ROWS: usize = 131_072;

/// One channel's short-time power spectrum: a power spectral density per frame and frequency bin, in the channel's
/// unit squared per hertz.
///
/// # Examples
///
/// ```
/// // One channel, 2 s of a 50 Hz sine at 500 Hz.
/// let samples: Vec<f32> = (0..1000).map(|n| (std::f32::consts::TAU * 50.0 * n as f32 / 500.0).sin()).collect();
/// let spectrogram = the_view::spectrogram(&samples, 1, 0, 500.0, 250)?;
///
/// assert_eq!((spectrogram.nfft(), spectrogram.hop()), (250, 62));
/// assert_eq!(spectrogram.bin_hz(), 2.0);
///
/// let frame = spectrogram.frame(0).ok_or("one frame at least")?;
/// let peak = (0..frame.len()).max_by(|&a, &b| frame[a].total_cmp(&frame[b])).ok_or("bins")?;
/// assert_eq!(peak, 25, "50 Hz in 2 Hz bins");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrogram {
  /// The window and transform length, in samples.
  nfft: usize,
  /// Samples from one frame's start to the next.
  hop: usize,
  /// The samples' rate, in Hz.
  rate_hz: f64,
  /// Frames held.
  frames: usize,
  /// Power, `frames x bins`, frame-major.
  power: Vec<f64>,
}

impl Spectrogram {
  /// The window and transform length, in samples.
  ///
  /// # Examples
  ///
  /// See [`Spectrogram`].
  #[must_use]
  pub fn nfft(&self) -> usize {
    self.nfft
  }

  /// Samples from one frame's start to the next.
  ///
  /// # Examples
  ///
  /// See [`Spectrogram`].
  #[must_use]
  pub fn hop(&self) -> usize {
    self.hop
  }

  /// Frequency bins per frame, from 0 Hz to the Nyquist frequency: `nfft / 2 + 1`.
  ///
  /// # Examples
  ///
  /// ```
  /// let spectrogram = the_view::spectrogram(&[0.0; 64], 1, 0, 100.0, 32)?;
  /// assert_eq!(spectrogram.bins(), 17);
  /// # Ok::<(), the_view::ViewError>(())
  /// ```
  #[must_use]
  pub fn bins(&self) -> usize {
    self.nfft / 2 + 1
  }

  /// The width of a bin, in Hz.
  ///
  /// # Examples
  ///
  /// See [`Spectrogram`].
  #[must_use]
  #[expect(clippy::cast_precision_loss, reason = "a window of at most MAX_NFFT samples")]
  pub fn bin_hz(&self) -> f64 {
    self.rate_hz / self.nfft as f64
  }

  /// Frames held.
  ///
  /// # Examples
  ///
  /// ```
  /// // 64 samples, windows of 32 a quarter window (8) apart: frames start at 0, 8, ..., 32.
  /// assert_eq!(the_view::spectrogram(&[0.0; 64], 1, 0, 100.0, 32)?.frames(), 5);
  /// # Ok::<(), the_view::ViewError>(())
  /// ```
  #[must_use]
  pub fn frames(&self) -> usize {
    self.frames
  }

  /// The first sample of frame `frame`; its centre is `nfft / 2` samples later.
  ///
  /// # Examples
  ///
  /// ```
  /// let spectrogram = the_view::spectrogram(&[0.0; 64], 1, 0, 100.0, 32)?;
  /// assert_eq!(spectrogram.start(2), 16);
  /// # Ok::<(), the_view::ViewError>(())
  /// ```
  #[must_use]
  pub fn start(&self, frame: usize) -> usize {
    frame * self.hop
  }

  /// Frame `frame`'s power per bin, or `None` past the last frame.
  ///
  /// # Examples
  ///
  /// See [`Spectrogram`].
  #[must_use]
  pub fn frame(&self, frame: usize) -> Option<&[f64]> {
    let bins = self.bins();

    self.power.get(frame * bins..(frame + 1) * bins)
  }

  /// Every frame's power, `frames x bins`, frame-major.
  ///
  /// # Examples
  ///
  /// ```
  /// let spectrogram = the_view::spectrogram(&[0.0; 64], 1, 0, 100.0, 32)?;
  /// assert_eq!(spectrogram.power().len(), 5 * 17);
  /// # Ok::<(), the_view::ViewError>(())
  /// ```
  #[must_use]
  pub fn power(&self) -> &[f64] {
    &self.power
  }
}

/// The short-time power spectrum of channel `channel` of `samples` (`rows x width`, time-major) at `rate_hz`, over
/// Hann windows of `nfft` samples a quarter window apart, each window's mean removed.
///
/// A stretch that would hold more than [`MAX_FRAMES`] frames is read with a wider hop instead, so the frames still
/// cover it end to end. Fewer rows than one window make no frame. A window holding a NaN has NaN power in every bin.
/// Frames are computed in parallel; the result does not depend on the number of threads.
///
/// # Errors
///
/// [`ViewError::Request`] for an `nfft` outside [`MIN_NFFT`]..=[`MAX_NFFT`], a rate that is not finite and positive,
/// a `width` of zero, a `channel` at or past `width`, or `samples` that are not whole rows.
///
/// # Examples
///
/// ```
/// // Two channels: a 50 Hz sine and silence, 1 s at 500 Hz.
/// let samples: Vec<f32> = (0..500)
///   .flat_map(|n| [(std::f32::consts::TAU * 50.0 * n as f32 / 500.0).sin(), 0.0])
///   .collect();
///
/// let quiet = the_view::spectrogram(&samples, 2, 1, 500.0, 100)?;
/// assert!(quiet.power().iter().all(|&power| power == 0.0));
///
/// assert!(the_view::spectrogram(&samples, 2, 2, 500.0, 100).is_err(), "no third channel");
/// # Ok::<(), the_view::ViewError>(())
/// ```
pub fn spectrogram(
  samples: &[f32],
  width: usize,
  channel: usize,
  rate_hz: f64,
  nfft: usize,
) -> Result<Spectrogram, ViewError> {
  check_rows(samples, width, rate_hz)?;

  if channel >= width {
    return Err(ViewError::Request(format!(
      "channel {channel} is not one of the {width} channels"
    )));
  }

  if !(MIN_NFFT..=MAX_NFFT).contains(&nfft) {
    return Err(ViewError::Request(format!(
      "a window of {nfft} samples is outside {MIN_NFFT} to {MAX_NFFT}"
    )));
  }

  let rows = samples.len() / width;
  let mut hop = (nfft / 4).max(1);

  // Frames after the first, at the quarter-window hop; widened until the stretch fits in MAX_FRAMES.
  if rows >= nfft && (rows - nfft) / hop + 1 > MAX_FRAMES {
    hop = (rows - nfft).div_ceil(MAX_FRAMES - 1);
  }

  let frames = if rows < nfft { 0 } else { (rows - nfft) / hop + 1 };
  let bins = nfft / 2 + 1;
  let window = hann(nfft);
  let forward = real_forward(nfft);

  // One-sided density: |X|^2 / (rate * sum w^2), doubled for every bin but DC and Nyquist.
  let norm = 1.0 / (rate_hz * window.iter().map(|w| w * w).sum::<f64>());
  let mut power = vec![0.0; frames * bins];

  power.par_chunks_mut(bins).enumerate().try_for_each_init(
    || {
      (
        vec![0.0; nfft],
        vec![Complex::default(); bins],
        vec![Complex::default(); forward.get_scratch_len()],
      )
    },
    |(input, spectrum, work), (frame, out)| {
      let start = frame * hop;
      let column = (start..start + nfft).map(|row| f64::from(samples[row * width + channel]));

      input.clear();
      input.extend(column);

      #[expect(clippy::cast_precision_loss, reason = "a window of at most MAX_NFFT samples")]
      let mean = input.iter().sum::<f64>() / nfft as f64;

      for (value, w) in input.iter_mut().zip(&window) {
        *value = (*value - mean) * w;
      }

      forward
        .process_with_scratch(input, spectrum, work)
        .map_err(|error| ViewError::Request(format!("the transform refused its buffers: {error}")))?;

      for (bin, (value, x)) in out.iter_mut().zip(spectrum.iter()).enumerate() {
        let once = bin == 0 || (nfft.is_multiple_of(2) && bin == nfft / 2);

        *value = x.norm_sqr() * norm * if once { 1.0 } else { 2.0 };
      }

      Ok::<(), ViewError>(())
    },
  )?;

  Ok(Spectrogram {
    nfft,
    hop,
    rate_hz,
    frames,
    power,
  })
}

/// Each of `channels`' mean of `bands`' measure (the envelope or its square, as `bands` says) over the rows of
/// `pieces`, each piece `rows x width` time-major and recorded without a gap: `channels x bands`, channel-major.
///
/// Each piece is measured whole by the kernel every view's band power uses (its mean removed, band-passed with
/// zero phase, its analytic signal's envelope summed), and the sums are pooled over the pieces' rows, so a stretch
/// cut by a gap is never filtered across it. A channel holding a NaN in any piece is NaN in every band. Channels are
/// measured in parallel; the result does not depend on the number of threads.
///
/// # Errors
///
/// [`ViewError::Request`] for no row, more than [`MAX_BAND_ROWS`] rows, a piece that is not whole rows, a channel at
/// or past `width`, a rate that is not finite and positive, or bands that cannot be measured at it.
///
/// # Examples
///
/// ```
/// use the_view::{Bands, Measure};
///
/// // One channel, 4 s of a 10 Hz sine at 250 Hz, cut in two by a gap.
/// let sine: Vec<f32> = (0..1000).map(|n| (std::f32::consts::TAU * 10.0 * n as f32 / 250.0).sin()).collect();
/// let bands = Bands::classic().measure(Measure::Power);
/// let power = the_view::band_power(&[&sine[..500], &sine[500..]], 1, &[0], 250.0, &bands)?;
///
/// let alpha = power[2];
/// assert!(power.iter().all(|&band| band <= alpha), "alpha (8 to 13 Hz) holds the sine");
/// # Ok::<(), the_view::ViewError>(())
/// ```
pub fn band_power(
  pieces: &[&[f32]],
  width: usize,
  channels: &[usize],
  rate_hz: f64,
  bands: &Bands,
) -> Result<Vec<f64>, ViewError> {
  for piece in pieces {
    check_rows(piece, width, rate_hz)?;
  }

  bands.check(rate_hz).map_err(ViewError::Request)?;

  if let Some(channel) = channels.iter().find(|&&channel| channel >= width) {
    return Err(ViewError::Request(format!(
      "channel {channel} is not one of the {width} channels"
    )));
  }

  let rows: usize = pieces.iter().map(|piece| piece.len() / width).sum();

  if rows == 0 || rows > MAX_BAND_ROWS {
    return Err(ViewError::Request(format!(
      "band power reads 1 to {MAX_BAND_ROWS} rows, not {rows}"
    )));
  }

  // Plans are made here, once per length, and shared by every channel's task.
  let padding = tail(rate_hz, bands.transition_hz());
  let mut planner = Plans::new();
  let plans: Vec<_> = pieces
    .iter()
    .map(|piece| {
      let n = piece.len() / width;

      planner.plan(fft_len(n, padding), rate_hz, bands.bands(), bands.transition_hz())
    })
    .collect();

  let count = bands.bands().len();
  let measure = bands.measure_of();

  #[expect(clippy::cast_precision_loss, reason = "at most MAX_BAND_ROWS rows")]
  let scale = 1.0 / rows as f64;

  let per_channel: Vec<Vec<f64>> = channels
    .par_iter()
    .map_init(
      || (Scratch::default(), Vec::new(), vec![0.0; count]),
      |(scratch, column, out), &channel| {
        let mut total = vec![0.0; count];

        for (piece, plan) in pieces.iter().zip(&plans) {
          let n = piece.len() / width;

          if n == 0 {
            continue;
          }

          column.clear();
          column.extend(piece.iter().skip(channel).step_by(width).map(|&value| f64::from(value)));

          sums(plan, scratch, column, None, measure, &[(0, n)], out).map_err(ViewError::Request)?;

          for (sum, value) in total.iter_mut().zip(out.iter()) {
            *sum += value;
          }
        }

        Ok::<_, ViewError>(total.into_iter().map(|sum| sum * scale).collect())
      },
    )
    .collect::<Result<_, _>>()?;

  Ok(per_channel.into_iter().flatten().collect())
}

/// Refuses a rate that is not finite and positive, a `width` of zero, or `samples` that are not whole rows.
fn check_rows(samples: &[f32], width: usize, rate_hz: f64) -> Result<(), ViewError> {
  if !(rate_hz.is_finite() && rate_hz > 0.0) {
    return Err(ViewError::Request(format!(
      "a rate of {rate_hz} Hz is not finite and positive"
    )));
  }

  if width == 0 || !samples.len().is_multiple_of(width) {
    return Err(ViewError::Request(format!(
      "{} samples are not whole rows of {width} channels",
      samples.len()
    )));
  }

  Ok(())
}

/// A periodic Hann window of `n` samples: zero at its first sample, one at its centre.
#[expect(clippy::cast_precision_loss, reason = "a window of at most MAX_NFFT samples")]
fn hann(n: usize) -> Vec<f64> {
  (0..n)
    .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `n` samples of white noise, uniform in [-1, 1), from a fixed xorshift seed.
  fn noise(n: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;

    (0..n)
      .map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        #[expect(clippy::cast_precision_loss, reason = "the top 24 bits, exact in f32")]
        let unit = (state >> 40) as f32 / (1_u64 << 24) as f32;

        2.0 * unit - 1.0
      })
      .collect()
  }

  #[test]
  fn a_sines_power_peaks_within_one_bin_of_its_frequency() -> Result<(), ViewError> {
    let rate = 1000.0;

    for hz in [7.3_f32, 40.0, 123.4, 311.9] {
      let samples: Vec<f32> = (0..4000_u16)
        .map(|n| (std::f32::consts::TAU * hz * f32::from(n) / 1000.0).sin())
        .collect();
      let spectrogram = spectrogram(&samples, 1, 0, rate, 256)?;

      for frame in 0..spectrogram.frames() {
        let power = spectrogram.frame(frame).unwrap_or_default();
        let peak = (0..power.len())
          .max_by(|&a, &b| power[a].total_cmp(&power[b]))
          .unwrap_or_default();

        #[expect(clippy::cast_precision_loss, reason = "a bin index")]
        let off = (peak as f64 - f64::from(hz) / spectrogram.bin_hz()).abs();

        assert!(off <= 1.0, "{hz} Hz peaks at bin {peak}, {off} bins away");
      }
    }

    Ok(())
  }

  #[test]
  fn white_noise_is_flat_at_its_variance_over_half_the_rate() -> Result<(), ViewError> {
    let rate = 500.0;
    let spectrogram = spectrogram(&noise(200_000), 1, 0, rate, 64)?;
    let bins = spectrogram.bins();

    #[expect(clippy::cast_precision_loss, reason = "a frame count")]
    let frames = spectrogram.frames() as f64;
    let mean: Vec<f64> = (0..bins)
      .map(|bin| spectrogram.power().iter().skip(bin).step_by(bins).sum::<f64>() / frames)
      .collect();

    // Uniform on [-1, 1) has variance 1/3, spread over 0 to rate / 2 one-sided. The first bins sit beside the removed
    // mean and the last is the Nyquist bin, counted once: both are left out.
    let expected = 2.0 / 3.0 / rate;

    for (bin, &power) in mean.iter().enumerate().take(bins - 1).skip(2) {
      assert!(
        (power / expected - 1.0).abs() < 0.1,
        "bin {bin}: {power} against {expected}"
      );
    }

    Ok(())
  }

  #[test]
  fn a_long_stretch_widens_the_hop_and_still_covers_its_end() -> Result<(), ViewError> {
    let rows = MAX_FRAMES * 64 + 1000;
    let spectrogram = spectrogram(&vec![0.0; rows], 1, 0, 1000.0, 64)?;
    let last = spectrogram.start(spectrogram.frames() - 1) + 64;

    assert!(spectrogram.frames() <= MAX_FRAMES && spectrogram.hop() > 16);
    assert!(
      rows - last < spectrogram.hop(),
      "the last frame ends within a hop of the stretch's end"
    );

    Ok(())
  }

  #[test]
  fn refusals_name_what_is_wrong() {
    assert!(spectrogram(&[0.0; 10], 2, 0, 0.0, 16).is_err(), "no rate");
    assert!(spectrogram(&[0.0; 10], 3, 0, 100.0, 16).is_err(), "not whole rows");
    assert!(
      spectrogram(&[0.0; 10], 1, 0, 100.0, MAX_NFFT + 1).is_err(),
      "window too long"
    );
    assert!(band_power(&[], 1, &[0], 100.0, &Bands::classic()).is_err(), "no rows");
    assert!(
      band_power(&[&[0.0; 100]], 1, &[0], 60.0, &Bands::classic()).is_err(),
      "gamma past Nyquist"
    );
    assert!(
      band_power(&[&[0.0; 100]], 1, &[1], 100.0, &Bands::classic()).is_err(),
      "no channel 1"
    );
  }

  #[test]
  fn a_nan_spoils_only_its_own_channel() -> Result<(), ViewError> {
    let mut samples: Vec<f32> = noise(2 * 2000);
    samples[2 * 700 + 1] = f32::NAN;
    let power = band_power(&[&samples], 2, &[0, 1], 250.0, &Bands::classic())?;

    assert!(power[..5].iter().all(|value| value.is_finite()));
    assert!(power[5..].iter().all(|value| value.is_nan()));

    Ok(())
  }
}
