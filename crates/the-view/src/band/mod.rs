//! Band power: for every epoch of a [`Frame`](crate::Frame), each channel's mean envelope in each frequency band.
//!
//! Each run of valid rows is band-passed in the frequency domain (zero-phase, raised-cosine edges), whole or, when
//! longer than a block, in blocks that overlap by the filter's tail; turned into its analytic signal (Hilbert); and its
//! envelope averaged over each epoch's rows. Envelopes are never stored: only the per-epoch
//! values are, one artifact per (frame without its fold, [`Bands`]).
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`BAND_VALUES`] | `(epochs, channels, bands)` f32 | each epoch's mean envelope (or its square) per channel and band |
//! | [`BAND_ROWS`] | `(epochs,)` u32 | each epoch's row of the epochs table: the frame's epochs, rising |
//! | [`BAND_REPORT`] | JSON | the [`BandReport`]: bands, channels, rate, and epochs left NaN |

mod blocks;
mod build;
mod kernel;
mod stft;

use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use the_ir::IrError;
use the_store::{Closed, Key, Npy, NpyTable, Outcome};

use crate::error::ViewError;
use crate::json::read_json;
use crate::table::{flat, open_flat};

pub use stft::{MAX_BAND_ROWS, MAX_FRAMES, MAX_NFFT, MIN_NFFT, Spectrogram, band_power, spectrogram};

/// The band power values' file name.
pub const BAND_VALUES: &str = "values.npy";

/// The band power rows' file name.
pub const BAND_ROWS: &str = "rows.npy";

/// The band power report's file name.
pub const BAND_REPORT: &str = "bands.json";

// Closures hash no source code, so a change to what band power computes for the same frame and bands must bump this;
// the kernel's tests and the NumPy comparison pin it.
/// The band power producer's version.
pub const BAND_POWER_VERSION: u32 = 2;

/// One frequency band, in Hz.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Band {
  /// A name for it, such as `alpha`.
  pub name: String,
  /// Its lowest frequency, in Hz.
  pub low_hz: f64,
  /// Its highest frequency, in Hz.
  pub high_hz: f64,
}

impl Band {
  /// The band `name` from `low_hz` to `high_hz`.
  #[must_use]
  pub fn new(name: impl Into<String>, low_hz: f64, high_hz: f64) -> Self {
    Self {
      name: name.into(),
      low_hz,
      high_hz,
    }
  }
}

/// What is averaged over an epoch's rows: the envelope (amplitude) or its square (power).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
  /// The analytic signal's magnitude.
  Amplitude,
  /// Its square.
  Power,
}

/// Which bands to measure, how, and how sharply each band's edges fall.
///
/// # Examples
///
/// ```
/// use the_view::{Band, Bands, Measure};
///
/// let classic = Bands::classic();
/// assert_eq!(classic.bands().len(), 5);
///
/// let custom = Bands::new(vec![Band::new("alpha", 8.0, 13.0)]).measure(Measure::Power).transition(0.5);
/// assert_eq!((custom.measure_of(), custom.transition_hz()), (Measure::Power, 0.5));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bands {
  /// The bands, in output order.
  #[serde(rename = "bands")]
  list: Vec<Band>,
  /// What is averaged.
  measure: Measure,
  /// How far outside each edge the gain falls to zero, in Hz.
  transition_hz: f64,
}

impl Bands {
  // One hertz is a gentle edge at every rate a neural stream is recorded at, and narrow beside the bands below.
  /// The default transition, in Hz.
  pub const TRANSITION_HZ: f64 = 1.0;

  /// `bands`, measured as amplitude, with edges falling over [`TRANSITION_HZ`](Self::TRANSITION_HZ).
  #[must_use]
  pub fn new(bands: Vec<Band>) -> Self {
    Self {
      list: bands,
      measure: Measure::Amplitude,
      transition_hz: Self::TRANSITION_HZ,
    }
  }

  /// The classic EEG bands: delta 1 to 4 Hz, theta 4 to 8, alpha 8 to 13, beta 13 to 30, gamma 30 to 45.
  #[must_use]
  pub fn classic() -> Self {
    Self::new(vec![
      Band::new("delta", 1.0, 4.0),
      Band::new("theta", 4.0, 8.0),
      Band::new("alpha", 8.0, 13.0),
      Band::new("beta", 13.0, 30.0),
      Band::new("gamma", 30.0, 45.0),
    ])
  }

  /// The same bands, measured as `measure`.
  #[must_use]
  pub fn measure(mut self, measure: Measure) -> Self {
    self.measure = measure;

    self
  }

  /// The same bands, their edges falling over `hz`, which must be positive.
  #[must_use]
  pub fn transition(mut self, hz: f64) -> Self {
    self.transition_hz = hz;

    self
  }

  /// The bands, in output order.
  #[must_use]
  pub fn bands(&self) -> &[Band] {
    &self.list
  }

  /// What is averaged.
  #[must_use]
  pub fn measure_of(&self) -> Measure {
    self.measure
  }

  /// How far outside each edge the gain falls to zero, in Hz.
  #[must_use]
  pub fn transition_hz(&self) -> f64 {
    self.transition_hz
  }

  /// Refuses bands that cannot be measured at `rate_hz`.
  ///
  /// # Errors
  ///
  /// A message for no band, a band that is not `0 <= low < high <= rate / 2`, or a transition that is not finite and
  /// positive.
  pub(crate) fn check(&self, rate_hz: f64) -> Result<(), String> {
    let nyquist = rate_hz / 2.0;

    if self.list.is_empty() {
      return Err("no band to measure".into());
    }

    // A sharp edge rings over the whole span: its filter has no tail the padding could hold.
    if !(self.transition_hz.is_finite() && self.transition_hz > 0.0) {
      return Err(format!(
        "transition {} Hz is not a finite, positive width",
        self.transition_hz
      ));
    }

    match self
      .list
      .iter()
      .find(|band| !(band.low_hz >= 0.0 && band.low_hz < band.high_hz && band.high_hz <= nyquist))
    {
      Some(band) => Err(format!(
        "band {} ({} to {} Hz) is not inside 0 to {nyquist} Hz, the frame's Nyquist frequency",
        band.name, band.low_hz, band.high_hz
      )),
      None => Ok(()),
    }
  }
}

/// What band power holds besides its values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandReport {
  /// The bands and how they were measured.
  pub bands: Bands,
  /// The channels, in order.
  pub channels: Vec<String>,
  /// The rate the frame reads at, in Hz.
  pub rate_hz: f64,
  /// Epochs measured.
  pub epochs: u64,
  /// Epochs left NaN on every channel: a row with a gap, or no row at all.
  pub missing: u64,
}

/// A frame's band power, read from its artifact: one value per (epoch, channel, band).
///
/// A value is NaN for an epoch with a gap in any row (the band-pass would spread it), for one with no row, and for a
/// channel marked bad in its recording.
#[derive(Debug, Clone)]
pub struct BandPower {
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// What it holds besides its values.
  report: BandReport,
  /// The epochs measured, rising, mapped.
  rows: Arc<NpyTable<u32, 1>>,
  /// The values, mapped.
  values: Arc<Npy>,
}

impl BandPower {
  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// What it holds besides its values.
  #[must_use]
  pub fn report(&self) -> &BandReport {
    &self.report
  }

  /// The epochs measured, as rows of the epochs table, rising: the frame's epochs.
  #[must_use]
  pub fn rows(&self) -> &[u32] {
    flat(&self.rows)
  }

  /// Values per epoch: channels times bands.
  #[must_use]
  pub fn width(&self) -> usize {
    self.report.channels.len() * self.report.bands.list.len()
  }

  /// Every value, `epochs x channels x bands` row-major.
  #[must_use]
  pub fn values(&self) -> &[f32] {
    // Checked when the artifact was opened.
    self.values.as_slice::<f32>().unwrap_or(&[])
  }

  /// Epoch `row`'s values, `channels x bands`; `None` for an epoch the frame does not hold.
  #[must_use]
  pub fn of(&self, row: u32) -> Option<&[f32]> {
    let at = self.rows().binary_search(&row).ok()?;
    let width = self.width();

    self.values().get(at * width..(at + 1) * width)
  }

  /// The values of epochs `rows`, in that order, into `out` (`rows x channels x bands`): what a batch is given beside
  /// its samples. `out` keeps its buffer.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] naming the first row the frame does not hold; `out` is then empty.
  pub fn gather(&self, rows: &[u32], out: &mut Vec<f32>) -> Result<(), ViewError> {
    out.clear();
    out.reserve(rows.len() * self.width());

    for &row in rows {
      let Some(values) = self.of(row) else {
        out.clear();

        return Err(ViewError::Request(format!(
          "epoch row {row} is not in the band power's frame"
        )));
      };

      out.extend_from_slice(values);
    }

    Ok(())
  }

  /// Reads a built artifact and checks that its tables agree with its report.
  fn open(dir: &Path, key: Key, outcome: Outcome) -> Result<Self, ViewError> {
    let report: BandReport = read_json(dir, BAND_REPORT)?;
    let rows = open_flat::<u32>(dir, BAND_ROWS)?;
    let values = Npy::open(dir.join(BAND_VALUES))?;
    let width = report.channels.len() * report.bands.list.len();

    if values.as_slice::<f32>()?.len() != flat(&rows).len() * width {
      return Err(ViewError::Ir(IrError::invalid(
        dir,
        format!(
          "{BAND_VALUES} does not hold {} epochs of {width} values",
          flat(&rows).len()
        ),
      )));
    }

    Ok(Self {
      key,
      outcome,
      report,
      rows: Arc::new(rows),
      values: Arc::new(values),
    })
  }
}
