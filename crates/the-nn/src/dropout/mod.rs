//! Dropout masks that are a function of the seed, the update, the site, the row and the element, and of nothing else.
//!
//! Element `e` of row `r` at site `s` is kept when
//!
//! ```text
//! lowbias32(key_r + e * 0x9E3779B9) >= round(rate * 2^32)
//! key_r = draw(seed_s, DROPOUT, update * 2^32 + r)   truncated to 32 bits
//! seed_s = draw(seed, DROPOUT_SITE, s)
//! ```
//!
//! and a kept element is scaled by `1 / (1 - rate)`. The row is a window's epoch row or a reading's unit row, and `e`
//! counts elements inside that row's own slice of the tensor (token index times width plus feature). So a mask does
//! not depend on the tile a window landed in, the chunk of a cached-gradient pass, the device or the slot, and there
//! is no generator state to save: a checkpoint's update index is enough to draw the same masks again.
//!
//! The same bits come from two sources: [`host_mask`], which a feed worker runs in parallel and uploads as bytes, and
//! [`device_mask`], which builds them from the rows' ids with integer tensor operations. A test holds them equal.

mod device;
mod host;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Module;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use the_compute::counter::{draw, stream};

use crate::encoder::Constants;
use crate::error::NnError;

pub use device::device_mask;
pub(crate) use device::step_limbs;
pub use host::host_mask;

/// The errors of the `dropout` module.
///
/// # Examples
///
/// ```
/// use the_nn::dropout::DropoutError;
///
/// let error = DropoutError::Rate { rate: 1.5 };
///
/// assert_eq!(error.to_string(), "dropout rate 1.5 must be at least 0 and below 1");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum DropoutError {
  /// A rate no mask can be drawn at.
  #[error("dropout rate {rate} must be at least 0 and below 1")]
  Rate {
    /// The rate asked for.
    rate: f64,
  },

  /// Mask bytes that are not one per element of the rows.
  #[error("{bytes} mask bytes were given, but {rows} rows of {per_row} elements need one byte per element")]
  Bytes {
    /// Bytes given.
    bytes: usize,
    /// Rows of the mask.
    rows: usize,
    /// Elements per row.
    per_row: usize,
  },
}

/// Whether a forward pass trains (dropout on) or evaluates (dropout off).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
  /// Dropout masks are drawn and applied.
  Train,
  /// Every element is kept and nothing is scaled.
  Evaluate,
}

/// Which rows of a step a mask is for: one tile of windows, or the readings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
  /// Tile `index` of the step's temporal stage; its rows are window epoch rows.
  Tile(usize),
  /// The step's readings; their rows are unit rows.
  Readings,
}

/// Where a forward pass gets its dropout masks.
#[derive(Clone, Debug)]
pub enum MaskSource {
  /// Masks the feed built on the host and uploaded with the batch.
  Host(HostMasks),
  /// Masks built on the device from the rows' ids.
  Device,
}

/// Mask tensors made on the host, one per (group, site), each `[rows, elements per row]`, and how often a site found
/// none it could use.
#[derive(Clone, Debug, Default)]
pub struct HostMasks {
  /// The masks, by group and site.
  masks: BTreeMap<(Group, u32), Tensor<2, Bool>>,
  /// Sites that built their mask on the device instead: shared by the clones a step's forward pass reads.
  fallbacks: Arc<AtomicU64>,
}

impl HostMasks {
  /// No masks yet.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Adds the mask of `site` for `group`, replacing one already there.
  pub fn insert(&mut self, group: Group, site: u32, mask: Tensor<2, Bool>) {
    self.masks.insert((group, site), mask);
  }

  /// Uploads `bytes` (one per element, 1 to keep and 0 to drop, as [`host_mask`] writes them) as the mask of
  /// `site` for `group`: `rows` rows of `per_row` elements.
  ///
  /// # Errors
  ///
  /// [`DropoutError::Bytes`] when `bytes` is not `rows * per_row` long.
  pub fn upload(
    &mut self,
    group: Group,
    site: u32,
    bytes: Vec<u8>,
    [rows, per_row]: [usize; 2],
    device: &Device,
  ) -> Result<(), NnError> {
    if Some(bytes.len()) != rows.checked_mul(per_row) {
      return Err(
        DropoutError::Bytes {
          bytes: bytes.len(),
          rows,
          per_row,
        }
        .into(),
      );
    }

    let data = TensorData::from_bytes_vec(
      bytes,
      [rows, per_row],
      burn::tensor::DType::Bool(burn::tensor::BoolStore::U8),
    );
    self.insert(group, site, Tensor::from_data(data, device));

    Ok(())
  }

  /// The mask of `site` for `group`, if the feed made one.
  #[must_use]
  pub fn get(&self, group: Group, site: u32) -> Option<&Tensor<2, Bool>> {
    self.masks.get(&(group, site))
  }

  /// How many times a dropout site found no mask of its group and shape here and built it on the device: the same
  /// bits, at the device's cost. A feed that makes every mask leaves this at 0; the lifecycle reports it.
  #[must_use]
  pub fn fallbacks(&self) -> u64 {
    self.fallbacks.load(Ordering::Relaxed)
  }

  /// The number of masks held.
  #[must_use]
  pub fn len(&self) -> usize {
    self.masks.len()
  }

  /// Whether no mask is held.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.masks.is_empty()
  }
}

/// What a dropout site needs to know about the forward pass it is in.
#[derive(Clone, Copy, Debug)]
pub struct DropCx<'a> {
  /// Train or evaluate.
  pub mode: Mode,
  /// The run's seed.
  pub seed: u64,
  /// The update index of the step.
  pub update: u64,
  /// The ids of the rows the activations hold, `[rows]`: window epoch rows or reading unit rows.
  pub keys: &'a Tensor<1, Int>,
  /// Where the masks come from.
  pub source: &'a MaskSource,
  /// Which rows of the step these are, to find a host mask.
  pub group: Group,
}

/// Dropout whose mask is a pure function of (seed, update, site, row, element).
#[derive(Module, Debug)]
pub struct HashDropout {
  /// The site: one number per place in the model that drops, so two sites never share a mask.
  pub site: u32,
  /// The probability of dropping an element.
  pub rate: f64,
}

impl HashDropout {
  /// Dropout at `site` with probability `rate`.
  ///
  /// # Errors
  ///
  /// [`DropoutError::Rate`] when `rate` is not at least 0 and below 1.
  pub fn new(site: u32, rate: f64) -> Result<Self, NnError> {
    if !(0.0..1.0).contains(&rate) {
      return Err(DropoutError::Rate { rate }.into());
    }

    Ok(Self { site, rate })
  }

  /// `x` with dropped elements zeroed and kept ones scaled by `1 / (1 - rate)`; `x` itself when evaluating.
  ///
  /// The first axis of `x` is the rows of `cx.keys`; every other axis is the row's slice, so element `e` of a row
  /// is its row-major index there. A host mask the feed did not make, or made for another shape, is built on the
  /// device instead: the two give the same bits, and [`HostMasks::fallbacks`] counts it.
  #[must_use]
  pub fn forward<const D: usize>(&self, x: Tensor<D>, cx: &DropCx<'_>) -> Tensor<D> {
    self.forward_held(x, cx, &Constants::unheld())
  }

  /// [`forward`](Self::forward) with the element steps of a device mask held by `constants`.
  pub(crate) fn forward_held<const D: usize>(&self, x: Tensor<D>, cx: &DropCx<'_>, constants: &Constants) -> Tensor<D> {
    if cx.mode == Mode::Evaluate || self.rate == 0.0 {
      return x;
    }

    let dims = x.dims();
    let rows = dims[0];
    let width = if D > 1 { dims[D - 1] } else { 1 };
    let per_row: usize = dims[1..].iter().product();
    let host = match cx.source {
      MaskSource::Host(masks) => {
        let found = masks
          .get(cx.group, self.site)
          .filter(|mask| mask.dims() == [rows, per_row])
          .cloned();

        if found.is_none() {
          masks.fallbacks.fetch_add(1, Ordering::Relaxed);
        }

        found
      }
      MaskSource::Device => None,
    };
    let keep = host.unwrap_or_else(|| {
      device::held_mask(
        constants,
        cx.seed,
        self.site,
        cx.update,
        cx.keys,
        [per_row / width.max(1), width],
        self.rate,
      )
      .reshape([rows, per_row])
    });

    x.mask_fill(keep.reshape(dims).bool_not(), 0.0)
      .mul_scalar(scale(self.rate))
  }
}

// Drawn rather than mixed in with XOR: `seed ^ site` gives run 0 at site 1 the masks of run 1 at site 0, so repeats
// with neighbouring seeds would share their dropout noise.
/// The seed of `site` under the run's `seed`: `draw(seed, DROPOUT_SITE, site)`.
#[must_use]
pub const fn site_seed(seed: u64, site: u32) -> u64 {
  draw(seed, stream::DROPOUT_SITE, site as u64)
}

/// The 32-bit key of row `row` at `site`: the low half of `draw(site_seed(seed, site), DROPOUT, update * 2^32 + row)`.
#[must_use]
pub const fn row_key(seed: u64, site: u32, update: u64, row: u32) -> u32 {
  let index = update.wrapping_mul(1 << 32).wrapping_add(row as u64);

  #[expect(
    clippy::cast_possible_truncation,
    reason = "the key is the draw's low 32 bits by definition"
  )]
  let key = draw(site_seed(seed, site), stream::DROPOUT, index) as u32;

  key
}

/// The odd constant element indices are multiplied by before the mix: 2^32 over the golden ratio.
pub const ELEMENT_STEP: u32 = 0x9E37_79B9;

/// The keep threshold of `rate`: `round(rate * 2^32)`; a mixed value at or above it is kept.
#[must_use]
pub fn threshold(rate: f64) -> u64 {
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a rate in [0, 1) scales to [0, 2^32], which a u64 holds exactly"
  )]
  let threshold = (rate.clamp(0.0, 1.0) * 4_294_967_296.0).round() as u64;

  threshold
}

/// The factor a kept element is scaled by, `1 / (1 - rate)`.
#[must_use]
pub fn scale(rate: f64) -> f64 {
  1.0 / (1.0 - rate)
}

/// Row ids as an integer tensor on `device`, each `u32` kept bit for bit in the device's integer type.
///
/// An id at or above 2^31 (the padding id `u32::MAX` among them) reads as negative in a 32-bit signed integer; the
/// device mask takes its low 16 bits and its next 16 bits apart, so it reads the same id either way.
#[must_use]
pub fn upload_keys(rows: &[u32], device: &Device) -> Tensor<1, Int> {
  #[expect(
    clippy::cast_possible_wrap,
    reason = "the ids keep their bits; the device mask reads them as unsigned"
  )]
  let ids: Vec<i32> = rows.iter().map(|row| *row as i32).collect();

  Tensor::from_data(TensorData::new(ids, [rows.len()]), device)
}

#[cfg(test)]
mod tests;
