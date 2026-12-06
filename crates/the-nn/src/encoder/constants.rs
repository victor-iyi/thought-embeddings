//! The tables a model uploads once per device and shape, not once per forward: token positions, rotary frequencies
//! and the element steps of a device dropout mask.
//!
//! Each table is a function of its key alone, and the held one is the very upload a build per use makes, so holding
//! changes no bit of a forward; it only changes how often the host values cross to the device.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use burn::tensor::{DType, Device, FloatDType, Int, Tensor, TensorData};

use crate::blocks::frequency_table;
use crate::dropout::step_limbs;

use super::usize_f64;

// Far above the shapes one model meets (a ladder of tile shapes in a few dtypes on two device twins). Nothing is
// evicted, so which tables are held never depends on the order the shapes arrive in.
/// The tables one holder keeps at once; past it a table is built for each use and not kept.
pub const MAX_HELD: usize = 512;

/// Where a table lives: the device and whether it is the autodiff twin, which Burn's device equality ignores.
#[derive(Clone, Debug, PartialEq)]
struct Place {
  /// The device.
  device: Device,
  /// Whether tensors made there record a graph.
  autodiff: bool,
}

impl Place {
  /// The place of tensors made on `device`.
  fn of(device: &Device) -> Self {
    Self {
      device: device.clone(),
      autodiff: device.is_autodiff(),
    }
  }
}

/// The key of a positions table: its place, its count, the bits of its step and its dtype.
type PositionKey = (Place, usize, u64, FloatDType);

/// The key of a frequencies table: its place, the head width and the positions' dtype.
type FrequencyKey = (Place, usize, DType);

/// The key of an element-step pair: its place, the count of indices and the multiple each index is scaled by.
type StepKey = (Place, usize, usize);

/// The tables held, by kind; each list is short and found by scan, since a device has no hash.
#[derive(Debug, Default)]
struct Tables {
  /// `[count]` positions `index * step`.
  positions: Vec<(PositionKey, Tensor<1>)>,
  /// `[head / 2]` rotary frequencies.
  frequencies: Vec<(FrequencyKey, Tensor<1>)>,
  /// The high and low 16-bit limbs of `index * multiple * ELEMENT_STEP`, each `[count]`.
  steps: Vec<(StepKey, [Tensor<1, Int>; 2])>,
}

impl Tables {
  /// The tables held, a pair of limbs counted as one.
  fn len(&self) -> usize {
    self.positions.len() + self.frequencies.len() + self.steps.len()
  }
}

/// What the clones of one holder share.
struct Shared {
  /// Whether tables are kept, or built at each use.
  hold: bool,
  /// The tables kept.
  tables: Mutex<Tables>,
  /// The tensors uploaded through this holder.
  uploads: AtomicU64,
}

/// Tables a model uploads once per device and shape: positions, rotary frequencies, dropout element steps.
///
/// A clone shares the tables (an `Arc` inside), so the clones of a model share them; a model on another device, or
/// its autodiff twin, builds its own, since the key holds the device. The tables live as long as the model.
///
/// # Examples
///
/// ```
/// use the_nn::encoder::{Constants, MAX_HELD};
///
/// let constants = Constants::new();
/// let shared = constants.clone();
///
/// assert_eq!((shared.uploads(), shared.held()), (0, 0));
/// assert!(MAX_HELD > 0);
/// ```
#[derive(Clone)]
pub struct Constants {
  /// The tables and the upload count, shared by every clone.
  shared: Arc<Shared>,
}

impl Constants {
  /// A holder that keeps each table it builds, up to [`MAX_HELD`].
  #[must_use]
  pub fn new() -> Self {
    Self::with_hold(true)
  }

  /// A holder that builds every table at each use, as a model without one did, and counts the uploads.
  #[must_use]
  pub fn unheld() -> Self {
    Self::with_hold(false)
  }

  /// The tensors uploaded through this holder so far: a positions or frequencies table is one, a step pair two.
  #[must_use]
  pub fn uploads(&self) -> u64 {
    self.shared.uploads.load(Ordering::Relaxed)
  }

  /// The tables held now, a step pair counted as one; at most [`MAX_HELD`].
  #[must_use]
  pub fn held(&self) -> usize {
    self.lock().len()
  }

  /// `[count]`: the positions `index * step` in `dtype` on `device`.
  pub(crate) fn positions(&self, count: usize, step: f64, dtype: FloatDType, device: &Device) -> Tensor<1> {
    let key = (Place::of(device), count, step.to_bits(), dtype);

    self.table(
      |tables| &mut tables.positions,
      key,
      1,
      || position_table(count, step, dtype, device),
    )
  }

  /// `[head / 2]`: the rotary frequencies of a head of width `head`, in `dtype` on `device`.
  pub(crate) fn frequencies(&self, head: usize, dtype: DType, device: &Device) -> Tensor<1> {
    let key = (Place::of(device), head, dtype);

    self.table(
      |tables| &mut tables.frequencies,
      key,
      1,
      || frequency_table(head, dtype, device),
    )
  }

  /// The high and low limbs, each `[count]`, of `index * multiple * ELEMENT_STEP` on `device`.
  pub(crate) fn steps(&self, count: usize, multiple: usize, device: &Device) -> [Tensor<1, Int>; 2] {
    let key = (Place::of(device), count, multiple);

    self.table(
      |tables| &mut tables.steps,
      key,
      2,
      || step_limbs(count, multiple, device),
    )
  }

  /// A holder that keeps tables when `hold` is set.
  fn with_hold(hold: bool) -> Self {
    Self {
      shared: Arc::new(Shared {
        hold,
        tables: Mutex::new(Tables::default()),
        uploads: AtomicU64::new(0),
      }),
    }
  }

  /// The tables, whatever a panicking holder left: each entry is pushed whole, so none is ever half written.
  fn lock(&self) -> std::sync::MutexGuard<'_, Tables> {
    self.shared.tables.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// The table of `key` in the list `kind` picks: the one held, or `build`'s, held while there is room.
  ///
  /// The lock is held only while one small table is built and uploaded, so two forwards that meet a new key at once
  /// upload it once; no device read happens under it.
  fn table<K: PartialEq, T: Clone>(
    &self,
    kind: fn(&mut Tables) -> &mut Vec<(K, T)>,
    key: K,
    uploads: u64,
    build: impl FnOnce() -> T,
  ) -> T {
    if !self.shared.hold {
      self.shared.uploads.fetch_add(uploads, Ordering::Relaxed);

      return build();
    }

    let mut tables = self.lock();

    if let Some((_, table)) = kind(&mut tables).iter().find(|(held, _)| *held == key) {
      return table.clone();
    }

    let table = build();
    self.shared.uploads.fetch_add(uploads, Ordering::Relaxed);

    if tables.len() < MAX_HELD {
      kind(&mut tables).push((key, table.clone()));
    }

    table
  }
}

impl Default for Constants {
  fn default() -> Self {
    Self::new()
  }
}

impl fmt::Debug for Constants {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter
      .debug_struct("Constants")
      .field("hold", &self.shared.hold)
      .field("held", &self.held())
      .field("uploads", &self.uploads())
      .finish()
  }
}

/// `[count]`: position `index * step` for each index, made on the host in f64 and uploaded in `dtype`.
pub(super) fn position_table(count: usize, step: f64, dtype: FloatDType, device: &Device) -> Tensor<1> {
  let values: Vec<f64> = (0..count).map(|index| usize_f64(index) * step).collect();

  Tensor::<1>::from_data(TensorData::new(values, [count]), (device, DType::from(dtype)))
}
