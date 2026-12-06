//! The dropout masks of a step, made on the host and uploaded, against made on the device.
//!
//! The size is the temporal sites of one step of the default recipe: the tokens of a step's windows, as wide as the
//! temporal stack, at each of its four sites. The two sources give the same bits, which the suite checks before it
//! times either. When the device is the faster of the two on this machine, the suite prints the line to set.

use std::cell::RefCell;
use std::time::Instant;

use rayon::prelude::*;
use the::compute::Compute;
use the::compute::burn::tensor::{Bool, Tensor};
use the::nn::dropout::{Group, HostMasks, device_mask, host_mask, upload_keys};

use super::device::sync;
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The seed and the update the masks are drawn at.
const SEED: u64 = 11;

/// The dropout rate of every site.
const RATE: f64 = 0.1;

/// What one step's masks are made of.
#[derive(Clone, Copy, Debug)]
struct Masks {
  /// Windows (rows of every mask).
  rows: usize,
  /// Tokens a window has.
  tokens: usize,
  /// The width of a token.
  width: usize,
  /// Sites that drop.
  sites: usize,
}

impl Masks {
  /// A full run's: about 68,000 tokens of 64 at each of 4 sites, 17.4 million elements.
  const FULL: Self = Self {
    rows: 1063,
    tokens: 64,
    width: 64,
    sites: 4,
  };

  /// A quick run's.
  const QUICK: Self = Self {
    rows: 3,
    tokens: 4,
    width: 8,
    sites: 2,
  };

  /// Elements of one row.
  const fn per_row(self) -> usize {
    self.tokens * self.width
  }

  /// Elements of every mask of a step.
  const fn elements(self) -> usize {
    self.rows * self.per_row() * self.sites
  }
}

/// The median of `times`, in nanoseconds; 0 for none.
fn median(times: &RefCell<Vec<u64>>) -> u64 {
  let mut times = times.borrow().clone();

  times.sort_unstable();

  times.get(times.len() / 2).copied().unwrap_or(0)
}

/// The benchmarks `masks/host` and `masks/device`, and the line to set when the device wins.
///
/// # Errors
///
/// [`BenchError::Check`] if the two sources disagree on a bit, and [`BenchError::Benchmark`] if a routine fails.
pub(super) fn benchmarks(suite: &mut Suite, compute: &Compute) -> Result<(), BenchError> {
  let shape = suite.sized(Masks::FULL, Masks::QUICK);
  let device = compute.device();
  let ids: Vec<u32> = (0..shape.rows)
    .map(|row| u32::try_from(row).unwrap_or(u32::MAX))
    .collect();
  let sites: Vec<u32> = (0..shape.sites)
    .map(|site| u32::try_from(site).unwrap_or(u32::MAX))
    .collect();
  let (host_times, device_times) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));

  suite.bench("masks/host", |b| {
    b.throughput_items(shape.elements() as u64);

    b.try_iter(|| {
      let start = Instant::now();

      // The feed's worker builds the sites on its pool; the device thread then uploads each as bytes.
      let built: Vec<Vec<u8>> = sites
        .par_iter()
        .map(|&site| {
          let mut bytes = vec![0_u8; shape.rows * shape.per_row()];

          host_mask(SEED, site, 0, &ids, shape.per_row(), RATE, &mut bytes);

          bytes
        })
        .collect();

      let mut masks = HostMasks::new();

      for (&site, bytes) in sites.iter().zip(built) {
        masks
          .upload(Group::Tile(0), site, bytes, [shape.rows, shape.per_row()], device)
          .map_err(BenchError::other)?;
      }

      sync(compute)?;
      host_times
        .borrow_mut()
        .push(start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX));

      Ok(masks)
    })
  })?;

  let keys = upload_keys(&ids, device);

  suite.bench("masks/device", |b| {
    // The two sources must give one mask before either is timed: one site, whole, read back.
    let mut expected = vec![0_u8; shape.rows * shape.per_row()];

    host_mask(SEED, 0, 0, &ids, shape.per_row(), RATE, &mut expected);

    let built = device_mask(SEED, 0, 0, &keys, [shape.tokens, shape.width], RATE);
    let bits: Vec<bool> = built.into_data().try_to_vec().map_err(BenchError::other)?;

    check(
      bits.len() == expected.len() && bits.iter().zip(&expected).all(|(&bit, &byte)| bit == (byte == 1)),
      "the device builds the bits the host builds",
    )?;

    b.throughput_items(shape.elements() as u64);

    b.try_iter(|| {
      let start = Instant::now();

      let masks: Vec<Tensor<3, Bool>> = sites
        .iter()
        .map(|&site| device_mask(SEED, site, 0, &keys, [shape.tokens, shape.width], RATE))
        .collect();

      sync(compute)?;
      device_times
        .borrow_mut()
        .push(start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX));

      Ok(masks)
    })
  })?;

  let (host, device) = (median(&host_times), median(&device_times));

  if host > 0 && device > 0 {
    suite.note(if device < host {
      "[exec] masks = \"device\"".to_owned()
    } else {
      "masks: the host build is the faster here: leave `exec.masks` at \"host\"".to_owned()
    });
  }

  Ok(())
}
