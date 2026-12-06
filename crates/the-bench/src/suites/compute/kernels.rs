//! What a device does with tensors: matrix products at each precision it computes in, uploads from the host, and the
//! gather that builds a step's readings from its word table.

use the::compute::burn::tensor::{Int, Tensor, TensorData};
use the::compute::{Compute, FloatKind};

use super::device::sync;
use crate::error::BenchError;
use crate::suite::Suite;

/// The sides of a matrix product `[m, k] x [k, n]`.
#[derive(Clone, Copy, Debug)]
struct Product {
  /// Rows of the left matrix.
  m: usize,
  /// The shared side.
  k: usize,
  /// Columns of the right matrix.
  n: usize,
}

impl Product {
  /// A full run's product: about 4,000 tokens of the word width into the feed-forward width.
  const FULL: Self = Self {
    m: 4096,
    k: 256,
    n: 1024,
  };

  /// A quick run's product.
  const QUICK: Self = Self { m: 32, k: 16, n: 24 };

  /// Multiply-adds of one product.
  const fn macs(self) -> u64 {
    (self.m * self.k * self.n) as u64
  }
}

/// Bytes the two uploads of a full run move.
const UPLOADS: [(&str, usize); 2] = [("16mib", 16 << 20), ("256mib", 256 << 20)];

/// Bytes a quick run's uploads move, in place of the full run's.
const QUICK_UPLOAD: usize = 64 << 10;

/// `count` deterministic f32 values in `[-0.5, 0.5)`.
fn values(count: usize, salt: usize) -> Vec<f32> {
  (0..count)
    .map(|at| f32::from(u8::try_from((at * 31 + salt * 17) % 101).unwrap_or(0)) / 101.0 - 0.5)
    .collect()
}

/// The matrix benchmarks `matmul/<float>`, the upload benchmarks and `gather/rows`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a routine fails.
pub(super) fn benchmarks(suite: &mut Suite, compute: &Compute) -> Result<(), BenchError> {
  let quick = suite.quick();
  let device = compute.device();
  let floats = &compute.identity().floats;

  let product = suite.sized(Product::FULL, Product::QUICK);

  for (name, kind) in [
    ("f32", FloatKind::F32),
    ("f16", FloatKind::F16),
    ("bf16", FloatKind::Bf16),
  ] {
    if !floats.contains(&kind) {
      suite.note(format!(
        "matmul/{name}: skipped: {} does not compute in {name}",
        compute.identity().id
      ));

      continue;
    }

    suite.bench(&format!("matmul/{name}"), |b| {
      let left = Tensor::<2>::from_data(
        TensorData::new(values(product.m * product.k, 1), [product.m, product.k]),
        device,
      )
      .cast(kind.dtype());
      let right = Tensor::<2>::from_data(
        TensorData::new(values(product.k * product.n, 2), [product.k, product.n]),
        device,
      )
      .cast(kind.dtype());

      sync(compute)?;
      b.throughput_items(product.macs());

      b.try_iter(|| {
        let out = left.clone().matmul(right.clone());

        sync(compute)?;

        Ok(out)
      })
    })?;
  }

  for (name, bytes) in UPLOADS {
    let bytes = if quick { QUICK_UPLOAD } else { bytes };
    let count = bytes / size_of::<f32>();

    suite.bench(&format!("upload/{name}"), |b| {
      let host = values(count, 3);

      b.throughput_bytes(bytes as u64);

      // The copy of the host buffer is the caller's, made before the clock starts; the tensor takes it over.
      b.try_iter_with_setup(
        || Ok(host.clone()),
        |host| {
          let tensor = Tensor::<1>::from_data(TensorData::new(host, [count]), device);

          sync(compute)?;

          Ok(tensor)
        },
      )
    })?;
  }

  gather(suite, compute)
}

/// The benchmark `gather/rows`: the word table of a step taken row by row into its readings.
fn gather(suite: &mut Suite, compute: &Compute) -> Result<(), BenchError> {
  // A step's table holds a word vector per window, one 256-wide row each; its readings take 28 slots apiece.
  let (table_rows, width, readings, slots) = suite.sized((2_200, 256, 64, 28), (12, 8, 2, 3));
  let device = compute.device();

  suite.bench("gather/rows", |b| {
    let table = Tensor::<2>::from_data(
      TensorData::new(values(table_rows * width, 4), [table_rows, width]),
      device,
    );
    let place: Vec<i32> = (0..readings * slots)
      .map(|at| i32::try_from((at * 7) % table_rows).unwrap_or(0))
      .collect();
    let place = Tensor::<1, Int>::from_data(TensorData::new(place, [readings * slots]), device);

    sync(compute)?;
    b.throughput_items((readings * slots) as u64);

    b.try_iter(|| {
      let gathered = table.clone().select(0, place.clone()).reshape([readings, slots, width]);

      sync(compute)?;

      Ok(gathered)
    })
  })
}
