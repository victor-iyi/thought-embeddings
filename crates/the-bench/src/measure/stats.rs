//! The figures a measurement sums up to: [`Stats`] over the timed samples, the spread of the counted heap runs, and
//! the [`Throughput`] a benchmark declares.

use serde::{Deserialize, Serialize};

use crate::alloc::Heap;

/// The time per iteration over the samples of one benchmark, in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stats {
  /// How many samples were taken.
  pub samples: usize,
  /// The fastest sample.
  pub min_ns: f64,
  /// The middle sample: the figure a report shows and compares.
  pub median_ns: f64,
  /// The mean of the samples.
  pub mean_ns: f64,
  /// The median absolute deviation: the middle distance of a sample from the median.
  pub mad_ns: f64,
}

impl Stats {
  /// Sums up samples of the time per iteration; `None` for no samples.
  #[must_use]
  pub fn from_samples(samples: &[f64]) -> Option<Self> {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let min_ns = *sorted.first()?;
    let median_ns = median(&sorted);
    let mean_ns = sorted.iter().sum::<f64>() / to_f64(sorted.len() as u64);

    let mut distances: Vec<f64> = sorted.iter().map(|sample| (sample - median_ns).abs()).collect();
    distances.sort_by(f64::total_cmp);

    Some(Self {
      samples: sorted.len(),
      min_ns,
      median_ns,
      mean_ns,
      mad_ns: median(&distances),
    })
  }

  /// The spread a report shows: the median absolute deviation as a fraction of the median (0 for a zero median).
  #[must_use]
  pub fn spread(&self) -> f64 {
    if self.median_ns > 0.0 {
      self.mad_ns / self.median_ns
    } else {
      0.0
    }
  }
}

/// The middle of sorted values (the mean of the two middle ones for an even count); 0 for none.
pub(crate) fn median(sorted: &[f64]) -> f64 {
  let middle = sorted.len() / 2;

  match sorted.len() {
    0 => 0.0,
    count if count % 2 == 1 => sorted[middle],
    _ => f64::midpoint(sorted[middle - 1], sorted[middle]),
  }
}

#[expect(
  clippy::cast_precision_loss,
  reason = "counts of iterations, samples, bytes and items stay far below 2^53"
)]
/// A count as a float, for rates and means.
pub(crate) fn to_f64(count: u64) -> f64 {
  count as f64
}

/// What one iteration of a benchmark gets through, so a report can show a rate beside the time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Throughput {
  /// Bytes read, written or hashed per iteration.
  Bytes(u64),
  /// Items (files, rows, epochs, artifacts) walked per iteration.
  Items(u64),
}

impl Throughput {
  /// Bytes or items per second, for an iteration that takes `median_ns`.
  #[must_use]
  pub fn per_second(self, median_ns: f64) -> f64 {
    let (Self::Bytes(amount) | Self::Items(amount)) = self;

    to_f64(amount) * 1e9 / median_ns
  }
}

/// The smallest of each figure over `heaps`, and how far each figure spread (largest minus smallest); `None` for
/// no runs.
pub(crate) fn heap_spread(heaps: &[Heap]) -> Option<(Heap, Heap)> {
  let first = *heaps.first()?;

  let (low, high) = heaps.iter().fold((first, first), |(low, high), heap| {
    let low = Heap {
      peak_bytes: low.peak_bytes.min(heap.peak_bytes),
      allocations: low.allocations.min(heap.allocations),
      allocated_bytes: low.allocated_bytes.min(heap.allocated_bytes),
    };

    let high = Heap {
      peak_bytes: high.peak_bytes.max(heap.peak_bytes),
      allocations: high.allocations.max(heap.allocations),
      allocated_bytes: high.allocated_bytes.max(heap.allocated_bytes),
    };

    (low, high)
  });

  let range = Heap {
    peak_bytes: high.peak_bytes - low.peak_bytes,
    allocations: high.allocations - low.allocations,
    allocated_bytes: high.allocated_bytes - low.allocated_bytes,
  };

  Some((low, range))
}

/// The statistics of a single run that took `ns`: every figure is that run, and there is no spread.
pub(crate) fn one_sample(ns: f64) -> Stats {
  Stats {
    samples: 1,
    min_ns: ns,
    median_ns: ns,
    mean_ns: ns,
    mad_ns: 0.0,
  }
}
