//! Epochs: built under every policy and around a window, found again, and read.
//!
//! An epoch is the stretch of samples that goes with one event. Every benchmark here makes its epochs from the
//! fixations. A word that was looked at several times has several, and the policy says which of them to keep: all of
//! them, the first, the longest, or all of them as one epoch. The window benchmark cuts a fixed window around every
//! fixation's onset instead, and makes no epoch where that window would leave the sentence.
//!
//! Building epochs reads the tables of events and extents and writes tables of its own. It never reads a sample.
//! Reading an epoch is a slice of a mapped file: `epochs/all/read` sums every sample, so the pages are really read.

use rayon::prelude::*;
use the::ir::EventKind;
use the::store::Outcome;
use the::view::{Epoch, Epochs, Policy, ViewError};

use super::dataset::{Readers, STREAM, Shape, WINDOW_END_NS, WINDOW_START_NS};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// What reading every epoch of a view found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Read {
  /// Bytes of the samples read.
  bytes: u64,
  /// The bit patterns of every sample read, summed.
  checksum: u64,
}

impl Read {
  /// One segment of an epoch, read: every sample of it is summed.
  fn of(samples: &[f32]) -> Self {
    Self {
      bytes: size_of_val(samples) as u64,
      checksum: samples
        .iter()
        .fold(0, |sum, sample| sum.wrapping_add(u64::from(sample.to_bits()))),
    }
  }

  // Wrapping sums of whole numbers: the total is the same in whatever order the segments are joined.
  /// What `self` and `other` read together.
  fn and(self, other: Self) -> Self {
    Self {
      bytes: self.bytes + other.bytes,
      checksum: self.checksum.wrapping_add(other.checksum),
    }
  }
}

/// The fixation epochs every other benchmark of the suite builds on: each fixation an epoch of its own.
pub(super) fn fixations() -> Epoch {
  Epoch::new(EventKind::Fixation, STREAM)
}

/// The epochs the benchmarks build: a name, the spec, and how many epochs the dataset of `shape` gives under it.
fn specs(shape: Shape) -> [(&'static str, Epoch, usize); 5] {
  // A policy that keeps one fixation of a word, or joins them, makes one epoch for every word that was looked at.
  let words = shape.fixated_words();

  [
    ("all", fixations(), shape.fixations()),
    ("first", fixations().policy(Policy::First), words),
    ("largest", fixations().policy(Policy::Largest), words),
    ("concat", fixations().policy(Policy::Concat), words),
    (
      "window",
      fixations().onset(WINDOW_START_NS, WINDOW_END_NS),
      shape.windows(),
    ),
  ]
}

/// The epoch benchmarks: `epochs/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  let anchors = shape.fixations() as u64;

  for (name, spec, expected) in specs(shape) {
    suite.bench(&format!("epochs/{name}/build"), |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      b.throughput_items(anchors);

      b.try_iter_with_setup(
        || readers.fresh(),
        |view| {
          let epochs = view.epochs(&spec)?;

          check(
            epochs.outcome() == Outcome::Created && epochs.len() == expected,
            "the epochs are built, as many as the dataset gives",
          )?;

          // Returned, so the tables are unmapped after the clock has stopped.
          Ok((epochs, view))
        },
      )
    })?;

    suite.bench(&format!("epochs/{name}/hit"), |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      let view = readers.opened()?;
      let first = view.epochs(&spec)?;

      b.throughput_items(anchors);

      b.try_iter(|| {
        let again = view.epochs(&spec)?;

        check(
          again.outcome() == Outcome::Hit && again.key() == first.key() && again.len() == expected,
          "the epochs are found, not built again",
        )?;

        Ok(again)
      })
    })?;
  }

  suite.bench("epochs/all/read", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let epochs = view.epochs(&fixations())?;
    let expected = read(&epochs)?;

    b.throughput_bytes(shape.fixation_bytes());

    b.try_iter(|| {
      let found = read(&epochs)?;

      check(
        found == expected && found.bytes == shape.fixation_bytes(),
        "every sample of every epoch is read",
      )?;

      Ok(found)
    })
  })
}

/// Reads every sample of every epoch of `epochs`: the recordings, and the segments of each, on all cores.
fn read(epochs: &Epochs) -> Result<Read, ViewError> {
  epochs
    .recordings()
    .par_iter()
    .map(|recording| {
      recording
        .segments()
        .par_iter()
        .map(|segment| recording.samples(segment).map(Read::of))
        .try_reduce(Read::default, |read, more| Ok(read.and(more)))
    })
    .try_reduce(Read::default, |read, more| Ok(read.and(more)))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_read_counts_its_bytes_and_sums_the_bits_of_its_samples() {
    let read = Read::of(&[1.0, -1.0, 0.0]);

    assert_eq!(read.bytes, 12);

    assert_eq!(
      read.checksum,
      u64::from(1.0_f32.to_bits()) + u64::from((-1.0_f32).to_bits())
    );

    assert_eq!(Read::default().and(read), read);
    assert_eq!(read.and(read).bytes, 24);
  }

  #[test]
  fn every_spec_has_a_name_of_its_own_and_only_the_window_is_not_the_extent() {
    let specs = specs(Shape::QUICK);
    let names: std::collections::HashSet<&str> = specs.iter().map(|(name, _, _)| *name).collect();

    assert_eq!(names.len(), specs.len());

    for (name, spec, _) in &specs {
      assert_eq!(spec.anchor, EventKind::Fixation, "{name}");
      assert_eq!(spec.window == the::view::Window::Extent, *name != "window", "{name}");
    }
  }
}
