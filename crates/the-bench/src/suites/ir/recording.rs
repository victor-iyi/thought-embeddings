//! One recording: written, opened, and every epoch of its neural stream read.
//!
//! Writing streams samples to disk span by span and hashes them on the way, so its rate is a byte rate. Opening maps
//! the tables and checks every row of them, without touching a sample, so its rate counts rows. Reading an epoch is a
//! slice of a mapped file: the benchmark sums every sample of it, so that the pages are really read.

use std::path::{Path, PathBuf};

use rayon::prelude::*;
use the::ir::layout::extent;
use the::ir::{IrError, Recording};

use super::fixture::{Fixture, NEURAL, Shape};
use crate::error::{BenchError, check};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::lazily;

/// A full run: tens of megabytes of samples, and about ten thousand events.
const FULL: Shape = Shape {
  sentences: 256,
  words: 20,
  fixation_rows: 25,
  channels: 128,
};

/// A quick run: the same structure, with a dozen rows to a sentence.
const QUICK: Shape = Shape {
  sentences: 2,
  words: 3,
  fixation_rows: 4,
  channels: 4,
};

/// The subject of the one recording.
const SUBJECT: &str = "S01";

/// A recording on disk, written once for the benchmarks that read it.
struct Written {
  /// The folder holding the recording; removed when this is dropped.
  _dir: tempfile::TempDir,
  /// That folder.
  path: PathBuf,
}

/// What reading every epoch of a stream found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Epochs {
  /// How many epochs the stream has.
  count: u64,
  /// Bytes of the samples they cover.
  bytes: u64,
  /// The bit patterns of every sample read, summed.
  checksum: u64,
}

impl Epochs {
  /// One epoch, read: every sample of it is summed.
  fn of(samples: &[f32]) -> Self {
    Self {
      count: 1,
      bytes: size_of_val(samples) as u64,
      checksum: samples
        .iter()
        .fold(0, |sum, sample| sum.wrapping_add(u64::from(sample.to_bits()))),
    }
  }

  // Wrapping sums of whole numbers: the total is the same in whatever order the epochs are joined.
  /// The epochs of `self` and of `other` together.
  fn and(self, other: Self) -> Self {
    Self {
      count: self.count + other.count,
      bytes: self.bytes + other.bytes,
      checksum: self.checksum.wrapping_add(other.checksum),
    }
  }
}

/// The recording benchmarks: `recording/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(FULL, QUICK);

  suite.bench("recording/write", |b| {
    let scratch = b.scratch();
    let fixture = Fixture::new(shape);

    b.throughput_bytes(shape.sample_bytes());

    b.try_iter_with_setup(
      || scratch.dir(),
      |dir| {
        let (meta, entries) = fixture.write(dir.path(), SUBJECT)?;
        check(meta.counts.extents == shape.extents() as u64, "every extent is written")?;

        // Returned, so the folder is removed after the clock has stopped.
        Ok((dir, meta, entries))
      },
    )
  })?;

  // The heap column shows what the writer holds of a span while it writes it: here the whole stream at once.
  suite.bench("recording/write/one-long-span", |b| {
    let scratch = b.scratch();
    let fixture = Fixture::new(shape);

    b.throughput_bytes(fixture.neural_bytes());

    b.try_iter_with_setup(
      || scratch.dir(),
      |dir| {
        let (meta, entries) = fixture.write_one_span(dir.path(), SUBJECT)?;
        check(meta.counts.extents == 1, "one extent over the one span")?;

        // Returned, so the folder is removed after the clock has stopped.
        Ok((dir, meta, entries))
      },
    )
  })?;

  // One recording for the benchmarks that read, written by whichever runs first.
  let mut written = None;

  suite.bench("recording/open", |b| {
    let scratch = b.scratch();
    let written = lazily(&mut written, || write(scratch, shape))?;

    b.throughput_items((shape.spans() + shape.events() + shape.extents()) as u64);

    b.try_iter(|| {
      let recording = Recording::open(&written.path)?;
      check(recording.events()?.len() == shape.events(), "every event is there")?;

      Ok(recording)
    })
  })?;

  suite.bench("recording/read/one-core", |b| {
    let scratch = b.scratch();
    let written = lazily(&mut written, || write(scratch, shape))?;
    let (recording, neural) = open(&written.path)?;

    b.throughput_bytes(shape.epoch_bytes());

    b.try_iter(|| {
      let epochs = read(&recording, neural)?;

      check(
        epochs.count == shape.epochs() as u64 && epochs.bytes == shape.epoch_bytes(),
        "every epoch of the stream is read",
      )?;

      Ok(epochs)
    })
  })?;

  suite.bench("recording/read/all-cores", |b| {
    let scratch = b.scratch();
    let written = lazily(&mut written, || write(scratch, shape))?;
    let (recording, neural) = open(&written.path)?;
    let expected = read(&recording, neural)?;

    b.throughput_bytes(shape.epoch_bytes());

    b.try_iter(|| {
      let epochs = read_on_all_cores(&recording, neural)?;
      check(epochs == expected, "all cores read what one core reads")?;

      Ok(epochs)
    })
  })
}

/// Writes the recording of `shape` into a scratch folder of its own.
fn write(scratch: &Scratch, shape: Shape) -> Result<Written, BenchError> {
  let dir = scratch.dir()?;

  Fixture::new(shape).write(dir.path(), SUBJECT)?;

  Ok(Written {
    path: dir.path().to_path_buf(),
    _dir: dir,
  })
}

/// Opens the recording at `path` and finds its neural stream.
fn open(path: &Path) -> Result<(Recording, usize), BenchError> {
  let recording = Recording::open(path)?;

  let Some(neural) = recording.stream_index(NEURAL) else {
    return Err(BenchError::Check("the recording has its neural stream".to_owned()));
  };

  Ok((recording, neural))
}

/// Whether extent row `row` lies in stream `stream`.
fn in_stream(row: &[i64; extent::WIDTH], stream: usize) -> bool {
  usize::try_from(row[extent::STREAM]).is_ok_and(|of| of == stream)
}

/// Reads every epoch of stream `stream`, one after the other.
fn read(recording: &Recording, stream: usize) -> Result<Epochs, IrError> {
  let mut epochs = Epochs::default();

  for row in recording.extents()?.iter().filter(|row| in_stream(row, stream)) {
    epochs = epochs.and(Epochs::of(recording.extent_samples(row)?));
  }

  Ok(epochs)
}

/// Reads every epoch of stream `stream`, as many at once as there are cores.
fn read_on_all_cores(recording: &Recording, stream: usize) -> Result<Epochs, IrError> {
  recording
    .extents()?
    .par_iter()
    .filter(|row| in_stream(row, stream))
    .map(|row| recording.extent_samples(row).map(Epochs::of))
    .try_reduce(Epochs::default, |epochs, more| Ok(epochs.and(more)))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn an_epoch_counts_its_bytes_and_sums_the_bits_of_its_samples() {
    let epoch = Epochs::of(&[1.0, -1.0, 0.0]);

    assert_eq!((epoch.count, epoch.bytes), (1, 12));

    assert_eq!(
      epoch.checksum,
      u64::from(1.0_f32.to_bits()) + u64::from((-1.0_f32).to_bits())
    );

    assert_eq!(Epochs::default().and(epoch), epoch);
    assert_eq!(epoch.and(epoch).count, 2);
  }

  #[test]
  fn one_core_and_all_cores_read_the_same_epochs_of_the_neural_stream_only() -> TestResult {
    let dir = crate::testing::scratch()?;
    Fixture::new(QUICK).write(dir.path(), SUBJECT)?;

    let (recording, neural) = open(dir.path())?;
    let epochs = read(&recording, neural)?;

    assert_eq!(epochs.count, QUICK.epochs() as u64);
    assert_eq!(epochs.bytes, QUICK.epoch_bytes());
    assert_ne!(epochs.checksum, 0);
    assert_eq!(read_on_all_cores(&recording, neural)?, epochs);

    // The gaze stream has as many epochs, of two channels each.
    let gaze = read(&recording, 1 - neural)?;

    assert_eq!(gaze.count, epochs.count);
    assert_eq!(gaze.bytes * QUICK.channels as u64, epochs.bytes * 2);

    Ok(())
  }
}
