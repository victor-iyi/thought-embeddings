//! HDF5: one chunked, deflated dataset, read whole.
//!
//! The reader takes one of two paths through each chunk. A chunk that is a run of whole rows is inflated straight
//! into its place in the result, several chunks at once on threads. Any other chunk (one narrower than a row, or the
//! last, partly filled one) is inflated alone and then copied into place. MATLAB writes both kinds, so each has a
//! benchmark.
//!
//! The file stays open over the iterations, as it does while a parse reads the thousands of datasets of one file: the
//! reader's working buffers are made once.

use std::fs::File;
use std::path::Path;

use the::adapter::hdf5::{Dataset, Hdf5File, ObjectKind};
use the::adapter::mat::{Data, Value};
use the::adapter::mat73::testing::{WriteOptions, write_mat73};

use super::{CHANNELS, Census, VARIABLE, Written, matrix};
use crate::error::{BenchError, check, io};
use crate::measure::Bencher;
use crate::suite::Suite;

/// Samples (rows of the dataset) in a full run: not a whole number of chunks, so the last chunk is partly filled.
const SAMPLES: u32 = 50_000;

/// Samples in a quick run.
const QUICK_SAMPLES: u32 = 200;

/// Rows in one chunk.
const CHUNK_ROWS: u64 = 64;

/// The HDF5 benchmarks: `hdf5/read/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let samples = suite.sized(SAMPLES, QUICK_SAMPLES);
  let row = u64::from(CHANNELS);

  suite.bench("hdf5/read/whole-row-chunks", |b| read(b, samples, [CHUNK_ROWS, row]))?;

  suite.bench("hdf5/read/narrow-chunks", |b| read(b, samples, [CHUNK_ROWS, row / 2]))
}

/// Measures reading one `samples x CHANNELS` dataset stored in chunks of shape `chunk`.
fn read(b: &mut Bencher<'_>, samples: u32, chunk: [u64; 2]) -> Result<(), BenchError> {
  let options = WriteOptions {
    compact_up_to: 0,
    chunk: Some(chunk),
    shuffle: false,
    ..WriteOptions::default()
  };

  let content = matrix(samples, 0);
  let bytes = write_mat73(&[(VARIABLE, &content)], options).map_err(BenchError::other)?;
  let written = Written::new(b.scratch(), "dataset.h5", &bytes, Census::of(&content))?;
  let (mut file, dataset) = open(&written.path)?;

  // Once, before the clock starts: the numbers that come back are the numbers written.
  let decoded = file.read(&dataset)?;
  check(holds(&decoded, &content), "the dataset decodes to the samples written")?;

  // Free the set-up's copies before anything is measured.
  drop((content, bytes, decoded));

  b.throughput_bytes(written.census.bytes);

  b.try_iter(|| {
    let data = file.read(&dataset)?;

    check(
      data.len() as u64 == written.census.bytes,
      "the whole dataset is decoded",
    )?;

    Ok(data)
  })
}

// A dataset's bytes run with its slowest dimension first, which for a MATLAB matrix is the order of its values.
/// Whether `data`, the little-endian bytes of a dataset, holds exactly the values of the `single` matrix `content`.
fn holds(data: &[u8], content: &Value) -> bool {
  let Some(Data::F32(samples)) = content.as_numeric().map(|numeric| &numeric.real) else {
    return false;
  };

  let (values, rest) = data.as_chunks::<4>();
  let decoded = values.iter().map(|&bytes| f32::from_le_bytes(bytes));

  rest.is_empty() && decoded.eq(samples.iter().copied())
}

/// Opens the file and finds its one dataset.
fn open(path: &Path) -> Result<(Hdf5File<File>, Dataset), BenchError> {
  let mut file = Hdf5File::open(File::open(path).map_err(io(path))?)?;
  let root = file.object(file.root())?;

  let ObjectKind::Group(group) = root.kind else {
    return Err(BenchError::Check("the root of the file is a group".to_owned()));
  };

  for (name, address) in file.members(&group)? {
    if name == VARIABLE
      && let ObjectKind::Dataset(dataset) = file.object(address)?.kind
    {
      return Ok((file, dataset));
    }
  }

  Err(BenchError::Check("the file holds the dataset written".to_owned()))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_dataset_holds_a_matrix_only_when_every_value_is_the_same() {
    let content = matrix(2, 0);
    let samples = crate::suites::signal::signal(2 * CHANNELS as usize, 0);
    let mut data: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();

    assert!(holds(&data, &content));
    assert!(!holds(&data[..data.len() - 1], &content), "a byte short");
    assert!(!holds(&data[..data.len() - 4], &content), "a value short");

    data[5] ^= 1;

    assert!(!holds(&data, &content), "one bit of one value differs");
    assert!(!holds(&[], &Value::Empty), "not a matrix of single");
  }
}
