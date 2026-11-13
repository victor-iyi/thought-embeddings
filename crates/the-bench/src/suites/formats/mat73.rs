//! MAT v7.3: the same content in an HDF5 file, streamed in order and out of order.
//!
//! A v7.3 file keeps its objects wherever MATLAB put them, so a parse jumps around the file. Read in order, the
//! reader first reads every gap it would jump over, so that a source which fingerprints its bytes in one pass sees
//! them all. Read out of order, it reads only what the parse needs. The values are the same; the two rows show what
//! the fingerprint's pass costs.

use std::fs::File;
use std::path::Path;

use the::adapter::mat73::Mat73File;
use the::adapter::mat73::testing::{WriteOptions, write_mat73};

use super::{CHANNELS, Census, Shape, VARIABLE, Written, content, same_numbers};
use crate::error::{BenchError, check, io};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::lazily;

/// Rows in one chunk of a matrix of samples.
const CHUNK_ROWS: u64 = 64;

/// The MAT v7.3 benchmarks: `mat73/read/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape) -> Result<(), BenchError> {
  // One file for both benchmarks, written by whichever runs first.
  let mut written = None;

  for (in_order, variant) in [(true, "in-order"), (false, "out-of-order")] {
    suite.bench(&format!("mat73/read/{variant}"), |b| {
      let scratch = b.scratch();
      let file = lazily(&mut written, || write(scratch, shape))?;

      b.throughput_bytes(file.census.bytes);

      b.try_iter(|| {
        let census = stream(&file.path, in_order)?;
        check(census == file.census, "every number written is decoded")?;

        Ok(census)
      })
    })?;
  }

  if let Some(file) = &written {
    suite.note(file.note("mat73"));
  }

  Ok(())
}

// A matrix is chunked in runs of whole rows and deflated, and anything small sits in its object header: the layout
// MATLAB gives most of what it writes.
/// Writes the content as a MAT v7.3 file.
fn write(scratch: &Scratch, shape: Shape) -> Result<Written, BenchError> {
  let options = WriteOptions {
    chunk: Some([CHUNK_ROWS, u64::from(CHANNELS)]),
    ..WriteOptions::default()
  };

  let content = content(shape);
  let bytes = write_mat73(&[(VARIABLE, &content)], options).map_err(BenchError::other)?;
  let file = Written::new(scratch, "content-v73.mat", &bytes, Census::of(&content))?;

  // The file's bytes are on disk now; free them before the file is read back.
  drop(bytes);

  let source = File::open(&file.path).map_err(io(&file.path))?;
  let read = Mat73File::open(source)?.read(VARIABLE)?.unwrap_or_default();

  check(same_numbers(&read, &content), "the file reads back the numbers written")?;

  Ok(file)
}

/// Streams the variable out of the file one struct element at a time.
fn stream(path: &Path, in_order: bool) -> Result<Census, BenchError> {
  // No buffered reader: the HDF5 reader keeps its own cache of metadata and reads samples straight into place.
  let source = File::open(path).map_err(io(path))?;
  let mut file = Mat73File::open_with(source, in_order)?;
  let mut census = Census::default();

  let Some(mut elements) = file.struct_array(VARIABLE)? else {
    return Err(BenchError::Check("the file holds the variable written".to_owned()));
  };

  while let Some(element) = elements.next_element()? {
    census.element(element.values());
  }

  Ok(census)
}
