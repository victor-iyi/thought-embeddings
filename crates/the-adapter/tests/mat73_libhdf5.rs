//! A file written by libhdf5 itself reads to the values it was written with.
//!
//! Every other v7.3 test reads files from this crate's own writer, so a misreading shared by the writer and the reader
//! would pass them. `fixtures/libhdf5.mat` was written by h5py 3 over libhdf5 2.0.0 (`libver='earliest'`, the
//! version 0 superblock and version 1 B-trees MATLAB writes), with a 512-byte user block holding MATLAB's header:
//!
//! - `rows`: `((arange(400 * 105) % 1000) * 0.5 - 7.0)` as a `400 x 105` double array, chunks of `76 x 105`, gzip 4:
//!   whole-row chunks, the last one cut short, inflated together in one shared batch;
//! - `tiles`: `arange(50 * 40) - 1000` as a `50 x 40` int32 array, chunks of `16 x 16`, shuffle and gzip: chunks cut
//!   on both axes at the edges, each decoded alone and copied;
//! - `many`: `arange(2000)` as a `2000 x 1` double array, chunks of `5 x 1`, gzip: 400 chunks, more than one B-tree
//!   leaf node holds, so the tree has two levels.
//!
//! Each carries a `MATLAB_class` attribute; MATLAB's dims are the HDF5 shape reversed.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::io::Cursor;

use the_adapter::mat::{Data, Numeric, Value};
use the_adapter::mat73::Mat73File;

/// The fixture's bytes.
const FILE: &[u8] = include_bytes!("fixtures/libhdf5.mat");

/// The three variables, as they were written.
fn expected() -> [(&'static str, Value); 3] {
  let rows = (0..400 * 105).map(|i| f64::from(i % 1000) * 0.5 - 7.0).collect();
  let tiles = (0..50 * 40).map(|i| i - 1000).collect();
  let many = (0..2000).map(f64::from).collect();

  [
    ("rows", Value::Numeric(Numeric::new([105, 400], Data::F64(rows)))),
    ("tiles", Value::Numeric(Numeric::new([40, 50], Data::I32(tiles)))),
    ("many", Value::Numeric(Numeric::new([1, 2000], Data::F64(many)))),
  ]
}

#[test]
fn a_file_written_by_libhdf5_lists_its_variables() {
  let file = Mat73File::open(Cursor::new(FILE)).unwrap();

  let mut names = file.list().unwrap();
  names.sort();

  assert_eq!(names, ["many", "rows", "tiles"]);
  assert!(file.header().starts_with("MATLAB 7.3 MAT-file"));
}

#[test]
fn a_file_written_by_libhdf5_reads_to_its_values_in_any_order_on_any_pool() {
  for threads in [1, 2, 7] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    for in_order in [true, false] {
      let mut file = Mat73File::open_with(Cursor::new(FILE), in_order).unwrap();

      for (name, value) in expected() {
        let read = pool.install(|| file.read(name)).unwrap();

        assert_eq!(read, Some(value), "{name}, {threads} threads, in order: {in_order}");
      }
    }
  }
}
