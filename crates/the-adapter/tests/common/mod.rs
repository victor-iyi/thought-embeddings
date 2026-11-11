//! Helpers shared by the MAT reader tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use std::io::Cursor;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, MatError, MatFile, Value};

/// Every layout the writer supports: both byte orders, compressed or not, small elements or not.
pub fn layouts() -> Vec<WriteOptions> {
  let mut all = Vec::new();

  for order in [ByteOrder::Little, ByteOrder::Big] {
    for compress in [false, true] {
      for small_elements in [false, true] {
        all.push(WriteOptions {
          order,
          compress,
          small_elements,
        });
      }
    }
  }

  all
}

/// Opens a file held in memory.
pub fn open(bytes: Vec<u8>) -> Result<MatFile<Cursor<Vec<u8>>>, MatError> {
  MatFile::from_reader(Cursor::new(bytes))
}

/// Reads the first variable of a file held in memory.
pub fn read_first(bytes: Vec<u8>) -> Result<Value, MatError> {
  let mut file = open(bytes)?;
  let variable = file.next_variable()?.expect("the file holds a variable");

  variable.read()
}

/// Writes `value` as variable `name` with `options` and reads it back.
pub fn round_trip(value: &Value, options: WriteOptions) -> Value {
  let bytes = write_mat(&[("v", value)], options).expect("the value encodes");
  read_first(bytes).expect("the value decodes")
}
