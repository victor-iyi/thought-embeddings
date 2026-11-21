//! Helpers shared by the MAT reader tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]
#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]
#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

pub(crate) mod raw;

use std::io::Cursor;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, Char, Data, Dims, MatError, MatFile, Numeric, Struct, Value};

/// A `double` array of dimensions `dims` holding `values`, column-major.
pub fn double(dims: impl Into<Dims>, values: &[f64]) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(values.to_vec())))
}

/// A `1 x n` `double` array holding `values`.
pub fn row(values: &[f64]) -> Value {
  double(Dims::row(u32::try_from(values.len()).unwrap()), values)
}

/// A `1 x n` char array holding `s`.
pub fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

/// A `1 x n` struct array with fields `id` (its index) and `samples` (`width` copies of its index).
pub fn trials(n: u32, width: usize) -> Value {
  let mut values = Vec::new();

  for i in 0..n {
    values.push(row(&[f64::from(i)]));
    values.push(row(&vec![f64::from(i); width]));
  }

  Value::Struct(Struct {
    dims: Dims::row(n),
    fields: vec!["id".into(), "samples".into()],
    values,
  })
}

/// Deterministic doubles that do not compress, so a file of them is as long as its values.
pub fn noise(n: usize, seed: u64) -> Vec<f64> {
  let mut state = seed | 1;

  (0..n)
    .map(|_| {
      // xorshift64: cheap, deterministic noise.
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      f64::from_bits(state >> 12 | 0x3ff0_0000_0000_0000)
    })
    .collect()
}

/// A `1 x n` struct array with one field `samples`, each element `width` doubles of [`noise`].
///
/// The values do not compress, so the file is about as long as its values.
pub fn noisy_trials(n: u32, width: usize) -> Value {
  Value::Struct(Struct {
    dims: Dims::row(n),
    fields: vec!["samples".into()],
    values: (0..n).map(|i| row(&noise(width, u64::from(i)))).collect(),
  })
}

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
