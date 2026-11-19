//! Test archives of f64, i64 or unicode arrays, written by Verdict's `.npz` writer: stored uncompressed, as
//! `np.savez` writes them.

use the_verdict::{NpzError, NpzWriter};

/// One array of a test archive.
pub enum Array {
  /// f64 values and their shape.
  F64(Vec<usize>, Vec<f64>),
  /// i64 values and their shape.
  I64(Vec<usize>, Vec<i64>),
  /// Strings, one dimension.
  Str(Vec<String>),
}

/// A shape as the writer takes it.
fn dims(shape: &[usize]) -> Vec<u64> {
  shape.iter().map(|&dim| dim as u64).collect()
}

/// The archive of `arrays`, each as `<name>.npy`, stored.
///
/// # Errors
///
/// An array whose shape does not hold its values, or an archive past the plain zip format's limits.
pub fn write(arrays: &[(String, Array)]) -> Result<Vec<u8>, NpzError> {
  let mut writer = NpzWriter::new();

  for (name, array) in arrays {
    match array {
      Array::F64(shape, values) => writer.array(name, &dims(shape), values)?,
      Array::I64(shape, values) => writer.array(name, &dims(shape), values)?,
      Array::Str(values) => writer.strings(name, values)?,
    };
  }

  writer.to_bytes()
}
