//! The smallest source file the default dataset's adapter reads, for tests: the binary's unit tests and, through a
//! `#[path]` include, the integration tests share this one definition.

use the::adapter::mat::testing::{WriteOptions, write_mat};
use the::adapter::mat::{Char, Dims, Struct, Value};

// Uncompressed, so each fixture stays a few hundred bytes of plain elements a reader can check by eye.
/// A MAT v5 file holding `sentenceData`, a `1 x 1` struct whose one field `content` is the char `text`.
///
/// # Panics
///
/// If the writer refuses the value, which it does not for a struct of one char field.
pub fn results_file(text: &str) -> Vec<u8> {
  let sentence = Value::Struct(Struct {
    dims: Dims::new(&[1, 1]),
    fields: vec!["content".to_owned()],
    values: vec![Value::Char(Char::from_text(text))],
  });

  let options = WriteOptions {
    compress: false,
    ..WriteOptions::default()
  };

  write_mat(&[("sentenceData", &sentence)], options).expect("a struct of one char field encodes")
}
