//! Opening a registry model as an encoder or a tokeniser, and encoding with it.
//!
//! # Examples
//!
//! Shown in use by `tests/models/test_handles.py::test_an_encoder_keeps_its_model_when_the_store_loses_it`.

use std::sync::Arc;

use the::compute::{Compute, DeviceSpec, FloatKind};
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::{TextEncoder, TextError as Error, TextTokenizer};

use crate::compute::process_settings;

/// Vectors an encoder made, row-major, with their width.
pub(in crate::text) type Encoded = (Arc<Vec<f32>>, usize);

/// Opens a registry model as an encoder on a device, as `encode` and `open_encoder` do.
///
/// # Errors
///
/// The registry's, the device's and the model's errors, and [`Error::Cancelled`] when `cancel` fired before or
/// while the model loaded.
pub(in crate::text) fn open_text_encoder(
  store: &Store,
  model: &str,
  device: DeviceSpec,
  cancel: &Cancel,
) -> Result<TextEncoder, Error> {
  cancel.check()?;

  let registry = Registry::find()?;
  let entry = registry.get(model)?;
  let settings = process_settings(Some(store))?;
  let compute = Compute::resolve(Some(device), &settings)?;

  let encoder = TextEncoder::open(store, entry, &compute, FloatKind::F32)?;

  cancel.check()?;

  Ok(encoder)
}

/// Opens a registry model's tokeniser, as `tokenize` and `open_tokenizer` do.
///
/// # Errors
///
/// The registry's and the tokeniser's errors, and [`Error::Cancelled`] when `cancel` fired before or after.
pub(in crate::text) fn open_text_tokenizer(
  store: &Store,
  tokenizer: &str,
  cancel: &Cancel,
) -> Result<TextTokenizer, Error> {
  cancel.check()?;

  let registry = Registry::find()?;
  let entry = registry.get(tokenizer)?;
  let (tokenizer, ..) = the::text::targets::tokenizer_of(store, entry)?;

  cancel.check()?;

  Ok(tokenizer)
}

/// One vector per text, and the width: 0 for no text.
///
/// # Errors
///
/// [`Error::Tokenizer`] for a text that does not encode, and [`Error::Cancelled`] when `cancel` fires.
pub(in crate::text) fn encode_with(encoder: &TextEncoder, texts: &[String], cancel: &Cancel) -> Result<Encoded, Error> {
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let vectors = encoder.encode(&refs, cancel)?;
  let dim = if refs.is_empty() { 0 } else { vectors.len() / refs.len() };

  Ok((Arc::new(vectors), dim))
}
