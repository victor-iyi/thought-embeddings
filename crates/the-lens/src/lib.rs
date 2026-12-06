//! # the-lens
//!
//! Read-outs of a trained space, from store artifacts alone: no model, no device, no training crate.
//!
//! - [`labels`]: `lens.labels`, who read what for every row of a run's `train.embeddings`, written when the rows are
//!   embedded.
//! - [`projection`]: `lens.projection`, the rows in three dimensions (exact PCA; UMAP, a picture and not evidence).
//! - [`compare`]: `lens.compare`, linear CKA between two runs' spaces on the readings both hold, with its chance level.
//! - [`report`]: `lens.report`, the five properties, the probes and the semantic structure, each number with its
//!   role, basis, chance and rows.
//!
//! # Examples
//!
//! ```
//! use the_lens::labels::{LABELS_KIND, labels_recipe};
//! use the_store::Key;
//!
//! assert_eq!(labels_recipe(Key::from_bytes([1; 32]))?.kind, LABELS_KIND);
//! # Ok::<(), the_lens::LensError>(())
//! ```

pub mod compare;
mod error;
mod files;
pub mod labels;
pub mod pins;
pub mod probes;
pub mod projection;
pub mod properties;
pub mod report;
pub mod rsa;
pub mod space;

pub use error::LensError;

/// A count as a float: counts of rows and pairs stay far below 2^52, where the conversion is exact.
#[expect(clippy::cast_precision_loss, reason = "counts of rows convert exactly below 2^52")]
pub(crate) const fn as_f64(count: usize) -> f64 {
  count as f64
}

/// A value as stored in f32, the precision of every array a lens artifact writes.
#[expect(clippy::cast_possible_truncation, reason = "artifacts store f32 by design")]
pub(crate) const fn as_f32(value: f64) -> f32 {
  value as f32
}
