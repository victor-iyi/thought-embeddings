//! # the-formats
//!
//! Weight containers read and written without a tensor library: safetensors headers and files, `PyTorch` state
//! dicts, ONNX graphs and their checker, burnpack headers, an inspector for all of them, and the digest of a set of
//! tensors. `the weights inspect` builds on it without compiling Burn.
//!
//! Every reader takes untrusted bytes: a malformed file is an error, never a panic, and no allocation is sized by a
//! header field before that field is checked against the bytes present. Every writer is deterministic: the same
//! tensors give the same bytes in any process. All tensor bytes are little-endian.
//!
//! # Examples
//!
//! ```
//! use std::collections::BTreeMap;
//!
//! use the_formats::{Dtype, TensorView, safetensors};
//!
//! # fn main() -> Result<(), the_formats::FormatsError> {
//! let bytes = 1.5_f32.to_le_bytes().repeat(6);
//! let weight = TensorView { name: "linear.weight", dtype: Dtype::F32, shape: &[2, 3], bytes: &bytes };
//!
//! let mut file = Vec::new();
//! let written = safetensors::write(&mut file, &[weight], &BTreeMap::new())?;
//! let header = safetensors::header(&file)?;
//!
//! assert_eq!(written, file.len() as u64);
//! assert_eq!(header.tensors[0].shape, [2, 3]);
//! assert_eq!(the_formats::digest::tensors(header.views(&file)?), the_formats::digest::tensors([weight]));
//! # Ok(())
//! # }
//! ```

use the_store::CrateStatus;

pub mod bpk;
pub mod digest;
pub mod error;
pub mod inspect;
pub mod onnx;
pub mod safetensors;
mod tensor;
pub mod torch;

pub use error::FormatsError;
pub use inspect::{Contents, Entry, FormatKind, TensorInfo, inspect, inspect_bytes};
pub use tensor::{Dtype, TensorView};
pub(crate) use tensor::{element_count, validate_all};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-formats",
  phase: 3,
  built: false,
  summary: "Weight containers without a tensor library: safetensors, PyTorch state dicts, ONNX, burnpack headers, digests",
};
