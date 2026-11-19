//! The digest of a set of tensors, the same whichever container holds them.

use the_store::Key;

use crate::TensorView;

/// The first bytes hashed, so this digest never equals a hash of the same bytes made for another purpose.
const DOMAIN: &[u8] = b"the-formats tensors v1\n";

/// Tensors at least this large are hashed on rayon's pool; smaller ones do not pay for the dispatch.
const PARALLEL_BYTES: usize = 1 << 20;

/// The BLAKE3 digest of `tensors`, sorted by path: each one's path, type, shape and bytes.
///
/// Two containers that hold the same tensors under the same paths give the same key, whatever their order, layout
/// or metadata. A model's weights digest is this over its parameters.
///
/// # Examples
///
/// ```
/// use the_formats::{Dtype, TensorView, digest};
///
/// let (a, b) = ([0_u8; 8], [1_u8; 4]);
/// let w = TensorView { name: "w", dtype: Dtype::F32, shape: &[2], bytes: &a };
/// let b = TensorView { name: "b", dtype: Dtype::F32, shape: &[1], bytes: &b };
///
/// assert_eq!(digest::tensors([w, b]), digest::tensors([b, w]), "order does not matter");
/// assert_ne!(digest::tensors([w]), digest::tensors([TensorView { shape: &[1, 2], ..w }]), "shape does");
/// ```
pub fn tensors<'a>(tensors: impl IntoIterator<Item = TensorView<'a>>) -> Key {
  let mut sorted: Vec<TensorView<'a>> = tensors.into_iter().collect();
  // Ties on the path (no container allows them) fall back on every other field, so the order stays total.
  sorted.sort_unstable_by(|a, b| {
    (a.name, a.dtype, a.shape)
      .cmp(&(b.name, b.dtype, b.shape))
      .then_with(|| a.bytes.cmp(b.bytes))
  });

  let mut hasher = blake3::Hasher::new();
  hasher.update(DOMAIN);
  hasher.update(&(sorted.len() as u64).to_le_bytes());

  // One hash stream over the tensors in order: each large tensor is hashed in parallel inside `update_rayon`.
  for tensor in &sorted {
    field(&mut hasher, tensor.name.as_bytes());
    field(&mut hasher, tensor.dtype.name().as_bytes());
    hasher.update(&(tensor.shape.len() as u64).to_le_bytes());
    for dim in tensor.shape {
      hasher.update(&dim.to_le_bytes());
    }

    hasher.update(&(tensor.bytes.len() as u64).to_le_bytes());
    if tensor.bytes.len() >= PARALLEL_BYTES {
      hasher.update_rayon(tensor.bytes);
    } else {
      hasher.update(tensor.bytes);
    }
  }

  Key::from(hasher.finalize())
}

/// Hashes `bytes` after their length, so adjacent fields cannot run into each other.
fn field(hasher: &mut blake3::Hasher, bytes: &[u8]) {
  hasher.update(&(bytes.len() as u64).to_le_bytes());
  hasher.update(bytes);
}
