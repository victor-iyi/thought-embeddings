//! Per-pattern BLAKE3 digests of a file's values, computed from its L2 artifact: what the parity check compares with
//! the digests `tools/parity` computes from the `.mat` with scipy (ZuCo 1.0) or h5py (ZuCo 2.0).
//!
//! [`digest()`] computes a [`Digest`] from an [`L2File`] alone; [`the_adapter::parity`] writes it as JSON and compares
//! two of them.
//!
//! # Examples
//!
//! ```
//! # use the_adapter::mat::testing::{WriteOptions, write_mat};
//! # use the_adapter::mat::{Char, Struct, Value};
//! # let sentences = Value::Struct(Struct {
//! #   dims: [1, 2].into(),
//! #   fields: vec!["content".to_owned()],
//! #   values: vec![Value::Char(Char::from_text("One.")), Value::Char(Char::from_text("One."))],
//! # });
//! # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! # let work = tempfile::tempdir()?;
//! # let dir = work.path().join("l2");
//! # the_data::zuco1::write_l2(std::io::Cursor::new(bytes), "resultsZAB_NR.mat".as_ref(), &dir, &the_store::Cancel::new(), &mut |_| {})?;
//! use the_data::zuco::{L2File, digest};
//!
//! let digest = digest(&L2File::open(&dir)?, &the_store::Cancel::new())?;
//! assert_eq!(digest["sentenceData.content"].count, 2, "two char values fed one hasher");
//! assert_eq!(digest["sentenceData#dims"].count, 1, "the root struct's dims");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass, decode_utf16_le};
use the_adapter::parity::{Digest, PatternDigest};
use the_store::Cancel;

use super::l2::L2File;
use super::layout::{kind, node};

// Bump whenever the digest of the same L2 changes (2: a zero-byte `[]` digests as `1 x 0`, as scipy loads it).
/// Version of the digest specification ([`digest`]); part of every parity recipe.
pub const DIGEST_SPEC: u32 = 2;

// A zero-byte `[]` has no dims in the file. scipy (1.18.1, whatever the context or `mat_dtype`) returns it as a
// `1 x 0` double, and the digest is defined on values as scipy loads them, so `[]` digests with these dims; L2 itself
// keeps it as its own state, with no dims.
/// The dims a zero-byte `[]` digests with.
pub const EMPTY_DIMS: [u32; 2] = [1, 0];

/// One digest being fed: a hasher and the values fed so far.
#[derive(Default)]
struct Pattern {
  /// BLAKE3 over every value fed, in order.
  hasher: blake3::Hasher,
  /// Values fed.
  count: u64,
}

impl Pattern {
  /// Feeds a leaf's tag: its class `name` (`double`, `char`, `empty` ...), length-prefixed, then its `dims` record.
  fn tag(&mut self, name: &str, dims: &[u32]) {
    self.hasher.update(&(name.len() as u64).to_le_bytes());
    self.hasher.update(name.as_bytes());
    self.dims(dims);
  }

  /// Feeds a dims record: the count, then each dim, as u64 little-endian.
  fn dims(&mut self, dims: &[u32]) {
    self.hasher.update(&(dims.len() as u64).to_le_bytes());

    for &d in dims {
      self.hasher.update(&u64::from(d).to_le_bytes());
    }
  }
}

// Polled this often while digesting: a file has about a million values, so a cancel lands within milliseconds.
/// Values between two cancellation checks.
const CANCEL_EVERY: usize = 1 << 14;

/// Computes the digest of every value in an L2 artifact, polling `cancel` as it goes.
///
/// The digest is defined on MATLAB values, so two readers that agree on every value agree on every digest.
/// (1) Values are visited depth-first in file order: struct elements column-major, fields in the struct's own
/// order, cell items column-major (the order of the fields index). (2) Each value has a path pattern
/// (`sentenceData.word.rawEEG{}`); each pattern owns one hasher and one count. (3) A struct or cell with at
/// least one element feeds its dims record into `<pattern>#dims`, then its children feed theirs. (4) Any other
/// value feeds its tag (u64 little-endian length, then the ASCII class name: `double` .. `uint64`, `logical`,
/// `char`, or `empty` for any value with zero elements, a zero-byte `[]` reading as `1 x 0`), its dims record
/// (u64 count, then each dim as u64, little-endian), then its data: numbers in the class's type, little-endian,
/// column-major (a complex value's real part, then its imaginary part); logicals as one byte 0 or 1; chars as
/// their UTF-8 text in column-major order (lone surrogates as U+FFFD), prefixed by its u64 byte length. (5) The
/// digest is `{pattern: {"blake3": hex, "count": values fed}}`, as JSON with sorted keys, two-space indentation
/// and a trailing newline.
///
/// # Arguments
///
/// * `l2` - the artifact to digest; both of its frames of value blocks are decompressed.
/// * `cancel` - polled every 16,384 values; the digest stops once it fires.
///
/// # Errors
///
/// [`IngestError::Layout`] if the artifact does not hold together (tables of the wrong shape, an id or
/// range out of bounds, a value whose bytes do not fill its dims), and a cancellation error (see
/// [`IngestError::is_cancelled`]) if `cancel` fires.
pub fn digest(l2: &L2File, cancel: &Cancel) -> Result<Digest, IngestError> {
  let nodes = l2.nodes()?;
  let kinds = l2.kinds()?;

  if nodes.len() != kinds.len() {
    return Err(l2.layout(format!("{} index rows but {} kind rows", nodes.len(), kinds.len())));
  }

  // Two hashers per path: its leaves, and `#dims` for its containers.
  let mut patterns: Vec<[Option<Pattern>; 2]> = Vec::new();
  patterns.resize_with(l2.patterns().len(), Default::default);

  let mut text = String::new();

  for (index, (row, kinds)) in nodes.iter().zip(kinds).enumerate() {
    if index % CANCEL_EVERY == 0 {
      cancel.check()?;
    }

    let path = row[node::PATH] as usize;

    let slots = patterns
      .get_mut(path)
      .ok_or_else(|| l2.layout(format!("path id {path} out of range")))?;

    let dims = l2.dims_of(row)?;
    let class = kinds[kind::CLASS];

    if class == 0 || dims.contains(&0) {
      let pattern = slots[0].get_or_insert_with(Pattern::default);
      pattern.tag("empty", if class == 0 { &EMPTY_DIMS } else { dims });
      pattern.count += 1;

      continue;
    }

    if class == ArrayClass::Cell.code() || class == ArrayClass::Struct.code() {
      let pattern = slots[1].get_or_insert_with(Pattern::default);
      pattern.dims(dims);
      pattern.count += 1;

      continue;
    }

    let numel = dims
      .iter()
      .try_fold(1_usize, |n, &d| n.checked_mul(d as usize))
      .ok_or_else(|| l2.layout(format!("dims {dims:?} of path {path} overflow")))?;

    let pattern = slots[0].get_or_insert_with(Pattern::default);
    pattern.count += 1;

    if class == ArrayClass::Char.code() {
      let units = l2.value_bytes(row, *kinds)?;
      check_len(l2, units.len(), numel, 2, row)?;
      text.clear();
      decode_utf16_le(&units, &mut text);
      pattern.tag("char", dims);
      pattern.hasher.update(&(text.len() as u64).to_le_bytes());
      pattern.hasher.update(text.as_bytes());

      continue;
    }

    let numeric = NumericClass::from_code(class).ok_or_else(|| l2.layout(format!("unknown class code {class}")))?;
    let logical = kinds[kind::FLAGS] & kind::LOGICAL != 0;

    let (name, size) = if logical {
      ("logical", 1)
    } else {
      (numeric.name(), numeric.data_type().size().unwrap_or(1))
    };

    pattern.tag(name, dims);

    let real = l2.value_bytes(row, *kinds)?;
    check_len(l2, real.len(), numel, size, row)?;
    pattern.hasher.update(&real);

    if kinds[kind::FLAGS] & kind::COMPLEX != 0 {
      let imag = l2.block(row[node::AUX])?;
      check_len(l2, imag.len(), numel, size, row)?;
      pattern.hasher.update(imag);
    }
  }

  let mut digest = Digest::new();

  for (path, slots) in patterns.into_iter().enumerate() {
    let [leaf, dims] = slots;
    let name = &l2.patterns()[path];

    if let Some(p) = leaf {
      digest.insert(name.clone(), finish(&p));
    }

    if let Some(p) = dims {
      digest.insert(format!("{name}#dims"), finish(&p));
    }
  }

  Ok(digest)
}

/// A pattern's digest entry: its hash in hex (64 digits) and its count.
fn finish(pattern: &Pattern) -> PatternDigest {
  PatternDigest {
    blake3: pattern.hasher.finalize().to_hex().to_string(),
    count: pattern.count,
  }
}

/// Checks a value of `bytes` bytes holds `numel` elements of `size` bytes each; a [`IngestError::Layout`] naming
/// `row`'s path and sentence if not (or if `numel * size` overflows).
fn check_len(
  l2: &L2File,
  bytes: usize,
  numel: usize,
  size: usize,
  row: &[u32; node::WIDTH],
) -> Result<(), IngestError> {
  let needed = numel.checked_mul(size);

  if needed == Some(bytes) {
    return Ok(());
  }

  Err(l2.layout(format!(
    "value at path {} of sentence {} holds {bytes} bytes but its dims need {}",
    row[node::PATH],
    row[node::SENTENCE],
    needed.map_or_else(|| "more than the address space".to_owned(), |n| n.to_string())
  )))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_tag_is_length_prefixed_so_name_and_dims_cannot_run_together() {
    let hash = |name: &str, dims: &[u32]| {
      let mut pattern = Pattern::default();
      pattern.tag(name, dims);

      pattern.hasher.finalize()
    };

    let mut by_hand = blake3::Hasher::new();
    by_hand.update(&6_u64.to_le_bytes());
    by_hand.update(b"double");

    for word in [2_u64, 1, 3] {
      by_hand.update(&word.to_le_bytes());
    }

    assert_eq!(
      hash("double", &[1, 3]),
      by_hand.finalize(),
      "u64 length, name, u64 count, u64 dims"
    );

    assert_ne!(hash("double", &[1, 3]), hash("double", &[3, 1]));

    assert_ne!(
      hash("empty", &EMPTY_DIMS),
      hash("empty", &[]),
      "a zero-byte [] digests as 1 x 0"
    );
  }
}
