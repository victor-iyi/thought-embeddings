//! Per-pattern BLAKE3 digests of a file's values, computed from its L2 artifact, and their comparison with the
//! digests `tools/parity` computes from the `.mat` with scipy.
//!
//! [`digest()`] computes a [`Digest`] from an [`L2File`] alone; [`to_json`] writes it byte for byte as
//! `tools/parity` does; [`compare`] sets two digests side by side, pattern by pattern, as a [`Parity`].
//!
//! # Examples
//!
//! ```
//! use the_data::zuco1::{Agreement, Digest, PatternDigest, compare};
//!
//! let entry = |hash: &str, count| PatternDigest { blake3: hash.repeat(64), count };
//! let ours = Digest::from([("a".to_owned(), entry("0", 2)), ("b".to_owned(), entry("1", 1))]);
//! let theirs = Digest::from([("a".to_owned(), entry("0", 2)), ("b".to_owned(), entry("2", 1))]);
//!
//! let parity = compare(&ours, &theirs);
//! assert!(!parity.pass);
//! assert_eq!((parity.matched, parity.mismatched), (1, 1));
//! assert_eq!(parity.patterns["b"].agreement, Agreement::Differs);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

use super::l2::{L2File, decode_utf16};
use super::layout::{kind, node};
use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass};

// A zero-byte `[]` has no dims in the file. scipy (1.18.1, whatever the context or `mat_dtype`) returns it as a
// `1 x 0` double, and the digest is defined on values as scipy loads them, so `[]` digests with these dims; L2 itself
// keeps it as its own state, with no dims.
/// The dims a zero-byte `[]` digests with.
pub const EMPTY_DIMS: [u32; 2] = [1, 0];

/// One pattern's digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternDigest {
  /// BLAKE3 of every value fed, in order, as 64 hex digits.
  pub blake3: String,
  /// Values fed.
  pub count: u64,
}

/// A file's digest: pattern -> digest, sorted.
pub type Digest = BTreeMap<String, PatternDigest>;

/// The digest as JSON: sorted keys, two-space indentation, a trailing newline (byte-identical to `tools/parity`'s).
///
/// # Arguments
///
/// * `digest` - the digest to write; its map is sorted already, so the keys come out sorted.
///
/// # Examples
///
/// ```
/// use the_data::zuco1::{Digest, PatternDigest};
/// use the_data::zuco1::digest::to_json;
///
/// let digest = Digest::from([("x".to_owned(), PatternDigest { blake3: "ab".to_owned(), count: 3 })]);
/// let text = String::from_utf8(to_json(&digest)?).expect("JSON is UTF-8");
/// assert_eq!(text, "{\n  \"x\": {\n    \"blake3\": \"ab\",\n    \"count\": 3\n  }\n}\n");
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// # Errors
///
/// Only if `serde_json` fails to serialize, which a [`Digest`] of strings and counts does not.
pub fn to_json(digest: &Digest) -> Result<Vec<u8>, serde_json::Error> {
  let mut text = serde_json::to_vec_pretty(digest)?;
  text.push(b'\n');

  Ok(text)
}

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
      decode_utf16(&units, &mut text);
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

/// How one pattern compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Agreement {
  /// Same hash and count.
  Match,
  /// Both have the pattern, with a different hash or count.
  Differs,
  /// Only the L2 digest has it.
  OnlyOurs,
  /// Only the reference has it.
  OnlyTheirs,
}

/// One pattern of a parity check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternParity {
  /// How it compares.
  pub agreement: Agreement,
  /// The L2 digest's entry.
  pub ours: Option<PatternDigest>,
  /// The reference's entry.
  pub theirs: Option<PatternDigest>,
}

/// The outcome of comparing an L2 digest with an independent reference digest ([`compare`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parity {
  /// Whether every pattern matches and at least one does: a comparison of nothing proves nothing.
  pub pass: bool,
  /// Patterns that match.
  pub matched: u64,
  /// Patterns that do not: they differ, or only one side has them.
  pub mismatched: u64,
  /// Every pattern of either side.
  pub patterns: BTreeMap<String, PatternParity>,
}

/// Compares two digests pattern by pattern: a pattern matches when both have it with the same hash and count.
///
/// # Arguments
///
/// * `ours` - the digest computed from L2.
/// * `theirs` - the reference digest, computed independently (by `tools/parity`).
///
/// # Returns
///
/// Every pattern of either digest, each with its [`Agreement`] and both entries; it passes only when every pattern
/// matches and there is at least one, so two empty digests do not pass.
#[must_use]
pub fn compare(ours: &Digest, theirs: &Digest) -> Parity {
  let mut patterns = BTreeMap::new();
  for name in ours.keys().chain(theirs.keys()) {
    if patterns.contains_key(name) {
      continue;
    }
    let (a, b) = (ours.get(name), theirs.get(name));
    let agreement = match (a, b) {
      (Some(a), Some(b)) if a == b => Agreement::Match,
      (Some(_), Some(_)) => Agreement::Differs,
      (Some(_), None) => Agreement::OnlyOurs,
      (None, _) => Agreement::OnlyTheirs,
    };
    patterns.insert(
      name.clone(),
      PatternParity {
        agreement,
        ours: a.cloned(),
        theirs: b.cloned(),
      },
    );
  }
  let matched = patterns.values().filter(|p| p.agreement == Agreement::Match).count() as u64;
  let mismatched = patterns.len() as u64 - matched;

  // Two empty digests agree on nothing: under the honesty rule that is no evidence of parity, so no pass.
  Parity {
    pass: mismatched == 0 && matched > 0,
    matched,
    mismatched,
    patterns,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A digest entry whose hash is `digit` 64 times.
  fn entry(digit: char, count: u64) -> PatternDigest {
    PatternDigest {
      blake3: digit.to_string().repeat(64),
      count,
    }
  }

  /// A digest of `(pattern, entry)` pairs.
  fn digest_of(entries: &[(&str, PatternDigest)]) -> Digest {
    entries
      .iter()
      .map(|(name, e)| ((*name).to_owned(), e.clone()))
      .collect()
  }

  #[test]
  fn every_pattern_of_either_side_is_classified_once() {
    let ours = digest_of(&[
      ("same", entry('a', 1)),
      ("hash", entry('b', 1)),
      ("count", entry('c', 1)),
      ("mine", entry('d', 1)),
    ]);
    let theirs = digest_of(&[
      ("same", entry('a', 1)),
      ("hash", entry('e', 1)),
      ("count", entry('c', 2)),
      ("yours", entry('f', 1)),
    ]);

    let parity = compare(&ours, &theirs);

    let agreements: Vec<(&str, Agreement)> = parity.patterns.iter().map(|(n, p)| (n.as_str(), p.agreement)).collect();
    assert_eq!(
      agreements,
      [
        ("count", Agreement::Differs),
        ("hash", Agreement::Differs),
        ("mine", Agreement::OnlyOurs),
        ("same", Agreement::Match),
        ("yours", Agreement::OnlyTheirs),
      ]
    );
    assert_eq!((parity.pass, parity.matched, parity.mismatched), (false, 1, 4));
    assert_eq!(parity.patterns["mine"].theirs, None);
    assert_eq!(parity.patterns["yours"].ours, None);
    assert_eq!(parity.patterns["count"].theirs, Some(entry('c', 2)));
  }

  #[test]
  fn identical_digests_pass_but_two_empty_ones_compare_nothing_and_do_not() {
    let one = digest_of(&[("x", entry('1', 3)), ("x#dims", entry('2', 1))]);

    assert!(compare(&one, &one).pass);
    assert_eq!(compare(&one, &one).matched, 2);
    let empty = compare(&Digest::new(), &Digest::new());
    assert!(!empty.pass && empty.patterns.is_empty());
    assert_eq!((empty.matched, empty.mismatched), (0, 0));
    assert!(!compare(&one, &Digest::new()).pass, "a missing reference is not a pass");
  }

  #[test]
  fn the_json_form_round_trips_and_ends_in_a_newline() -> Result<(), serde_json::Error> {
    let digest = digest_of(&[("b", entry('1', 3)), ("a", entry('2', 1))]);

    let text = to_json(&digest)?;

    assert_eq!(text.last(), Some(&b'\n'));
    assert!(
      text.windows(3).position(|w| w == b"\"a\"") < text.windows(3).position(|w| w == b"\"b\""),
      "sorted keys"
    );
    assert_eq!(serde_json::from_slice::<Digest>(&text)?, digest);
    Ok(())
  }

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
