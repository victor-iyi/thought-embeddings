//! Per-pattern BLAKE3 digests of a file's values, computed from its L2 artifact, and their comparison with the
//! digests `tools/parity` computes from the `.mat` with scipy.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zte_store::Cancel;

use super::l2::L2File;
use super::layout::{EtKind, SegmentKind, Source, kind, node, segment, sentence};
use crate::error::IngestError;
use crate::mat::{ArrayClass, NumericClass};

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
/// # Errors
///
/// Only if `serde_json` fails to serialize, which a [`Digest`] of strings and counts does not.
pub fn to_json(digest: &Digest) -> Result<Vec<u8>, serde_json::Error> {
  let mut text = serde_json::to_vec_pretty(digest)?;
  text.push(b'\n');

  Ok(text)
}

#[derive(Default)]
struct Pattern {
  hasher: blake3::Hasher,
  count: u64,
}

impl Pattern {
  fn tag(&mut self, name: &str, dims: &[u32]) {
    self.hasher.update(&(name.len() as u64).to_le_bytes());
    self.hasher.update(name.as_bytes());
    self.dims(dims);
  }

  fn dims(&mut self, dims: &[u32]) {
    self.hasher.update(&(dims.len() as u64).to_le_bytes());
    for &d in dims {
      self.hasher.update(&u64::from(d).to_le_bytes());
    }
  }
}

// Polled this often while digesting: a file has about a million values, so a cancel lands within milliseconds.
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
/// # Errors
///
/// [`IngestError::Layout`] if the artifact does not hold together (tables of the wrong shape, an id or
/// range out of bounds), and a cancellation error (see [`IngestError::is_cancelled`]) if `cancel` fires.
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
      let units = data(l2, row, *kinds)?;
      check_len(l2, units.len(), numel, 2, row)?;
      text.clear();
      text.extend(
        char::decode_utf16(units.as_chunks::<2>().0.iter().map(|&unit| u16::from_le_bytes(unit)))
          .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)),
      );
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
    let real = data(l2, row, *kinds)?;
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

fn finish(pattern: &Pattern) -> PatternDigest {
  PatternDigest {
    blake3: pattern.hasher.finalize().to_hex().to_string(),
    count: pattern.count,
  }
}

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

/// A leaf's data bytes, wherever its source keeps them; one contiguous slice, or a prefix slice's two parts joined.
fn data<'a>(
  l2: &'a L2File,
  row: &[u32; node::WIDTH],
  kinds: [u8; kind::WIDTH],
) -> Result<std::borrow::Cow<'a, [u8]>, IngestError> {
  let reference = row[node::REF];
  let source = Source::from_code(kinds[kind::SOURCE]).ok_or_else(|| l2.layout("unknown source code".into()))?;
  let segment_row = |l2: &'a L2File| {
    l2.segments()?
      .get(reference as usize)
      .ok_or_else(|| l2.layout(format!("segment {reference} out of range")))
  };

  Ok(match source {
    Source::None => std::borrow::Cow::Borrowed(&[][..]),
    Source::Block => std::borrow::Cow::Borrowed(l2.block(reference)?),
    Source::Sentence => {
      let s = l2
        .sentences()?
        .get(reference as usize)
        .ok_or_else(|| l2.layout(format!("sentence {reference} out of range")))?;
      std::borrow::Cow::Borrowed(l2.eeg_bytes(s[sentence::EEG_START], s[sentence::ROWS])?)
    }
    Source::Segment => {
      let s = segment_row(l2)?;
      let count = |column: usize| u64::try_from(s[column]).unwrap_or(0);
      match SegmentKind::from_code(s[segment::KIND]) {
        Some(SegmentKind::Slice) => {
          std::borrow::Cow::Borrowed(l2.eeg_bytes(count(segment::START), count(segment::ROWS_IN))?)
        }
        Some(SegmentKind::Own) => {
          std::borrow::Cow::Borrowed(l2.eeg_own_bytes(count(segment::OWN_START), count(segment::OWN_ROWS))?)
        }
        Some(SegmentKind::PrefixSlice) => {
          let mut joined = l2.eeg_bytes(count(segment::START), count(segment::ROWS_IN))?.to_vec();
          joined.extend_from_slice(l2.eeg_own_bytes(count(segment::OWN_START), count(segment::OWN_ROWS))?);
          std::borrow::Cow::Owned(joined)
        }
        _ => return Err(l2.layout(format!("segment {reference} holds no samples"))),
      }
    }
    Source::Et => {
      let s = segment_row(l2)?;
      if EtKind::from_code(s[segment::ET_KIND]) != Some(EtKind::Samples) {
        return Err(l2.layout(format!("segment {reference} holds no eye tracking")));
      }
      let count = |column: usize| u64::try_from(s[column]).unwrap_or(0);
      std::borrow::Cow::Borrowed(l2.et_bytes(count(segment::ET_START), count(segment::ET_ROWS))?)
    }
  })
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

/// The outcome of comparing an L2 digest with an independent reference digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parity {
  /// Whether every pattern matches.
  pub pass: bool,
  /// Patterns that match.
  pub matched: u64,
  /// Patterns that do not.
  pub mismatched: u64,
  /// Every pattern of either side.
  pub patterns: BTreeMap<String, PatternParity>,
}

/// Compares two digests pattern by pattern.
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

  Parity {
    pass: mismatched == 0,
    matched,
    mismatched,
    patterns,
  }
}
