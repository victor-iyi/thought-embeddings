//! Per-pattern BLAKE3 digests of a file's values, computed from its L2 artifact.
//!
//! The parity check compares them with the digests `tools/parity` computes from the `.mat` file, with scipy (ZuCo 1.0)
//! or h5py (ZuCo 2.0).
//!
//! [`digest()`] computes a [`Digest`] from an [`L2File`] alone. [`the_adapter::parity`] writes it as JSON and compares
//! two of them. Each pattern has its own hasher, fed that pattern's values in file order. So the patterns are hashed
//! side by side on the pool, and the digest is the same for any number of threads.
//!
//! # Examples
//!
//! Two sentences with the same text: both values feed one pattern's hasher.
//!
//! ```
//! use the_data::zuco::digest;
//! use the_data::zuco::testing::{parsed, structure, text};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let sentences = structure(&["content"], vec![vec![text("One.")], vec![text("One.")]]);
//! let l2 = parsed(&ZUCO1, &sentences, work.path())?;
//!
//! let digest = digest(&l2, &the_store::Cancel::new())?;
//! assert_eq!(digest["sentenceData.content"].count, 2, "two char values fed one hasher");
//! assert_eq!(digest["sentenceData#dims"].count, 1, "the root struct's dims");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(test)]
mod tests;

use rayon::prelude::*;
use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass, decode_utf16_le};
use the_adapter::parity::{Digest, PatternDigest};
use the_store::Cancel;

use super::l2::L2File;
use super::layout::{Frame, kind, node};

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

// The size below which BLAKE3's documentation finds hashing on several threads slower than on one.
/// Shortest value hashed on every core.
const PARALLEL_MIN: usize = 128 << 10;

// One value can be a whole sentence's EEG, most of the artifact's bytes. Hashed in pieces with a poll between them, a
// fired flag is seen after at most one piece, not after the value's end. A power of two, so every piece but the last
// ends on a BLAKE3 chunk and subtree boundary and the pieces hash as fast as the whole; the hash is the same either way.
/// Bytes of one value hashed between two cancellation polls.
const PIECE: usize = 4 << 20;

/// A cancellation poll: `Ok` to go on, the cancellation error to stop.
type Poll<'a> = &'a (dyn Fn() -> Result<(), IngestError> + Sync);

impl Pattern {
  /// Feeds a value's data `bytes`, on every core when they are long enough to gain from it (a sentence's EEG, say).
  ///
  /// Long data goes in pieces of [`PIECE`] bytes, with `poll` called before every piece after the first.
  ///
  /// # Errors
  ///
  /// What `poll` returns; the pieces before it are fed, the rest are not.
  fn data(&mut self, bytes: &[u8], poll: Poll<'_>) -> Result<(), IngestError> {
    for (index, piece) in bytes.chunks(PIECE).enumerate() {
      if index > 0 {
        poll()?;
      }

      if piece.len() >= PARALLEL_MIN {
        self.hasher.update_rayon(piece);
      } else {
        self.hasher.update(piece);
      }
    }

    Ok(())
  }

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

/// Why one pattern's digest stopped: the fields-index row it stopped at, and the error.
type Failure = (usize, IngestError);

/// The two digests of one path: its leaves', and `#dims` for its containers; `None` for one no value fed.
type Slots = [Option<Pattern>; 2];

/// Computes the digest of every value in the L2 artifact `l2`.
///
/// The digest is defined on MATLAB values, so two readers that agree on every value agree on every digest:
///
/// 1. Values are visited depth-first, in file order: struct elements column-major, fields in the struct's own order,
///    cell items column-major. This is the order of the fields index.
/// 2. Each value has a path pattern, such as `sentenceData.word.rawEEG{}`. Each pattern owns one hasher and one
///    count.
/// 3. A struct or cell with at least one element feeds its dims record into `<pattern>#dims`. Then its children feed
///    theirs.
/// 4. Any other value feeds its tag, its dims record, then its data.
///    - The tag is a u64 little-endian length, then the ASCII class name: `double` .. `uint64`, `logical`, `char`, or
///      `empty` for any value with zero elements. A zero-byte `[]` reads as `1 x 0`.
///    - The dims record is a u64 count, then each dim as u64, little-endian.
///    - Numbers are fed in the class's type, little-endian, column-major: a complex value's real part, then its
///      imaginary part. Logicals are one byte each, 0 or 1. Chars are their UTF-8 text in column-major order (lone
///      surrogates as U+FFFD), prefixed by its u64 byte length.
/// 5. The digest is `{pattern: {"blake3": hex, "count": values fed}}`. As JSON it has sorted keys, two-space
///    indentation and a trailing newline.
///
/// Both frames of value blocks are decompressed. `cancel` is polled before every value and every 4 MiB of a long
/// value's data, so a fired flag stops the digest after at most one piece of hashing on each thread.
///
/// # Errors
///
/// [`IngestError::Layout`] if the artifact does not hold together: an id or range out of bounds, or a value whose
/// bytes do not fill its dims. Which error comes back does not depend on the number of threads. It is the first row
/// whose path id no pattern has, found before anything is hashed; else the error of the first bad value in file
/// order. A cancellation error (see [`IngestError::is_cancelled`]) if `cancel` fires.
pub fn digest(l2: &L2File, cancel: &Cancel) -> Result<Digest, IngestError> {
  cancel.check()?;

  let rows = ByPath::of(l2)?;

  // Every frame that holds a block is read by some value. Read each once, here, before the patterns fan out: threads
  // that met an unread frame together would each decompress it.
  for frame in Frame::ALL {
    if l2.has_blocks(frame) {
      l2.inflate(frame)?;
    }
  }

  let poll = || cancel.check().map_err(IngestError::from);
  let patterns = fan_out(l2.patterns().len(), |path| digest_path(l2, rows.of_path(path), &poll));

  // A fired flag wins over whatever a pattern stopped at meanwhile.
  cancel.check()?;

  let mut digest = Digest::new();

  for (name, [leaf, dims]) in l2.patterns().iter().zip(patterns?) {
    if let Some(p) = leaf {
      digest.insert(name.clone(), finish(&p));
    }

    if let Some(p) = dims {
      digest.insert(format!("{name}#dims"), finish(&p));
    }
  }

  Ok(digest)
}

/// The fields-index rows of every path, each path's in file order.
struct ByPath {
  /// Where each path's rows start in `rows`, and one past the last path's end.
  starts: Vec<usize>,
  /// Row indexes, grouped by path.
  rows: Vec<u32>,
}

impl ByPath {
  /// Groups the fields-index rows of `l2` by path, in two passes: count, then fill.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] for the first row whose path id no pattern has, or an index of more rows than a row id
  /// can name.
  fn of(l2: &L2File) -> Result<Self, IngestError> {
    let nodes = l2.nodes();
    let mut starts = vec![0; l2.patterns().len() + 1];

    if u32::try_from(nodes.len()).is_err() {
      return Err(l2.layout(format!("{} index rows are more than a row id can name", nodes.len())));
    }

    for row in nodes {
      let path = row[node::PATH] as usize;

      // Counted one slot up, so the running sum below leaves each path's start in its own slot.
      let count = path
        .checked_add(1)
        .and_then(|slot| starts.get_mut(slot))
        .ok_or_else(|| l2.layout(format!("path id {path} out of range")))?;

      *count += 1;
    }

    for path in 1..starts.len() {
      starts[path] += starts[path - 1];
    }

    let mut next = starts.clone();
    let mut rows = vec![0; nodes.len()];

    for (index, row) in (0_u32..).zip(nodes) {
      let slot = &mut next[row[node::PATH] as usize];
      rows[*slot] = index;
      *slot += 1;
    }

    Ok(Self { starts, rows })
  }

  /// The rows of path `path`, in file order; none for a path beyond the last.
  fn of_path(&self, path: usize) -> &[u32] {
    match (self.starts.get(path), self.starts.get(path + 1)) {
      (Some(&start), Some(&end)) => &self.rows[start..end],
      _ => &[],
    }
  }
}

// One task per index, however few: the patterns differ widely in bytes (a sentence's EEG against a word's text), and
// a task that held several would keep a small pattern waiting behind a large one.
/// Runs `work` for every index below `count` on the pool; returns the results in index order.
///
/// # Errors
///
/// The failure at the lowest row, whichever task met its failure first and whatever the number of threads.
fn fan_out<T: Send>(
  count: usize,
  work: impl Fn(usize) -> Result<T, Failure> + Send + Sync,
) -> Result<Vec<T>, IngestError> {
  let results: Vec<Result<T, Failure>> = (0..count).into_par_iter().with_max_len(1).map(work).collect();

  let mut done = Vec::with_capacity(count);
  let mut first: Option<Failure> = None;

  for result in results {
    match result {
      Ok(value) => done.push(value),
      Err(failure) if first.as_ref().is_none_or(|(row, _)| failure.0 < *row) => first = Some(failure),
      Err(_) => {}
    }
  }

  match first {
    Some((_, error)) => Err(error),
    None => Ok(done),
  }
}

// One poll per value is one atomic load, nothing beside hashing the value; a poll every so many values would let a
// pattern of few long values (a sentence's EEG) run to its end.
/// Feeds the values at `rows` (one path's fields-index rows, in file order) of `l2` to that path's two hashers,
/// calling `poll` before every value and between the pieces of a long one.
fn digest_path(l2: &L2File, rows: &[u32], poll: Poll<'_>) -> Result<Slots, Failure> {
  let (nodes, kinds) = (l2.nodes(), l2.kinds());
  let mut slots = Slots::default();
  let mut text = String::new();

  for &index in rows {
    let index = index as usize;
    poll().map_err(|error| (index, error))?;

    let (Some(row), Some(kinds)) = (nodes.get(index), kinds.get(index)) else {
      return Err((index, l2.layout(format!("row {index} out of range"))));
    };

    feed(l2, row, *kinds, &mut slots, &mut text, poll).map_err(|error| (index, error))?;
  }

  Ok(slots)
}

/// Feeds one value (its fields-index `row` and `kinds` row) to its path's hashers `slots`, calling `poll` between the
/// pieces of long data; `text` is scratch for a char value's UTF-8.
fn feed(
  l2: &L2File,
  row: &[u32; node::WIDTH],
  kinds: [u8; kind::WIDTH],
  slots: &mut Slots,
  text: &mut String,
  poll: Poll<'_>,
) -> Result<(), IngestError> {
  let path = row[node::PATH];
  let dims = l2.dims_of(row)?;
  let class = kinds[kind::CLASS];

  if class == 0 || dims.contains(&0) {
    let pattern = slots[0].get_or_insert_with(Pattern::default);
    pattern.tag("empty", if class == 0 { &EMPTY_DIMS } else { dims });
    pattern.count += 1;

    return Ok(());
  }

  if class == ArrayClass::Cell.code() || class == ArrayClass::Struct.code() {
    let pattern = slots[1].get_or_insert_with(Pattern::default);
    pattern.dims(dims);
    pattern.count += 1;

    return Ok(());
  }

  let numel = dims
    .iter()
    .try_fold(1_usize, |n, &d| n.checked_mul(d as usize))
    .ok_or_else(|| l2.layout(format!("dims {dims:?} of path {path} overflow")))?;

  let pattern = slots[0].get_or_insert_with(Pattern::default);
  pattern.count += 1;

  if class == ArrayClass::Char.code() {
    let units = l2.value_bytes(row, kinds)?;
    check_len(l2, units.len(), numel, 2, row)?;
    text.clear();
    decode_utf16_le(units, text);
    pattern.tag("char", dims);
    pattern.hasher.update(&(text.len() as u64).to_le_bytes());

    return pattern.data(text.as_bytes(), poll);
  }

  let numeric = NumericClass::from_code(class).ok_or_else(|| l2.layout(format!("unknown class code {class}")))?;
  let logical = kinds[kind::FLAGS] & kind::LOGICAL != 0;

  let (name, size) = if logical {
    ("logical", 1)
  } else {
    (numeric.name(), numeric.data_type().size().unwrap_or(1))
  };

  pattern.tag(name, dims);

  let real = l2.value_bytes(row, kinds)?;
  check_len(l2, real.len(), numel, size, row)?;
  pattern.data(real, poll)?;

  if kinds[kind::FLAGS] & kind::COMPLEX != 0 {
    let imag = l2.block(row[node::AUX])?;
    check_len(l2, imag.len(), numel, size, row)?;
    pattern.data(imag, poll)?;
  }

  Ok(())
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
