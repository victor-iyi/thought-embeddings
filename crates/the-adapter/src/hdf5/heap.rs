//! The global heap: where a variable-length attribute keeps its sequences.

use std::collections::HashMap;
use std::io::{Read, Seek};

use super::error::{Hdf5Error, Result};
use super::file::Hdf5File;
use super::io::{Cursor, to_usize};
use super::message::{Attribute, Dtype};

/// Global heap collections kept decoded, so every attribute of a file does not reread the same collection.
const MAX_HEAPS: usize = 64;

// The count is what bounds a real file's collections; the byte bound is for a forged file whose collections each
// claim megabytes.
/// The most bytes of global heap collections kept decoded (one larger collection is still kept while it is read).
const MAX_HEAP_BYTES: usize = 4 << 20;

/// The global heap collections a file's attributes were read from last.
#[derive(Default)]
pub(super) struct Heaps {
  /// The collections, by address (relative).
  collections: HashMap<u64, Collection>,
  /// Counts uses, so the least recently used collection is the one with the smallest tick.
  tick: u64,
  /// Bytes the collections hold between them.
  bytes: usize,
}

/// One decoded global heap collection: its bytes, copied once, and where each of its objects lies in them.
struct Collection {
  /// The collection's bytes after its header.
  body: Box<[u8]>,
  /// Each object's (index, first byte in `body`, length), sorted by index.
  objects: Vec<(u16, u32, u32)>,
  /// The tick of its last use.
  used: u64,
}

impl Collection {
  /// Decodes the collection whose `body` was read at absolute offset `at`, with `lengths`-byte object sizes.
  fn decode(body: &[u8], at: u64, lengths: u8) -> Result<Self> {
    let mut c = Cursor::new(body, at);
    let mut objects = Vec::new();

    while c.remaining() >= 8 + usize::from(lengths) {
      let index = c.u16()?;
      c.skip(6)?;

      let len = c.uint(lengths)?;

      // Object 0 is the collection's free space, which ends it.
      if index == 0 {
        break;
      }

      let start = body.len() - c.remaining();
      c.take(to_usize(len))?;
      c.align(8)?;

      let (Ok(start), Ok(len)) = (u32::try_from(start), u32::try_from(len)) else {
        return Err(Hdf5Error::malformed(at, "a global heap collection of 4 GiB or more"));
      };

      objects.push((index, start, len));
    }

    // Looked up by index. The sort is stable, so of two objects that claim one index the later one stays last.
    objects.sort_by_key(|&(index, ..)| index);

    Ok(Self {
      body: body.into(),
      objects,
      used: 0,
    })
  }

  /// The bytes of object `index`, if the collection has it (the last one, should two claim the index).
  fn object(&self, index: u32) -> Option<&[u8]> {
    let index = u16::try_from(index).ok()?;
    let after = self.objects.partition_point(|&(i, ..)| i <= index);
    let &(found, start, len) = self.objects.get(after.checked_sub(1)?)?;

    if found != index {
      return None;
    }

    self
      .body
      .get(to_usize(u64::from(start))..)?
      .get(..to_usize(u64::from(len)))
  }
}

impl Heaps {
  /// The collection at `address`, marked as just used, if it is kept.
  fn get(&mut self, address: u64) -> Option<&Collection> {
    self.tick += 1;

    let collection = self.collections.get_mut(&address)?;
    collection.used = self.tick;

    Some(collection)
  }

  /// Keeps `collection` as the one at `address`.
  ///
  /// It first drops the least recently used collections until the new one fits the bounds on their number and bytes.
  fn insert(&mut self, address: u64, mut collection: Collection) {
    let size = collection.body.len();

    while !self.collections.is_empty()
      && (self.collections.len() >= MAX_HEAPS || self.bytes.saturating_add(size) > MAX_HEAP_BYTES)
    {
      let oldest = self.collections.iter().min_by_key(|(_, c)| c.used).map(|(&at, _)| at);

      if let Some(dropped) = oldest.and_then(|at| self.collections.remove(&at)) {
        self.bytes -= dropped.body.len();
      }
    }

    self.tick += 1;
    collection.used = self.tick;
    self.bytes += size;
    self.collections.insert(address, collection);
  }
}

impl<R: Read + Seek> Hdf5File<R> {
  /// The sequences of a variable-length attribute, each as its raw bytes (`base` elements back to back).
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the attribute is not variable-length or a sequence is missing from its global heap
  /// collection; [`Hdf5Error::Io`] if the heap cannot be read.
  ///
  /// # Examples
  ///
  /// MATLAB lists a struct's field names in `MATLAB_fields`, one sequence of bytes per name:
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Dims, Struct, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let info = Value::Struct(Struct {
  ///   dims: Dims::row(1),
  ///   fields: vec!["subject".into(), "rate".into()],
  ///   values: vec![Value::Empty, Value::Empty],
  /// });
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("info", &info)], WriteOptions::default())?))?;
  /// let root = file.object(file.root())?;
  /// let info = file.child(root.as_group().expect("the root is a group"), "info")?.expect("the file holds it");
  /// let info = file.object(info)?;
  /// let fields = info.attribute("MATLAB_fields").expect("a struct lists its fields");
  ///
  /// assert_eq!(file.sequences(fields)?, [b"subject".to_vec(), b"rate".to_vec()]);
  /// assert_eq!(file.strings(fields)?, ["subject", "rate"], "the same, as text");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn sequences(&mut self, attribute: &Attribute) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(sequence_count(attribute, self.offsets));

    self.for_each_sequence(attribute, |bytes| out.push(bytes.to_vec()))?;

    Ok(out)
  }

  /// The sequences of a variable-length attribute of bytes, each as text (invalid UTF-8 replaced).
  ///
  /// What MATLAB's `MATLAB_fields` holds. See [`Hdf5File::sequences`] for an example.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::sequences`].
  pub fn strings(&mut self, attribute: &Attribute) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(sequence_count(attribute, self.offsets));

    self.for_each_sequence(attribute, |bytes| out.push(String::from_utf8_lossy(bytes).into_owned()))?;

    Ok(out)
  }

  /// Calls `visit` with the raw bytes of each sequence of a variable-length attribute, in order.
  ///
  /// The bytes are the global heap's own, lent for the call, so a caller builds what it keeps without a copy in
  /// between.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::sequences`].
  pub(crate) fn for_each_sequence(&mut self, attribute: &Attribute, mut visit: impl FnMut(&[u8])) -> Result<()> {
    let at = attribute.at();

    let Dtype::VarLen { base } = &attribute.dtype else {
      return Err(Hdf5Error::malformed(
        at,
        format!("attribute {} is not variable-length", attribute.name()),
      ));
    };

    let base = base.size(self.offsets);
    let pointer = attribute.dtype.size(self.offsets);

    for raw in attribute.data().chunks_exact(pointer) {
      let mut c = Cursor::new(raw, at);
      let len = to_usize(u64::from(c.u32()?));
      let collection = c.uint(self.offsets)?;
      let index = c.u32()?;

      if len == 0 {
        visit(&[]);

        continue;
      }

      let want = len.saturating_mul(base);

      let bytes = self
        .heap(collection)?
        .object(index)
        .ok_or_else(|| Hdf5Error::malformed(collection, format!("global heap object {index} missing")))?
        .get(..want)
        .ok_or_else(|| Hdf5Error::malformed(collection, format!("global heap object {index} shorter than {want}")))?;

      visit(bytes);
    }

    Ok(())
  }

  /// The decoded global heap collection at `address` (relative), read on first use.
  fn heap(&mut self, address: u64) -> Result<&Collection> {
    if !self.heaps.collections.contains_key(&address) {
      let at = self.absolute(address, address)?;
      let head_len = 8 + u64::from(self.lengths);
      let head = self.reader.bytes_ref(at, head_len)?;
      let mut c = Cursor::new(head, at);
      c.expect(*b"GCOL", "global heap collection")?;
      c.skip(4)?;

      let size = c.uint(self.lengths)?;
      let lengths = self.lengths;
      let body = self.reader.bytes_ref(at + head_len, size.saturating_sub(head_len))?;

      self
        .heaps
        .insert(address, Collection::decode(body, at + head_len, lengths)?);
    }

    self
      .heaps
      .get(address)
      .ok_or_else(|| Hdf5Error::malformed(address, "global heap collection missing"))
  }
}

/// How many sequences a variable-length `attribute` holds, in a file of `offsets`-byte addresses.
fn sequence_count(attribute: &Attribute, offsets: u8) -> usize {
  attribute.data().len() / attribute.dtype.size(offsets).max(1)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A global heap collection body.
  ///
  /// For each (index, bytes), the object's 16-byte header, its bytes, and padding to 8 bytes; then the free-space
  /// object that ends it.
  fn body(objects: &[(u16, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();

    for &(index, bytes) in objects {
      out.extend_from_slice(&index.to_le_bytes());
      out.extend_from_slice(&[1, 0, 0, 0, 0, 0]);
      out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
      out.extend_from_slice(bytes);
      out.resize(out.len().next_multiple_of(8), 0);
    }

    out.extend_from_slice(&[0; 16]);

    out
  }

  /// A collection of one object, `size` bytes of body in all.
  fn collection(size: usize) -> Collection {
    let payload = vec![7; size - 32];

    Collection::decode(&body(&[(1, &payload)]), 0, 8).unwrap_or_else(|e| panic!("{e}"))
  }

  #[test]
  fn a_collection_keeps_its_bytes_once_and_finds_each_object_by_its_index() {
    let bytes = body(&[(3, b"gamma"), (1, b"alpha"), (2, b"")]);
    let collection = Collection::decode(&bytes, 0, 8).unwrap_or_else(|e| panic!("{e}"));

    assert_eq!(
      collection.body.len(),
      bytes.len(),
      "one copy of the body, no copy per object"
    );

    assert_eq!(collection.object(1), Some(&b"alpha"[..]));
    assert_eq!(collection.object(2), Some(&b""[..]));
    assert_eq!(collection.object(3), Some(&b"gamma"[..]));
    assert_eq!(collection.object(4), None, "no such object");
    assert_eq!(collection.object(0), None, "object 0 is the free space");

    let twice = Collection::decode(&body(&[(1, b"first"), (1, b"second")]), 0, 8).unwrap_or_else(|e| panic!("{e}"));

    assert_eq!(twice.object(1), Some(&b"second"[..]), "the later of two with one index");
    assert_eq!(collection.object(70_000), None, "an index a collection cannot hold");
  }

  #[test]
  fn an_object_that_runs_past_its_collection_is_malformed() {
    let mut bytes = body(&[(1, b"alpha")]);
    bytes[8..16].copy_from_slice(&1000_u64.to_le_bytes());

    assert!(matches!(
      Collection::decode(&bytes, 0, 8),
      Err(Hdf5Error::Malformed { .. })
    ));
  }

  #[test]
  fn the_least_recently_used_collection_is_the_one_dropped_when_the_cache_is_full() {
    let mut heaps = Heaps::default();

    for address in 0..MAX_HEAPS as u64 {
      heaps.insert(address, collection(64));
    }

    // Collection 0 is used again, so collection 1 is now the one used longest ago.
    assert!(heaps.get(0).is_some());

    heaps.insert(1000, collection(64));

    assert_eq!(heaps.collections.len(), MAX_HEAPS);
    assert!(heaps.get(0).is_some(), "used just before the cache overflowed");
    assert!(heaps.get(1).is_none(), "the least recently used one went");
    assert!(heaps.get(2).is_some(), "and only that one");
    assert!(heaps.get(1000).is_some());
  }

  #[test]
  fn the_kept_collections_stay_under_the_byte_bound_but_the_newest_is_always_kept() {
    let mut heaps = Heaps::default();
    let third = (MAX_HEAP_BYTES / 3).next_multiple_of(8) - 8;

    for address in 0..5 {
      heaps.insert(address, collection(third));

      assert!(heaps.bytes <= MAX_HEAP_BYTES, "{} bytes kept", heaps.bytes);
    }

    assert_eq!(heaps.collections.len(), 3);
    assert!(
      heaps.get(0).is_none() && heaps.get(1).is_none(),
      "the oldest went first"
    );

    // One collection larger than the whole bound replaces everything, and is kept: its reader borrows from it.
    heaps.insert(9, collection(2 * MAX_HEAP_BYTES));

    assert_eq!(heaps.collections.len(), 1);
    assert_eq!(heaps.bytes, 2 * MAX_HEAP_BYTES);
    assert!(heaps.get(9).is_some());
  }
}
