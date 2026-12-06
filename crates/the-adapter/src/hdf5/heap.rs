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
mod tests;
