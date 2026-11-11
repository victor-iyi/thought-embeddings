//! A reader for the subset of HDF5 that MATLAB's `-v7.3` MAT files use, with no C library.
//!
//! MATLAB writes its v7.3 files with HDF5 1.8's default ("earliest") format: a version 0 superblock after a 512-byte
//! user block, version 1 object headers, groups as symbol tables (a version 1 B-tree of symbol nodes and a local heap
//! of names), datasets compact, contiguous or chunked (a version 1 B-tree of chunks, deflated and optionally
//! shuffled), little-endian integers and IEEE floats, object references, and attributes whose variable-length
//! strings live in the global heap. [`Hdf5File`] reads exactly that; any other well-formed structure is a typed
//! [`Hdf5Error::Unsupported`], never a guess, and every length is checked against its block and the file.
//!
//! [`crate::mat73`] builds MATLAB values on top of it.
//!
//! # Examples
//!
//! A MAT v7.3 file written in memory by the `testing` writer, read at the HDF5 level:
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::hdf5::{Hdf5File, ObjectKind};
//! use the_adapter::mat::{Data, Numeric, Value};
//! use the_adapter::mat73::testing::{WriteOptions, write_mat73};
//!
//! let value = Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0, 2.0, 3.0])));
//! let bytes = write_mat73(&[("v", &value)], WriteOptions::default())?;
//!
//! let mut file = Hdf5File::open(Cursor::new(bytes))?;
//! let root = file.object(file.root())?;
//! let ObjectKind::Group(group) = root.kind else { panic!("the root is a group") };
//! let members = file.members(&group)?;
//! assert_eq!(members.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["v"]);
//!
//! let v = file.object(members[0].1)?;
//! assert_eq!(v.attribute("MATLAB_class").and_then(|a| a.text()).as_deref(), Some("double"));
//! let ObjectKind::Dataset(dataset) = &v.kind else { panic!("v is a dataset") };
//! assert_eq!(dataset.space.shape, [3, 1], "HDF5 lists MATLAB's dims in reverse");
//! assert_eq!(file.read(dataset)?.len(), 24);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod error;
mod io;
mod message;

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek};
use std::num::NonZero;

use flate2::{Decompress, FlushDecompress, Status};

pub use error::{Hdf5Error, Result};
pub use message::{Attribute, Dtype, Filter, Layout, Shape, Space};

use crate::mat::Element;
use io::{Cursor, Reader, to_usize};

/// The superblock signature.
const SIGNATURE: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

/// Object-header message types this reader interprets; every other type is skipped.
mod msg {
  /// Dataspace.
  pub const SPACE: u16 = 0x0001;
  /// Datatype.
  pub const DTYPE: u16 = 0x0003;
  /// Data layout.
  pub const LAYOUT: u16 = 0x0008;
  /// Filter pipeline.
  pub const FILTERS: u16 = 0x000b;
  /// Attribute.
  pub const ATTRIBUTE: u16 = 0x000c;
  /// Object header continuation.
  pub const CONTINUATION: u16 = 0x0010;
  /// Symbol table (an old-style group).
  pub const SYMBOL_TABLE: u16 = 0x0011;
  /// Link (a new-style group's member).
  pub const LINK: u16 = 0x0006;
  /// Attribute info: attributes stored densely, outside the header.
  pub const ATTRIBUTE_INFO: u16 = 0x0015;
  /// Flag bit: a reader that does not understand the message must fail.
  pub const FAIL_IF_UNKNOWN: u8 = 0x80;
}

// Far beyond any real file's; a forged B-tree or continuation chain stops here instead of looping.
/// The deepest B-tree and the longest continuation chain followed.
const MAX_DEPTH: usize = 64;

// A deflate bomb inside a chunk, or a forged shape, is refused before it allocates more than this.
/// The largest dataset this reader decodes, in bytes.
pub const MAX_DATASET_BYTES: u64 = 4 << 30;

/// Global heap collections kept decoded, so every attribute of a file does not reread the same collection.
const MAX_HEAPS: usize = 64;

// Stored chunks are read in file order, then inflated together; a dataset whose chunks claim more is inflated in
// several batches, so a forged B-tree of huge chunks holds no more than this (plus one chunk) at once.
/// The most stored chunk bytes held at once for inflating.
const RAW_BATCH: usize = 32 << 20;

// A thread costs tens of microseconds to start, so only a batch that inflates for much longer than that is worth
// splitting; a few small chunks are inflated on the calling thread.
/// The fewest inflated bytes a batch of chunks needs before it is inflated on several threads.
const PARALLEL_FROM: usize = 1 << 20;

// A bound per file, not per process: with several files parsed at once (the engine runs one per job) up to 8 x jobs
// inflate threads may run. Only a batch of at least `PARALLEL_FROM` bytes starts them, and they end with the batch.
/// The most threads one dataset's chunks are inflated on.
const MAX_THREADS: usize = 8;

/// One object: its attributes and whether it is a group or a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
  /// Its address (relative to the superblock's base), as references and links name it.
  pub address: u64,
  /// Its attributes, in header order.
  pub attributes: Vec<Attribute>,
  /// What it is.
  pub kind: ObjectKind,
}

impl Object {
  /// The attribute named `name`, if the object has it.
  #[must_use]
  pub fn attribute(&self, name: &str) -> Option<&Attribute> {
    self.attributes.iter().find(|a| a.name() == name)
  }
}

/// A group or a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectKind {
  /// A group stored as a symbol table.
  Group(Group),
  /// A dataset.
  Dataset(Dataset),
}

/// An old-style group: a B-tree of symbol nodes and the local heap holding its member names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Group {
  /// The B-tree's root node (relative address).
  btree: u64,
  /// The local heap (relative address).
  heap: u64,
}

/// A dataset: its shape, element type and where its data is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dataset {
  /// Its dataspace (HDF5 order: slowest dimension first).
  pub space: Space,
  /// Its element type.
  pub dtype: Dtype,
  /// Where its raw data is.
  pub layout: Layout,
  /// Its filter pipeline, in write order.
  pub filters: Vec<Filter>,
  /// Its header's absolute file offset, for errors.
  at: u64,
}

/// An open HDF5 file read through a bounded metadata cache.
pub struct Hdf5File<R> {
  /// The source.
  reader: Reader<R>,
  /// The absolute offset every address is relative to (the superblock's base address).
  base: u64,
  /// Bytes per address.
  offsets: u8,
  /// Bytes per length.
  lengths: u8,
  /// The root group's object header (relative address).
  root: u64,
  /// Decoded global heap collections: object index -> bytes, by collection address.
  heaps: HashMap<u64, HashMap<u16, Vec<u8>>>,
  /// The threads one dataset's chunks may be inflated on.
  threads: usize,
  /// Reused across reads, so a parse allocates its working buffers once.
  scratch: Scratch,
}

/// Buffers and state one read uses and the next reuses.
#[derive(Default)]
struct Scratch {
  /// The (absolute offset, length) of each block of the object header being read.
  header_blocks: Vec<(u64, u64)>,
  /// The B-tree nodes the current traversal has visited.
  seen: HashSet<u64>,
  /// One inflater per thread, reset per chunk.
  inflaters: Vec<Decompress>,
  /// Stored bytes of the chunks waiting to be inflated together; at most [`RAW_BATCH`] plus one chunk.
  raw: Vec<u8>,
  /// The chunks waiting in `raw`.
  pending: Vec<Pending>,
  /// One stored chunk that is placed by copying.
  chunk_raw: Vec<u8>,
  /// One decoded chunk that is placed by copying.
  chunk: Vec<u8>,
  /// The inflated, still shuffled, bytes of one chunk.
  shuffled: Vec<u8>,
}

/// A stored chunk waiting to be inflated into its rows of the dataset.
#[derive(Debug, Clone, Copy)]
struct Pending {
  /// Where its rows start in the dataset's bytes.
  dst: usize,
  /// Where its stored bytes start in [`Scratch::raw`].
  raw: usize,
  /// How many stored bytes it has.
  len: usize,
  /// Its absolute file offset, for errors.
  at: u64,
}

/// What undoing one chunk's filters takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pipeline {
  /// Nothing: the stored bytes are the data.
  Plain,
  /// Inflating.
  Deflate,
  /// Unshuffling elements of this many bytes.
  Shuffle(usize),
  /// Inflating, then unshuffling elements of this many bytes.
  DeflateShuffle(usize),
  /// Any other combination, undone filter by filter.
  Other,
}

/// What undoing `filters` takes for a chunk whose filter mask is `mask` (bit `i` skips filter `i`).
fn pipeline(filters: &[Filter], mask: u32) -> Pipeline {
  let mut active = filters
    .iter()
    .enumerate()
    .rev()
    .filter(|&(index, _)| !masked(mask, index))
    .map(|(_, &filter)| filter)
    // A shuffle of one-byte elements changes nothing.
    .filter(|filter| !matches!(filter, Filter::Shuffle(size) if *size <= 1));

  match (active.next(), active.next(), active.next()) {
    (None, ..) => Pipeline::Plain,
    (Some(Filter::Deflate), None, _) => Pipeline::Deflate,
    (Some(Filter::Shuffle(size)), None, _) => Pipeline::Shuffle(size),
    (Some(Filter::Deflate), Some(Filter::Shuffle(size)), None) => Pipeline::DeflateShuffle(size),
    _ => Pipeline::Other,
  }
}

/// Whether `mask` skips filter `index` (a mask has 32 bits; a later filter is never skipped).
fn masked(mask: u32, index: usize) -> bool {
  u32::try_from(index)
    .ok()
    .and_then(|i| 1_u32.checked_shl(i))
    .is_some_and(|bit| mask & bit != 0)
}

/// The absolute file offset of relative address `address` from a file whose base is `base`, or a
/// [`Hdf5Error::Malformed`] at `at` if it overflows.
fn absolute(base: u64, address: u64, at: u64) -> Result<u64> {
  base
    .checked_add(address)
    .ok_or_else(|| Hdf5Error::malformed(at, format!("address {address} overflows")))
}

/// What an object header's messages say, gathered as they are read.
#[derive(Default)]
struct Parts {
  /// The dataspace message.
  space: Option<Space>,
  /// The datatype message.
  dtype: Option<Dtype>,
  /// The data layout message.
  layout: Option<Layout>,
  /// The filter pipeline message.
  filters: Vec<Filter>,
  /// The symbol table message.
  group: Option<Group>,
  /// The attribute messages, in order.
  attributes: Vec<Attribute>,
}

impl Parts {
  /// Takes in one message of type `kind` with `flags`, its body `body` read at absolute offset `body_at`.
  fn message(&mut self, kind: u16, flags: u8, body: &[u8], body_at: u64, (offsets, lengths): (u8, u8)) -> Result<()> {
    let mut c = Cursor::new(body, body_at);

    // Bit 1: the message is shared (stored once elsewhere); MATLAB's files share none.
    if flags & 0b10 != 0 && matches!(kind, msg::SPACE | msg::DTYPE | msg::FILTERS | msg::ATTRIBUTE) {
      return Err(Hdf5Error::unsupported(
        body_at,
        format!("shared message of type {kind}"),
      ));
    }

    match kind {
      msg::SPACE => self.space = Some(message::space(&mut c, lengths)?),
      msg::DTYPE => self.dtype = Some(message::dtype(&mut c)?),
      msg::LAYOUT => self.layout = Some(message::layout(&mut c, offsets, lengths)?),
      msg::FILTERS => self.filters = message::filters(&mut c)?,
      msg::ATTRIBUTE => self.attributes.push(message::attribute(&mut c, offsets, lengths)?),
      msg::SYMBOL_TABLE => {
        self.group = Some(Group {
          btree: c.uint(offsets)?,
          heap: c.uint(offsets)?,
        });
      }
      msg::LINK => return Err(Hdf5Error::unsupported(body_at, "a new-style group (link messages)")),
      // Dense attributes would be dropped silently, and a message marked fail-if-unknown must not be skipped.
      msg::ATTRIBUTE_INFO => return Err(Hdf5Error::unsupported(body_at, "dense attribute storage")),
      other if flags & msg::FAIL_IF_UNKNOWN != 0 => {
        return Err(Hdf5Error::unsupported(
          body_at,
          format!("message type {other} marked fail-if-unknown"),
        ));
      }
      _ => {}
    }

    Ok(())
  }

  /// The object the messages describe: a group or a dataset.
  fn into_object(self, address: u64, at: u64) -> Result<Object> {
    let kind = match (self.group, self.space, self.dtype, self.layout) {
      (Some(group), ..) => ObjectKind::Group(group),
      (None, Some(space), Some(dtype), Some(layout)) => ObjectKind::Dataset(Dataset {
        space,
        dtype,
        layout,
        filters: self.filters,
        at,
      }),
      _ => {
        return Err(Hdf5Error::malformed(
          at,
          "an object header that is neither a group nor a dataset",
        ));
      }
    };

    Ok(Object {
      address,
      attributes: self.attributes,
      kind,
    })
  }
}

impl<R: Read + Seek> Hdf5File<R> {
  /// Opens an HDF5 file: finds its superblock (at 0, 512, 1024, ...) and reads it.
  ///
  /// Only what the parse needs is read, as [`Hdf5File::open_with`] with `in_order = false` reads it.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::NotHdf5`] if no superblock signature is found, [`Hdf5Error::Unsupported`] for a superblock version
  /// other than 0 or 1, [`Hdf5Error::Io`] or [`Hdf5Error::Malformed`] if it cannot be read.
  pub fn open(source: R) -> Result<Self> {
    Self::open_with(source, false)
  }

  /// Opens an HDF5 file as [`Hdf5File::open`] does, choosing whether the source is read in order.
  ///
  /// # Arguments
  ///
  /// * `source` - The file.
  /// * `in_order` - Whether every read past the bytes read so far first reads the gap before it, so a source that
  ///   fingerprints its bytes while they are read in order (the engine's hashing [`crate::Source`]) has seen every
  ///   byte up to the last one the parse reached. Pass `false` when nothing fingerprints the source: the parse then
  ///   reads only what it needs, about half what an in-order parse reads. The values read are the same either way.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::open`].
  pub fn open_with(source: R, in_order: bool) -> Result<Self> {
    let mut reader = Reader::new(source, in_order)?;
    let mut at = 0;

    let found = loop {
      if at + 8 > reader.len() {
        return Err(Hdf5Error::NotHdf5 { searched: reader.len() });
      }

      if reader.array::<8>(at)? == SIGNATURE {
        break at;
      }

      at = if at == 0 { 512 } else { at * 2 };
    };

    let head = reader.bytes_ref(found, 24.min(reader.len() - found))?;
    let mut c = Cursor::new(head, found);
    c.skip(8)?;

    let version = c.u8()?;

    if version > 1 {
      return Err(Hdf5Error::unsupported(found, format!("superblock version {version}")));
    }

    c.skip(4)?;

    let (offsets, lengths) = (c.u8()?, c.u8()?);

    if !(2..=8).contains(&offsets) || !(2..=8).contains(&lengths) {
      return Err(Hdf5Error::unsupported(
        found,
        format!("{offsets}-byte addresses, {lengths}-byte lengths"),
      ));
    }

    // Group K values and consistency flags, then (version 1 only) the indexed-storage K and padding.
    let fixed = 24 + if version == 1 { 4 } else { 0 };
    let rest = 4 * u64::from(offsets) + u64::from(offsets) + u64::from(offsets) + 24;
    let body = reader.bytes_ref(found + fixed, rest)?;
    let mut c = Cursor::new(body, found + fixed);
    let base = c.uint(offsets)?;
    let _free_space = c.uint(offsets)?;
    let _end_of_file = c.uint(offsets)?;
    let _driver = c.uint(offsets)?;
    let _root_name = c.uint(offsets)?;
    let root = c.uint(offsets)?;

    let threads = std::thread::available_parallelism()
      .map_or(1, NonZero::get)
      .min(MAX_THREADS);

    Ok(Self {
      reader,
      base,
      offsets,
      lengths,
      root,
      heaps: HashMap::new(),
      threads,
      scratch: Scratch::default(),
    })
  }

  /// The root group's address.
  #[must_use]
  pub fn root(&self) -> u64 {
    self.root
  }

  /// The file's length in bytes.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.reader.len()
  }

  /// Whether the file is empty (it never is: an empty file has no superblock).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.reader.len() == 0
  }

  /// Bytes per address: the size of one object reference.
  #[must_use]
  pub fn address_size(&self) -> u8 {
    self.offsets
  }

  /// The bytes before the superblock (the user block, where MATLAB writes its text header).
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Io`] if they cannot be read.
  pub fn user_block(&mut self) -> Result<Vec<u8>> {
    let len = self.base.min(self.reader.len());

    self.reader.bytes(0, len)
  }

  /// The absolute file offset of relative address `address`, or a [`Hdf5Error::Malformed`] if it overflows.
  fn absolute(&self, address: u64, at: u64) -> Result<u64> {
    absolute(self.base, address, at)
  }

  /// Reads the object header at `address` (relative): its attributes and whether it is a group or a dataset.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Unsupported`] for a version 2 object header, a shared message, a new-style (link) group, or a
  /// message this reader does not decode; [`Hdf5Error::Malformed`] for a header that is neither a group nor a
  /// dataset or does not hold together; [`Hdf5Error::Io`] if it cannot be read.
  pub fn object(&mut self, address: u64) -> Result<Object> {
    let at = self.absolute(address, address)?;
    let prefix: [u8; 16] = self.reader.array(at)?;

    if prefix[..4] == *b"OHDR" {
      return Err(Hdf5Error::unsupported(at, "a version 2 object header"));
    }

    let mut c = Cursor::new(&prefix, at);
    let version = c.u8()?;

    if version != 1 {
      return Err(Hdf5Error::unsupported(at, format!("object header version {version}")));
    }

    c.skip(1)?;

    let count = usize::from(c.u16()?);
    let _refs = c.u32()?;
    let size = u64::from(c.u32()?);

    let mut blocks = std::mem::take(&mut self.scratch.header_blocks);
    blocks.clear();
    blocks.push((at + 16, size));

    let mut parts = Parts::default();
    let walked = self.walk_header(at, count, &mut blocks, &mut parts);
    self.scratch.header_blocks = blocks;
    walked?;

    parts.into_object(address, at)
  }

  /// Reads the first `count` messages of the object header at `at` from `blocks` (which continuation messages
  /// extend) into `parts`, interpreting each from the cached block it lies in.
  fn walk_header(&mut self, at: u64, count: usize, blocks: &mut Vec<(u64, u64)>, parts: &mut Parts) -> Result<()> {
    let (base, sizes) = (self.base, (self.offsets, self.lengths));
    let mut read = 0;
    let mut next = 0;

    while next < blocks.len() && read < count {
      if next > MAX_DEPTH {
        return Err(Hdf5Error::malformed(at, "object header continuation chain too long"));
      }

      let (start, len) = blocks[next];
      next += 1;

      let block = self.reader.bytes_ref(start, len)?;
      let mut c = Cursor::new(block, start);

      while c.remaining() >= 8 && read < count {
        let kind = c.u16()?;
        let len = usize::from(c.u16()?);
        let flags = c.u8()?;
        c.skip(3)?;

        let body_at = c.offset();
        let body = c.take(len)?;
        c.align(8)?;

        if kind == msg::CONTINUATION {
          let mut b = Cursor::new(body, body_at);
          let offset = b.uint(sizes.0)?;
          let length = b.uint(sizes.1)?;
          blocks.push((absolute(base, offset, body_at)?, length));
        }

        read += 1;
        parts.message(kind, flags, body, body_at, sizes)?;
      }
    }

    Ok(())
  }

  /// The members of `group` as (name, address) pairs, in the B-tree's (name) order.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the B-tree, its symbol nodes or the local heap do not hold together;
  /// [`Hdf5Error::Io`] if they cannot be read.
  pub fn members(&mut self, group: &Group) -> Result<Vec<(String, u64)>> {
    let heap_at = self.absolute(group.heap, group.heap)?;

    let head = self
      .reader
      .bytes_ref(heap_at, 8 + 2 * u64::from(self.lengths) + u64::from(self.offsets))?;

    let mut c = Cursor::new(head, heap_at);
    c.expect(*b"HEAP", "local heap")?;
    c.skip(4)?;

    let data_len = c.uint(self.lengths)?;
    let _free = c.uint(self.lengths)?;
    let data_offset = c.uint(self.offsets)?;
    let data_at = self.absolute(data_offset, heap_at)?;

    let mut nodes = Vec::new();
    let mut seen = std::mem::take(&mut self.scratch.seen);
    seen.clear();

    let walked = self.group_nodes(group.btree, 0, &mut seen, &mut nodes);
    self.scratch.seen = seen;
    walked?;

    // Every symbol first, then the names: the heap's bytes are borrowed from the cache only once nothing else reads.
    let (offsets, entry) = (self.offsets, 2 * u64::from(self.offsets) + 24);
    let mut symbols = Vec::new();

    for node in nodes {
      let at = self.absolute(node, node)?;
      let head: [u8; 8] = self.reader.array(at)?;
      let mut c = Cursor::new(&head, at);
      c.expect(*b"SNOD", "symbol table node")?;
      c.skip(2)?;

      let count = u64::from(c.u16()?);
      let body = self.reader.bytes_ref(at + 8, count * entry)?;
      let mut c = Cursor::new(body, at + 8);
      symbols.reserve(to_usize(count));

      for _ in 0..count {
        let name_at = to_usize(c.uint(offsets)?);
        let address = c.uint(offsets)?;
        c.skip(24)?;
        symbols.push((name_at, address));
      }
    }

    let names = self.reader.bytes_ref(data_at, data_len)?;

    symbols
      .into_iter()
      .map(|(name_at, address)| {
        let tail = names
          .get(name_at..)
          .ok_or_else(|| Hdf5Error::malformed(data_at, format!("name offset {name_at} past the local heap")))?;

        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());

        Ok((String::from_utf8_lossy(&tail[..end]).into_owned(), address))
      })
      .collect()
  }

  /// Collects, in order, the symbol-node addresses under the group B-tree node at `address`.
  fn group_nodes(&mut self, address: u64, depth: usize, seen: &mut HashSet<u64>, out: &mut Vec<u64>) -> Result<()> {
    // A group node's keys are offsets into the local heap (one length each).
    let key_len = u64::from(self.lengths);
    let (level, entries, body_at) = self.btree_head(address, 0, depth, seen)?;

    if level == 0 {
      return self.btree_entries(body_at, entries, key_len, |_, child| {
        out.push(child);
        Ok(())
      });
    }

    let mut children = Vec::with_capacity(to_usize(entries).min(1 << 10));

    self.btree_entries(body_at, entries, key_len, |_, child| {
      children.push(child);
      Ok(())
    })?;

    for child in children {
      self.group_nodes(child, depth + 1, seen, out)?;
    }

    Ok(())
  }

  /// Reads the head of the version 1 B-tree node at `address`, checking it is of type `kind` (0 groups, 1 chunks):
  /// its level, its entry count and the absolute offset of its first key.
  fn btree_head(&mut self, address: u64, kind: u8, depth: usize, seen: &mut HashSet<u64>) -> Result<(u8, u64, u64)> {
    let at = self.absolute(address, address)?;

    // Each node is visited once per traversal, so a forged tree that shares or loops its nodes cannot multiply work.
    if !seen.insert(address) {
      return Err(Hdf5Error::malformed(at, "a B-tree node reached twice"));
    }

    if depth > MAX_DEPTH {
      return Err(Hdf5Error::malformed(at, "B-tree deeper than any real file's"));
    }

    let head_len = 8 + 2 * u64::from(self.offsets);
    let head = self.reader.bytes_ref(at, head_len)?;
    let mut c = Cursor::new(head, at);
    c.expect(*b"TREE", "B-tree node")?;

    let node_kind = c.u8()?;
    let level = c.u8()?;
    let entries = u64::from(c.u16()?);

    if node_kind != kind {
      return Err(Hdf5Error::malformed(
        at,
        format!("B-tree node of type {node_kind}, expected {kind}"),
      ));
    }

    Ok((level, entries, at + head_len))
  }

  /// Visits, in order, the `entries` (key, child) pairs of `key_len`-byte keys starting at absolute offset `at`.
  fn btree_entries(
    &mut self,
    at: u64,
    entries: u64,
    key_len: u64,
    mut visit: impl FnMut(Cursor<'_>, u64) -> Result<()>,
  ) -> Result<()> {
    let offsets = self.offsets;
    let entry = key_len + u64::from(offsets);
    let body = self.reader.bytes_ref(at, entries * entry + key_len)?;
    let mut c = Cursor::new(body, at);

    for _ in 0..entries {
      let key_at = c.offset();
      let key = Cursor::new(c.take(to_usize(key_len))?, key_at);
      visit(key, c.uint(offsets)?)?;
    }

    Ok(())
  }

  /// Reads the chunk B-tree node at `address` for a dataset of `rank` dimensions: leaf entries (one per chunk) go to
  /// `out`, and a higher node's children are read in turn.
  fn chunk_leaves(
    &mut self,
    address: u64,
    rank: usize,
    (depth, seen): (usize, &mut HashSet<u64>),
    out: &mut Vec<ChunkEntry>,
  ) -> Result<()> {
    let (level, entries, at) = self.btree_head(address, 1, depth, seen)?;
    // A chunk key: its stored size, its filter mask, then one 8-byte offset per dimension and the element-size entry.
    let key_len = 8 + 8 * (rank as u64 + 1);
    let mut children = Vec::new();

    self.btree_entries(at, entries, key_len, |mut k, child| {
      let entry = ChunkEntry {
        bytes: u64::from(k.u32()?),
        mask: k.u32()?,
        offsets: Shape::try_from_fn(rank, || k.uint(8))?,
        address: child,
      };

      if level == 0 {
        out.push(entry);
      } else {
        children.push(child);
      }

      Ok(())
    })?;

    for child in children {
      self.chunk_leaves(child, rank, (depth + 1, &mut *seen), out)?;
    }

    Ok(())
  }

  /// The raw data of `dataset`, decompressed, in HDF5 order (slowest dimension first), little-endian.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if a chunk does not inflate to its size, the data does not fill the dataset exactly,
  /// or it exceeds [`MAX_DATASET_BYTES`]; [`Hdf5Error::Unsupported`] for data never written (a fill value) or a
  /// variable-length dataset; [`Hdf5Error::Io`] if it cannot be read.
  pub fn read(&mut self, dataset: &Dataset) -> Result<Vec<u8>> {
    self.read_as(dataset)
  }

  /// The data of `dataset` as `T`s, decoded straight into the vector returned: no copy beyond inflating.
  ///
  /// The caller checks `T` is the dataset's element type; the data must be a whole number of `T`s.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::read`], and [`Hdf5Error::Malformed`] if the data is not a whole number of `T`s.
  pub(crate) fn read_as<T: Element>(&mut self, dataset: &Dataset) -> Result<Vec<T>> {
    let mut leaves = Vec::new();
    let total = self.plan(dataset, &mut leaves)?;
    let size = size_of::<T>();

    if !total.is_multiple_of(size as u64) {
      return Err(Hdf5Error::malformed(
        dataset.at,
        format!("{total} bytes are no whole number of {size}-byte values"),
      ));
    }

    let mut out = vec![T::zeroed(); to_usize(total) / size];
    self.fill(dataset, &leaves, bytemuck::cast_slice_mut(&mut out))?;

    // The file's numbers are little-endian (the datatype parser refuses others).
    if cfg!(target_endian = "big") && size > 1 {
      for value in &mut out {
        *value = value.swap();
      }
    }

    Ok(out)
  }

  /// Checks `dataset` can be read and returns its size in bytes, with its chunks (for a chunked one) in `leaves`.
  fn plan(&mut self, dataset: &Dataset, leaves: &mut Vec<ChunkEntry>) -> Result<u64> {
    let at = dataset.at;

    if matches!(dataset.dtype, Dtype::VarLen { .. }) {
      return Err(Hdf5Error::unsupported(at, "a variable-length dataset"));
    }

    let esize = dataset.dtype.size(self.offsets) as u64;

    let numel = dataset
      .space
      .numel()
      .ok_or_else(|| Hdf5Error::malformed(at, "dataspace overflows"))?;

    // A dataset's bytes are bounded by what holds them: its compact bytes, its contiguous run, or its chunks' stored
    // bytes inflated at most about 1032-fold (deflate's limit); a forged shape is refused before its buffer is
    // allocated.
    if let Layout::Chunked { btree: Some(btree), .. } = &dataset.layout {
      let mut seen = std::mem::take(&mut self.scratch.seen);
      seen.clear();

      let walked = self.chunk_leaves(*btree, dataset.space.shape.len(), (0, &mut seen), leaves);
      self.scratch.seen = seen;
      walked?;
    }

    let bound = match &dataset.layout {
      Layout::Compact { size, .. } | Layout::Contiguous { size, .. } => *size,
      Layout::Chunked { .. } => leaves.iter().map(|leaf| leaf.bytes).sum::<u64>().saturating_mul(1032),
    };

    let fits = |t: &u64| *t == 0 || *t <= bound.min(MAX_DATASET_BYTES);

    numel.checked_mul(esize).filter(fits).ok_or_else(|| {
      Hdf5Error::malformed(
        at,
        format!("{numel} elements of {esize} bytes exceed the reader's bound"),
      )
    })
  }

  /// Fills `out`, exactly the size [`Hdf5File::plan`] returned, with the data of `dataset` (chunks `leaves`).
  fn fill(&mut self, dataset: &Dataset, leaves: &[ChunkEntry], out: &mut [u8]) -> Result<()> {
    let at = dataset.at;
    let total = out.len() as u64;

    match &dataset.layout {
      Layout::Compact { at: from, .. } => out.copy_from_slice(self.reader.bytes_ref(*from, total)?),
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } if total > 0 => {
        return Err(Hdf5Error::unsupported(at, "data never written (a fill value)"));
      }
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } => {}
      Layout::Contiguous {
        address: Some(address), ..
      } => {
        let from = self.absolute(*address, at)?;
        self.reader.read_into(from, out)?;
      }
      Layout::Chunked {
        btree: Some(_),
        chunk,
        element,
      } => {
        let esize = dataset.dtype.size(self.offsets) as u64;

        if *element != esize {
          return Err(Hdf5Error::malformed(
            at,
            format!("chunks of {element}-byte elements for a {esize}-byte type"),
          ));
        }

        self.read_chunked(dataset, leaves, chunk, esize, out)?;
      }
    }

    Ok(())
  }

  /// Assembles a chunked dataset from its chunks `leaves` into `out`.
  ///
  /// The stored chunks are read in leaf order (so the source is read as before, in order); a chunk that is a whole
  /// run of rows of the dataset and needs only inflating is inflated straight into its rows, several at once on up to
  /// [`MAX_THREADS`] threads, and any other chunk (one at the dataset's edge, or shuffled) is decoded alone and copied
  /// into place.
  fn read_chunked(
    &mut self,
    dataset: &Dataset,
    leaves: &[ChunkEntry],
    chunk: &Shape,
    esize: u64,
    out: &mut [u8],
  ) -> Result<()> {
    let at = dataset.at;
    let shape = &dataset.space.shape;

    if chunk.len() != shape.len() || chunk.contains(&0) {
      return Err(Hdf5Error::malformed(
        at,
        format!("chunk shape {chunk:?} for a dataset of shape {shape:?}"),
      ));
    }

    let chunk_bytes = chunk.iter().try_fold(esize, |n, &d| n.checked_mul(d));

    let chunk_bytes = chunk_bytes
      .filter(|&b| b <= MAX_DATASET_BYTES)
      .ok_or_else(|| Hdf5Error::malformed(at, "chunk shape overflows"))?;

    // A chunk spanning every dimension but the first is a run of whole rows: one contiguous range of the dataset.
    let rows = esize > 0 && !shape.is_empty() && !shape.contains(&0) && chunk[1..] == shape[1..];

    let row_bytes = shape[1.min(shape.len())..]
      .iter()
      .try_fold(esize, |n, &d| n.checked_mul(d))
      .unwrap_or(0);

    let mut scratch = std::mem::take(&mut self.scratch);
    scratch.raw.clear();
    scratch.pending.clear();

    let result = self.place_chunks(
      dataset,
      leaves,
      (chunk, chunk_bytes, rows, row_bytes),
      &mut scratch,
      out,
    );

    // The batch buffer keeps at most one batch's capacity, so one forged dataset's chunks are not held for the file.
    scratch.raw.shrink_to(RAW_BATCH);
    scratch.chunk_raw.shrink_to(RAW_BATCH);
    self.scratch = scratch;

    let covered = result?;

    if covered * esize != out.len() as u64 {
      return Err(Hdf5Error::unsupported(
        at,
        "chunks that leave part of the dataset unwritten (a fill value)",
      ));
    }

    Ok(())
  }

  /// Reads and decodes every chunk of `leaves` into `out`; returns the elements written.
  fn place_chunks(
    &mut self,
    dataset: &Dataset,
    leaves: &[ChunkEntry],
    (chunk, chunk_bytes, rows, row_bytes): (&Shape, u64, bool, u64),
    scratch: &mut Scratch,
    out: &mut [u8],
  ) -> Result<u64> {
    let (at, esize) = (dataset.at, dataset.dtype.size(self.offsets) as u64);
    let shape = &dataset.space.shape;
    let mut covered = 0_u64;
    let mut placed: HashSet<&[u64]> = HashSet::with_capacity(leaves.len());

    for leaf in leaves {
      // A chunk written twice would hide a missing one from the coverage count.
      if !placed.insert(&leaf.offsets) {
        return Err(Hdf5Error::malformed(at, format!("two chunks at {:?}", leaf.offsets)));
      }

      let from = self.absolute(leaf.address, at)?;
      check_offsets(&leaf.offsets, shape, chunk, from)?;

      let pipeline = pipeline(&dataset.filters, leaf.mask);
      let whole = rows && leaf.offsets[0] + chunk[0] <= shape[0];

      if whole && matches!(pipeline, Pipeline::Plain | Pipeline::Deflate) {
        let dst = to_usize(leaf.offsets[0] * row_bytes);
        let want = to_usize(chunk_bytes);

        if pipeline == Pipeline::Plain {
          if leaf.bytes != chunk_bytes {
            return Err(Hdf5Error::malformed(
              from,
              format!("chunk holds {} bytes, expected {chunk_bytes}", leaf.bytes),
            ));
          }

          self.reader.read_into(from, &mut out[dst..dst + want])?;
        } else {
          let len = to_usize(leaf.bytes);

          if !scratch.pending.is_empty() && scratch.raw.len().saturating_add(len) > RAW_BATCH {
            inflate_batch(scratch, self.threads, want, out)?;
          }

          let start = scratch.raw.len();
          scratch.raw.resize(start + len, 0);
          self.reader.read_into(from, &mut scratch.raw[start..])?;

          scratch.pending.push(Pending {
            dst,
            raw: start,
            len,
            at: from,
          });
        }

        covered += chunk_bytes / esize;

        continue;
      }

      scratch.chunk_raw.clear();
      scratch.chunk_raw.resize(to_usize(leaf.bytes), 0);
      self.reader.read_into(from, &mut scratch.chunk_raw)?;

      let data = decode_chunk(scratch, pipeline, &dataset.filters, leaf.mask, chunk_bytes, from)?;
      covered += place_chunk(out, data, shape, chunk, &leaf.offsets, esize, from)?;
    }

    if !scratch.pending.is_empty() {
      inflate_batch(scratch, self.threads, to_usize(chunk_bytes), out)?;
    }

    Ok(covered)
  }

  /// The object addresses of a reference dataset's raw data (as [`Hdf5File::read`] returns it).
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the data is not a whole number of references.
  pub fn references(&self, data: &[u8], at: u64) -> Result<Vec<u64>> {
    let size = usize::from(self.offsets);

    if !data.len().is_multiple_of(size) {
      return Err(Hdf5Error::malformed(
        at,
        format!("{} bytes are no whole number of references", data.len()),
      ));
    }

    data
      .chunks_exact(size)
      .map(|r| Cursor::new(r, at).uint(self.offsets))
      .collect()
  }

  /// The sequences of a variable-length attribute, each as its raw bytes (`base` elements back to back).
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the attribute is not variable-length or a sequence is missing from its global heap
  /// collection; [`Hdf5Error::Io`] if the heap cannot be read.
  pub fn sequences(&mut self, attribute: &Attribute) -> Result<Vec<Vec<u8>>> {
    let Dtype::VarLen { base } = &attribute.dtype else {
      return Err(Hdf5Error::malformed(
        0,
        format!("attribute {} is not variable-length", attribute.name()),
      ));
    };

    let base = base.size(self.offsets);
    let pointer = attribute.dtype.size(self.offsets);
    let mut out = Vec::with_capacity(attribute.data().len() / pointer.max(1));

    for raw in attribute.data().chunks_exact(pointer) {
      let mut c = Cursor::new(raw, 0);
      let len = to_usize(u64::from(c.u32()?));
      let collection = c.uint(self.offsets)?;
      let index = c.u32()?;

      if len == 0 {
        out.push(Vec::new());
        continue;
      }

      let heap = self.heap(collection)?;

      let bytes = u16::try_from(index)
        .ok()
        .and_then(|i| heap.get(&i))
        .ok_or_else(|| Hdf5Error::malformed(collection, format!("global heap object {index} missing")))?;

      let want = len.saturating_mul(base);

      let bytes = bytes
        .get(..want)
        .ok_or_else(|| Hdf5Error::malformed(collection, format!("global heap object {index} shorter than {want}")))?;

      out.push(bytes.to_vec());
    }

    Ok(out)
  }

  /// The decoded global heap collection at `address` (relative), read on first use.
  fn heap(&mut self, address: u64) -> Result<&HashMap<u16, Vec<u8>>> {
    if !self.heaps.contains_key(&address) {
      let at = self.absolute(address, address)?;
      let head_len = 8 + u64::from(self.lengths);
      let head = self.reader.bytes_ref(at, head_len)?;
      let mut c = Cursor::new(head, at);
      c.expect(*b"GCOL", "global heap collection")?;
      c.skip(4)?;

      let size = c.uint(self.lengths)?;
      let lengths = self.lengths;
      let body = self.reader.bytes_ref(at + head_len, size.saturating_sub(head_len))?;
      let mut c = Cursor::new(body, at + head_len);
      let mut objects = HashMap::new();

      while c.remaining() >= 8 + usize::from(lengths) {
        let index = c.u16()?;
        c.skip(6)?;

        let len = to_usize(c.uint(lengths)?);

        // Object 0 is the collection's free space, which ends it.
        if index == 0 {
          break;
        }

        objects.insert(index, c.take(len)?.to_vec());
        c.align(8)?;
      }

      if self.heaps.len() >= MAX_HEAPS {
        self.heaps.clear();
      }

      self.heaps.insert(address, objects);
    }

    Ok(&self.heaps[&address])
  }
}

/// Checks a chunk at `offsets` lies inside a dataset of `shape` on its grid of `chunk`-shaped chunks (HDF5 puts every
/// chunk on it, so two distinct chunks never overlap).
fn check_offsets(offsets: &[u64], shape: &[u64], chunk: &[u64], at: u64) -> Result<()> {
  if offsets.len() != shape.len() || offsets.iter().zip(shape).any(|(&o, &s)| o >= s && s > 0) {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk at {offsets:?} outside a dataset of shape {shape:?}"),
    ));
  }

  if offsets.iter().zip(chunk).any(|(&o, &c)| !o.is_multiple_of(c)) {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk at {offsets:?} off the grid of {chunk:?} chunks"),
    ));
  }

  Ok(())
}

/// Inflates every pending chunk of `scratch` (each `want` bytes) into its rows of `out`, on up to `threads` threads
/// when the batch is large, then empties the batch.
fn inflate_batch(scratch: &mut Scratch, threads: usize, want: usize, out: &mut [u8]) -> Result<()> {
  let Scratch {
    raw,
    pending,
    inflaters,
    ..
  } = scratch;

  pending.sort_unstable_by_key(|p| p.dst);

  // Each chunk's rows, split off `out` in order: distinct chunks on the grid never overlap, so the ranges are disjoint.
  let mut work = Vec::with_capacity(pending.len());
  let (mut rest, mut consumed) = (out, 0);

  for p in pending.iter() {
    let gap = p
      .dst
      .checked_sub(consumed)
      .ok_or_else(|| Hdf5Error::malformed(p.at, "overlapping chunks"))?;

    let (_, tail) = std::mem::take(&mut rest).split_at_mut(gap);
    let (rows, tail) = tail.split_at_mut(want);
    work.push((rows, &raw[p.raw..p.raw + p.len], p.at));
    rest = tail;
    consumed = p.dst + want;
  }

  let workers = if work.len().saturating_mul(want) >= PARALLEL_FROM {
    threads.min(work.len()).max(1)
  } else {
    1
  };

  while inflaters.len() < workers {
    inflaters.push(Decompress::new(true));
  }

  let per = work.len().div_ceil(workers);

  let result = if workers == 1 {
    inflate_all(&mut inflaters[0], &mut work)
  } else {
    std::thread::scope(|s| {
      let mut groups = work.chunks_mut(per).zip(inflaters.iter_mut());
      let first = groups.next();

      let handles: Vec<_> = groups
        .map(|(group, d)| s.spawn(move || inflate_all(d, group)))
        .collect();

      let mine = first.map_or(Ok(()), |(group, d)| inflate_all(d, group));

      handles.into_iter().fold(mine, |result, handle| {
        let theirs = handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        result.and(theirs)
      })
    })
  };

  raw.clear();
  pending.clear();

  result
}

/// Inflates each (destination, stored bytes, offset) of `work` into its destination with `inflater`.
fn inflate_all(inflater: &mut Decompress, work: &mut [(&mut [u8], &[u8], u64)]) -> Result<()> {
  for (rows, stored, at) in work {
    inflate(inflater, stored, rows, *at)?;
  }

  Ok(())
}

/// Inflates the zlib stream `stored` (a chunk read at `at`) into `out`, which it must fill exactly, ending the stream.
fn inflate(inflater: &mut Decompress, stored: &[u8], out: &mut [u8], at: u64) -> Result<()> {
  inflater.reset(true);

  loop {
    let (read, written) = (to_usize(inflater.total_in()), to_usize(inflater.total_out()));

    let status = inflater
      .decompress(&stored[read..], &mut out[written..], FlushDecompress::Finish)
      .map_err(|e| Hdf5Error::malformed(at, format!("chunk does not inflate: {e}")))?;

    let (now_read, now_written) = (to_usize(inflater.total_in()), to_usize(inflater.total_out()));

    match status {
      Status::StreamEnd => break,
      _ if now_read > read || now_written > written => {}
      // Stuck: out of room before the stream ended (it inflates to more), or out of input (it is cut short).
      _ if now_written == out.len() => {
        return Err(Hdf5Error::malformed(
          at,
          format!("chunk inflates to more than {} bytes", out.len()),
        ));
      }
      _ => {
        return Err(Hdf5Error::malformed(
          at,
          "chunk does not inflate: the stream is cut short",
        ));
      }
    }
  }

  let written = to_usize(inflater.total_out());

  if written != out.len() {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk holds {written} bytes, expected {}", out.len()),
    ));
  }

  Ok(())
}

/// Decodes the stored chunk in `scratch.chunk_raw` (read at `at`) through `pipeline` (or, for [`Pipeline::Other`],
/// `filters` under `mask`); the result, which must be `want` bytes, is borrowed from `scratch`.
fn decode_chunk<'a>(
  scratch: &'a mut Scratch,
  pipeline: Pipeline,
  filters: &[Filter],
  mask: u32,
  want: u64,
  at: u64,
) -> Result<&'a [u8]> {
  let Scratch {
    inflaters,
    chunk_raw,
    chunk,
    shuffled,
    ..
  } = scratch;

  if inflaters.is_empty() {
    inflaters.push(Decompress::new(true));
  }

  let inflater = &mut inflaters[0];
  let wrong_size = |len: usize| Hdf5Error::malformed(at, format!("chunk holds {len} bytes, expected {want}"));
  let want_len = to_usize(want);

  match pipeline {
    Pipeline::Plain | Pipeline::Shuffle(_) if chunk_raw.len() != want_len => Err(wrong_size(chunk_raw.len())),
    Pipeline::Plain => Ok(&chunk_raw[..]),
    Pipeline::Shuffle(size) => {
      unshuffle(chunk_raw, size, chunk);
      Ok(&chunk[..])
    }
    Pipeline::Deflate => {
      chunk.clear();
      chunk.resize(want_len, 0);
      inflate(inflater, chunk_raw, chunk, at)?;

      Ok(&chunk[..])
    }
    Pipeline::DeflateShuffle(size) => {
      shuffled.clear();
      shuffled.resize(want_len, 0);
      inflate(inflater, chunk_raw, shuffled, at)?;
      unshuffle(shuffled, size, chunk);

      Ok(&chunk[..])
    }
    Pipeline::Other => {
      *chunk = unfilter(std::mem::take(chunk_raw), filters, mask, want, at)?;
      Ok(&chunk[..])
    }
  }
}

/// Undoes HDF5's byte shuffle of `size`-byte elements: `data` holds every element's first byte, then every second
/// byte, ...; any bytes past the last whole element are copied as they are. The result replaces `out`.
fn unshuffle(data: &[u8], size: usize, out: &mut Vec<u8>) {
  out.clear();
  out.resize(data.len(), 0);

  let n = data.len() / size;

  if n > 0 {
    for (byte, lane) in data[..n * size].chunks_exact(n).enumerate() {
      for (element, &b) in lane.iter().enumerate() {
        out[element * size + byte] = b;
      }
    }
  }

  out[n * size..].copy_from_slice(&data[n * size..]);
}

/// One child of a chunk B-tree node.
struct ChunkEntry {
  /// The chunk's stored size in bytes.
  bytes: u64,
  /// Which filters were skipped for it (bit `i` for filter `i`).
  mask: u32,
  /// Its first element's coordinates, slowest dimension first.
  offsets: Shape,
  /// Its address (relative), or a child node's at a level above 0.
  address: u64,
}

/// Undoes `filters` (in reverse write order, skipping those `mask` marks) on one chunk read at `at`; the result must
/// be `want` bytes. The general path, for pipelines other than MATLAB's (deflate, optionally after a shuffle).
fn unfilter(mut data: Vec<u8>, filters: &[Filter], mask: u32, want: u64, at: u64) -> Result<Vec<u8>> {
  for (index, filter) in filters.iter().enumerate().rev() {
    if masked(mask, index) {
      continue;
    }

    data = match *filter {
      Filter::Deflate => {
        // At most deflate's ~1032-fold expansion of the stored bytes, so a forged chunk shape allocates no more.
        let mut out = Vec::with_capacity(to_usize(want.min(data.len() as u64 * 1032)));

        flate2::bufread::ZlibDecoder::new(&data[..])
          .take(want + 1)
          .read_to_end(&mut out)
          .map_err(|e| Hdf5Error::malformed(at, format!("chunk does not inflate: {e}")))?;

        out
      }
      Filter::Shuffle(size) if size > 1 => {
        let mut out = Vec::new();
        unshuffle(&data, size, &mut out);

        out
      }
      Filter::Shuffle(_) => data,
    };
  }

  if data.len() as u64 != want {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk holds {} bytes, expected {want}", data.len()),
    ));
  }

  Ok(data)
}

/// Copies one decoded chunk (`chunk`-shaped, at `offsets`) into `out` (`shape`-shaped), clipping at the dataset's
/// edges; returns the elements copied.
fn place_chunk(
  out: &mut [u8],
  data: &[u8],
  shape: &[u64],
  chunk: &[u64],
  offsets: &[u64],
  esize: u64,
  at: u64,
) -> Result<u64> {
  if offsets.len() != shape.len() || offsets.iter().zip(shape).any(|(&o, &s)| o >= s && s > 0) {
    return Err(Hdf5Error::malformed(
      at,
      format!("chunk at {offsets:?} outside a dataset of shape {shape:?}"),
    ));
  }

  if shape.is_empty() || shape.contains(&0) {
    return Ok(0);
  }

  let rank = shape.len();
  let mut d = 0;

  let extent = Shape::try_from_fn(rank, || {
    let e = chunk[d].min(shape[d] - offsets[d]);
    d += 1;

    Ok::<_, Hdf5Error>(e)
  })?;

  let mut index = Shape::try_from_fn(rank - 1, || Ok::<_, Hdf5Error>(0))?;
  let run = extent[rank - 1];
  let mut copied = 0;

  loop {
    // Linear positions of this run's first element in the chunk and in the dataset.
    let (mut src, mut dst) = (0, 0);

    for d in 0..rank - 1 {
      src = src * chunk[d] + index[d];
      dst = dst * shape[d] + offsets[d] + index[d];
    }

    src *= chunk[rank - 1];
    dst = dst * shape[rank - 1] + offsets[rank - 1];

    let (s, t, n) = (to_usize(src * esize), to_usize(dst * esize), to_usize(run * esize));
    out[t..t + n].copy_from_slice(&data[s..s + n]);
    copied += run;

    // Advance the index over every dimension but the last, fastest last.
    let mut d = rank - 1;

    loop {
      if d == 0 {
        return Ok(copied);
      }

      d -= 1;
      index[d] += 1;

      if index[d] < extent[d] {
        break;
      }

      index[d] = 0;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `data` deflated.
  fn deflated(data: &[u8]) -> Vec<u8> {
    use std::io::Write as _;

    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(data).unwrap_or_default();

    encoder.finish().unwrap_or_default()
  }

  #[test]
  fn inflating_into_a_buffer_takes_a_stream_that_fills_it_exactly_and_ends() {
    let data: Vec<u8> = (0..5000_u32).flat_map(u32::to_le_bytes).collect();
    let packed = deflated(&data);
    let mut inflater = Decompress::new(true);

    let mut out = vec![0; data.len()];
    assert!(inflate(&mut inflater, &packed, &mut out, 0).is_ok());
    assert_eq!(out, data);

    // The same inflater, reset, serves the next chunk.
    out.fill(0);
    assert!(inflate(&mut inflater, &packed, &mut out, 0).is_ok());
    assert_eq!(out, data);

    let mut short = vec![0; data.len() - 1];

    assert!(
      inflate(&mut inflater, &packed, &mut short, 0).is_err(),
      "inflates to more"
    );

    let mut long = vec![0; data.len() + 1];

    assert!(
      inflate(&mut inflater, &packed, &mut long, 0).is_err(),
      "inflates to less"
    );

    assert!(
      inflate(&mut inflater, &packed[..packed.len() / 2], &mut out, 0).is_err(),
      "cut short"
    );

    assert!(inflate(&mut inflater, &data[..64], &mut out, 0).is_err(), "not zlib");
  }

  #[test]
  fn a_pipeline_is_named_by_the_filters_its_chunk_does_not_skip() {
    let matlab = [Filter::Shuffle(8), Filter::Deflate];
    assert_eq!(pipeline(&matlab, 0), Pipeline::DeflateShuffle(8));
    assert_eq!(pipeline(&matlab, 0b01), Pipeline::Deflate);
    assert_eq!(pipeline(&matlab, 0b10), Pipeline::Shuffle(8));
    assert_eq!(pipeline(&matlab, 0b11), Pipeline::Plain);
    assert_eq!(pipeline(&[Filter::Shuffle(1), Filter::Deflate], 0), Pipeline::Deflate);
    assert_eq!(pipeline(&[Filter::Deflate, Filter::Deflate], 0), Pipeline::Other);
    assert_eq!(pipeline(&[Filter::Deflate, Filter::Shuffle(4)], 0), Pipeline::Other);
    assert!(!masked(u32::MAX, 40), "a mask has no bit for a 41st filter");
  }

  #[test]
  fn a_chunk_off_the_chunk_grid_is_malformed() {
    assert!(check_offsets(&[76, 0], &[200, 105], &[76, 105], 0).is_ok());

    assert!(
      check_offsets(&[10, 0], &[200, 105], &[76, 105], 0).is_err(),
      "would overlap its neighbour"
    );

    assert!(check_offsets(&[228, 0], &[200, 105], &[76, 105], 0).is_err(), "outside");
  }

  #[test]
  fn a_shuffled_chunk_shorter_than_one_element_is_kept_as_it_is() {
    let mut out = Vec::new();
    unshuffle(&[1, 2, 3], 8, &mut out);

    assert_eq!(out, [1, 2, 3]);

    unshuffle(&[1, 3, 2, 4, 9], 2, &mut out);
    assert_eq!(out, [1, 2, 3, 4, 9]);
  }

  #[test]
  fn an_edge_chunk_is_clipped_to_the_dataset() {
    // A 3 x 3 dataset of bytes, chunks of 2 x 2: the chunk at (2, 2) holds one real element.
    let mut out = vec![0; 9];
    let chunk = [1, 2, 3, 4];
    let copied = place_chunk(&mut out, &chunk, &[3, 3], &[2, 2], &[2, 2], 1, 0).unwrap_or_default();

    assert_eq!(copied, 1);
    assert_eq!(out, [0, 0, 0, 0, 0, 0, 0, 0, 1]);

    let copied = place_chunk(&mut out, &chunk, &[3, 3], &[2, 2], &[0, 2], 1, 0).unwrap_or_default();
    assert_eq!(copied, 2);
    assert_eq!(out, [0, 0, 1, 0, 0, 3, 0, 0, 1]);
  }

  #[test]
  fn a_chunk_outside_the_dataset_is_malformed() {
    let mut out = vec![0; 4];
    assert!(place_chunk(&mut out, &[0; 4], &[2, 2], &[2, 2], &[2, 0], 1, 0).is_err());
  }

  #[test]
  fn shuffled_deflated_data_unfilters_to_its_elements() {
    use std::io::Write as _;

    let values: Vec<u8> = [1_u32, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut shuffled = vec![0; values.len()];

    for (element, bytes) in values.as_chunks::<4>().0.iter().enumerate() {
      for (byte, &b) in bytes.iter().enumerate() {
        shuffled[byte * 3 + element] = b;
      }
    }

    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(&shuffled).unwrap_or_default();

    let packed = encoder.finish().unwrap_or_default();

    let filters = [Filter::Shuffle(4), Filter::Deflate];
    assert_eq!(unfilter(packed.clone(), &filters, 0, 12, 0).ok(), Some(values));

    assert!(
      unfilter(packed, &filters, 0, 16, 0).is_err(),
      "a chunk of the wrong size"
    );
  }
}
