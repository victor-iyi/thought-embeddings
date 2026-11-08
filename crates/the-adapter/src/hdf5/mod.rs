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

pub use error::{Hdf5Error, Result};
pub use message::{Attribute, Dtype, Filter, Layout, Space};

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
    self.attributes.iter().find(|a| a.name == name)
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
}

impl<R: Read + Seek> Hdf5File<R> {
  /// Opens an HDF5 file: finds its superblock (at 0, 512, 1024, ...) and reads it.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::NotHdf5`] if no superblock signature is found, [`Hdf5Error::Unsupported`] for a superblock version
  /// other than 0 or 1, [`Hdf5Error::Io`] or [`Hdf5Error::Malformed`] if it cannot be read.
  pub fn open(source: R) -> Result<Self> {
    let mut reader = Reader::new(source)?;
    let mut at = 0;
    let found = loop {
      if at + 8 > reader.len() {
        return Err(Hdf5Error::NotHdf5 { searched: reader.len() });
      }
      if reader.bytes(at, 8)? == SIGNATURE {
        break at;
      }
      at = if at == 0 { 512 } else { at * 2 };
    };

    let head = reader.bytes(found, 24.min(reader.len() - found))?;
    let mut c = Cursor::new(&head, found);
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
    let body = reader.bytes(found + fixed, rest)?;
    let mut c = Cursor::new(&body, found + fixed);
    let base = c.uint(offsets)?;
    let _free_space = c.uint(offsets)?;
    let _end_of_file = c.uint(offsets)?;
    let _driver = c.uint(offsets)?;
    let _root_name = c.uint(offsets)?;
    let root = c.uint(offsets)?;

    Ok(Self {
      reader,
      base,
      offsets,
      lengths,
      root,
      heaps: HashMap::new(),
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
    self
      .base
      .checked_add(address)
      .ok_or_else(|| Hdf5Error::malformed(at, format!("address {address} overflows")))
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
    let prefix = self.reader.bytes(at, 16)?;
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

    let mut blocks = vec![(at + 16, size)];
    let mut messages = Vec::new();
    let mut next = 0;
    while next < blocks.len() && messages.len() < count {
      if next > MAX_DEPTH {
        return Err(Hdf5Error::malformed(at, "object header continuation chain too long"));
      }
      let (start, len) = blocks[next];
      next += 1;
      let block = self.reader.bytes(start, len)?;
      let mut c = Cursor::new(&block, start);
      while c.remaining() >= 8 && messages.len() < count {
        let kind = c.u16()?;
        let len = usize::from(c.u16()?);
        let flags = c.u8()?;
        c.skip(3)?;
        let body_at = c.offset();
        let body = c.take(len)?;
        c.align(8)?;
        if kind == msg::CONTINUATION {
          let mut b = Cursor::new(body, body_at);
          let offset = b.uint(self.offsets)?;
          let length = b.uint(self.lengths)?;
          blocks.push((self.absolute(offset, body_at)?, length));
        }
        messages.push((kind, flags, body_at, body.to_vec()));
      }
    }

    self.interpret(address, at, &messages)
  }

  /// Builds an [`Object`] from its header's messages.
  fn interpret(&mut self, address: u64, at: u64, messages: &[(u16, u8, u64, Vec<u8>)]) -> Result<Object> {
    let (offsets, lengths) = (self.offsets, self.lengths);
    let (mut space, mut dtype, mut layout, mut filters, mut group) = (None, None, None, Vec::new(), None);
    let mut attributes = Vec::new();
    for (kind, flags, body_at, body) in messages {
      let mut c = Cursor::new(body, *body_at);
      // Bit 1: the message is shared (stored once elsewhere); MATLAB's files share none.
      if flags & 0b10 != 0 && matches!(*kind, msg::SPACE | msg::DTYPE | msg::FILTERS | msg::ATTRIBUTE) {
        return Err(Hdf5Error::unsupported(
          *body_at,
          format!("shared message of type {kind}"),
        ));
      }
      match *kind {
        msg::SPACE => space = Some(message::space(&mut c, lengths)?),
        msg::DTYPE => dtype = Some(message::dtype(&mut c)?),
        msg::LAYOUT => layout = Some(message::layout(&mut c, offsets, lengths)?),
        msg::FILTERS => filters = message::filters(&mut c)?,
        msg::ATTRIBUTE => attributes.push(message::attribute(&mut c, offsets, lengths)?),
        msg::SYMBOL_TABLE => {
          group = Some(Group {
            btree: c.uint(offsets)?,
            heap: c.uint(offsets)?,
          });
        }
        msg::LINK => return Err(Hdf5Error::unsupported(*body_at, "a new-style group (link messages)")),
        // Dense attributes would be dropped silently, and a message marked fail-if-unknown must not be skipped.
        msg::ATTRIBUTE_INFO => return Err(Hdf5Error::unsupported(*body_at, "dense attribute storage")),
        other if flags & msg::FAIL_IF_UNKNOWN != 0 => {
          return Err(Hdf5Error::unsupported(
            *body_at,
            format!("message type {other} marked fail-if-unknown"),
          ));
        }
        _ => {}
      }
    }

    let kind = match (group, space, dtype, layout) {
      (Some(group), ..) => ObjectKind::Group(group),
      (None, Some(space), Some(dtype), Some(layout)) => ObjectKind::Dataset(Dataset {
        space,
        dtype,
        layout,
        filters,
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
      attributes,
      kind,
    })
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
      .bytes(heap_at, 8 + 2 * u64::from(self.lengths) + u64::from(self.offsets))?;
    let mut c = Cursor::new(&head, heap_at);
    c.expect(*b"HEAP", "local heap")?;
    c.skip(4)?;
    let data_len = c.uint(self.lengths)?;
    let _free = c.uint(self.lengths)?;
    let data_at = self.absolute(c.uint(self.offsets)?, heap_at)?;
    let names = self.reader.bytes(data_at, data_len)?;

    let mut nodes = Vec::new();
    self.group_nodes(group.btree, 0, &mut HashSet::new(), &mut nodes)?;
    let mut out = Vec::new();
    for node in nodes {
      let at = self.absolute(node, node)?;
      let head = self.reader.bytes(at, 8)?;
      let mut c = Cursor::new(&head, at);
      c.expect(*b"SNOD", "symbol table node")?;
      c.skip(2)?;
      let symbols = u64::from(c.u16()?);
      let entry = 2 * u64::from(self.offsets) + 24;
      let body = self.reader.bytes(at + 8, symbols * entry)?;
      let mut c = Cursor::new(&body, at + 8);
      for _ in 0..symbols {
        let name_at = to_usize(c.uint(self.offsets)?);
        let address = c.uint(self.offsets)?;
        c.skip(24)?;
        let tail = names
          .get(name_at..)
          .ok_or_else(|| Hdf5Error::malformed(data_at, format!("name offset {name_at} past the local heap")))?;
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        out.push((String::from_utf8_lossy(&tail[..end]).into_owned(), address));
      }
    }

    Ok(out)
  }

  /// Collects, in order, the symbol-node addresses under the group B-tree node at `address`.
  fn group_nodes(&mut self, address: u64, depth: usize, seen: &mut HashSet<u64>, out: &mut Vec<u64>) -> Result<()> {
    // A group node's keys are offsets into the local heap (one length each).
    let key_len = u64::from(self.lengths);
    let (level, entries, body_at) = self.btree_head(address, 0, depth, seen)?;
    for (_, child) in self.btree_entries(body_at, entries, key_len)? {
      if level == 0 {
        out.push(child);
      } else {
        self.group_nodes(child, depth + 1, seen, out)?;
      }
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
    let head = self.reader.bytes(at, head_len)?;
    let mut c = Cursor::new(&head, at);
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

  /// Reads `entries` (key, child) pairs of `key_len`-byte keys starting at absolute offset `at`.
  fn btree_entries(&mut self, at: u64, entries: u64, key_len: u64) -> Result<Vec<(Vec<u8>, u64)>> {
    let entry = key_len + u64::from(self.offsets);
    let body = self.reader.bytes(at, entries * entry + key_len)?;
    let mut c = Cursor::new(&body, at);
    let mut out = Vec::new();
    for _ in 0..entries {
      let key = c.take(to_usize(key_len))?.to_vec();
      out.push((key, c.uint(self.offsets)?));
    }

    Ok(out)
  }

  /// Reads the version 1 chunk B-tree node at `address` for a dataset of `rank` dimensions: its level and, per
  /// child, (chunk bytes, filter mask, chunk offsets) and the child's address.
  fn chunk_node(
    &mut self,
    address: u64,
    rank: usize,
    depth: usize,
    seen: &mut HashSet<u64>,
  ) -> Result<(u8, Vec<ChunkEntry>)> {
    let (level, entries, at) = self.btree_head(address, 1, depth, seen)?;
    // A chunk key: its stored size, its filter mask, then one 8-byte offset per dimension and the element-size entry.
    let key_len = 8 + 8 * (rank as u64 + 1);
    let mut out = Vec::new();
    for (key, child) in self.btree_entries(at, entries, key_len)? {
      let mut k = Cursor::new(&key, at);
      let bytes = u64::from(k.u32()?);
      let mask = k.u32()?;
      let offsets = (0..rank).map(|_| k.uint(8)).collect::<Result<Vec<_>>>()?;
      out.push(ChunkEntry {
        bytes,
        mask,
        offsets,
        address: child,
      });
    }

    Ok((level, out))
  }

  /// The raw data of `dataset`, decompressed, in HDF5 order (slowest dimension first), little-endian.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if a chunk does not inflate to its size, the data does not fill the dataset exactly,
  /// or it exceeds [`MAX_DATASET_BYTES`]; [`Hdf5Error::Unsupported`] for data never written (a fill value) or a
  /// variable-length dataset; [`Hdf5Error::Io`] if it cannot be read.
  pub fn read(&mut self, dataset: &Dataset) -> Result<Vec<u8>> {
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
    let leaves = match &dataset.layout {
      Layout::Chunked { btree: Some(btree), .. } => {
        let mut leaves = Vec::new();
        self.chunk_leaves(*btree, dataset.space.shape.len(), (0, &mut HashSet::new()), &mut leaves)?;
        leaves
      }
      _ => Vec::new(),
    };
    let bound = match &dataset.layout {
      Layout::Compact(bytes) => bytes.len() as u64,
      Layout::Contiguous { size, .. } => *size,
      Layout::Chunked { .. } => leaves.iter().map(|leaf| leaf.bytes).sum::<u64>().saturating_mul(1032),
    };
    let fits = |t: &u64| *t == 0 || *t <= bound.min(MAX_DATASET_BYTES);
    let total = numel.checked_mul(esize).filter(fits).ok_or_else(|| {
      Hdf5Error::malformed(
        at,
        format!("{numel} elements of {esize} bytes exceed the reader's bound"),
      )
    })?;

    let data = match &dataset.layout {
      Layout::Compact(bytes) => bytes.get(..to_usize(total)).map(<[u8]>::to_vec).unwrap_or_default(),
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } if total > 0 => {
        return Err(Hdf5Error::unsupported(at, "data never written (a fill value)"));
      }
      Layout::Contiguous { address: None, .. } | Layout::Chunked { btree: None, .. } => Vec::new(),
      Layout::Contiguous {
        address: Some(address),
        size,
      } => {
        let from = self.absolute(*address, at)?;
        self.reader.bytes(from, (*size).min(total))?
      }
      Layout::Chunked {
        btree: Some(_),
        chunk,
        element,
      } => {
        if *element != esize {
          return Err(Hdf5Error::malformed(
            at,
            format!("chunks of {element}-byte elements for a {esize}-byte type"),
          ));
        }
        self.read_chunked(dataset, leaves, chunk, esize, total)?
      }
    };
    if data.len() as u64 != total {
      return Err(Hdf5Error::malformed(
        at,
        format!("{} bytes of data for {numel} elements of {esize} bytes", data.len()),
      ));
    }

    Ok(data)
  }

  /// Assembles a chunked dataset from the chunks under `btree`.
  fn read_chunked(
    &mut self,
    dataset: &Dataset,
    leaves: Vec<ChunkEntry>,
    chunk: &[u64],
    esize: u64,
    total: u64,
  ) -> Result<Vec<u8>> {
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

    let mut out = vec![0; to_usize(total)];
    let mut covered = 0_u64;
    let mut placed = HashSet::new();
    for leaf in leaves {
      // A chunk written twice would hide a missing one from the coverage count.
      if !placed.insert(leaf.offsets.clone()) {
        return Err(Hdf5Error::malformed(at, format!("two chunks at {:?}", leaf.offsets)));
      }
      let from = self.absolute(leaf.address, at)?;
      let raw = self.reader.bytes(from, leaf.bytes)?;
      let data = unfilter(raw, &dataset.filters, leaf.mask, chunk_bytes, from)?;
      covered += place_chunk(&mut out, &data, shape, chunk, &leaf.offsets, esize, from)?;
    }
    if covered * esize != total {
      return Err(Hdf5Error::unsupported(
        at,
        "chunks that leave part of the dataset unwritten (a fill value)",
      ));
    }

    Ok(out)
  }

  /// Collects the leaf entries (one per chunk) under the chunk B-tree node at `address`.
  fn chunk_leaves(
    &mut self,
    address: u64,
    rank: usize,
    (depth, seen): (usize, &mut HashSet<u64>),
    out: &mut Vec<ChunkEntry>,
  ) -> Result<()> {
    let (level, entries) = self.chunk_node(address, rank, depth, seen)?;
    for entry in entries {
      if level == 0 {
        out.push(entry);
      } else {
        self.chunk_leaves(entry.address, rank, (depth + 1, &mut *seen), out)?;
      }
    }

    Ok(())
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
        format!("attribute {} is not variable-length", attribute.name),
      ));
    };
    let base = base.size(self.offsets);
    let pointer = attribute.dtype.size(self.offsets);
    let mut out = Vec::new();
    for raw in attribute.data.chunks_exact(pointer) {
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
      let head = self.reader.bytes(at, head_len)?;
      let mut c = Cursor::new(&head, at);
      c.expect(*b"GCOL", "global heap collection")?;
      c.skip(4)?;
      let size = c.uint(self.lengths)?;
      let body = self.reader.bytes(at + head_len, size.saturating_sub(head_len))?;
      let mut c = Cursor::new(&body, at + head_len);
      let mut objects = HashMap::new();
      while c.remaining() >= 8 + usize::from(self.lengths) {
        let index = c.u16()?;
        c.skip(6)?;
        let len = to_usize(c.uint(self.lengths)?);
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

/// One child of a chunk B-tree node.
struct ChunkEntry {
  /// The chunk's stored size in bytes.
  bytes: u64,
  /// Which filters were skipped for it (bit `i` for filter `i`).
  mask: u32,
  /// Its first element's coordinates, slowest dimension first.
  offsets: Vec<u64>,
  /// Its address (relative), or a child node's at a level above 0.
  address: u64,
}

/// Undoes `filters` (in reverse write order, skipping those `mask` marks) on one chunk read at `at`; the result must
/// be `want` bytes.
fn unfilter(mut data: Vec<u8>, filters: &[Filter], mask: u32, want: u64, at: u64) -> Result<Vec<u8>> {
  for (index, filter) in filters.iter().enumerate().rev() {
    if mask & (1 << index) != 0 {
      continue;
    }
    data = match *filter {
      Filter::Deflate => {
        // At most deflate's ~1032-fold expansion of the stored bytes, so a forged chunk shape allocates no more.
        let mut out = Vec::with_capacity(to_usize(want.min(data.len() as u64 * 1032)));
        flate2::read::ZlibDecoder::new(&data[..])
          .take(want + 1)
          .read_to_end(&mut out)
          .map_err(|e| Hdf5Error::malformed(at, format!("chunk does not inflate: {e}")))?;
        out
      }
      Filter::Shuffle(size) if size > 1 => {
        let n = data.len() / size;
        let mut out = vec![0; data.len()];
        for (byte, lane) in data[..n * size].chunks_exact(n).enumerate() {
          for (element, &b) in lane.iter().enumerate() {
            out[element * size + byte] = b;
          }
        }
        out[n * size..].copy_from_slice(&data[n * size..]);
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
  let extent: Vec<u64> = (0..rank).map(|d| chunk[d].min(shape[d] - offsets[d])).collect();
  let run = extent[rank - 1];
  let mut index = vec![0_u64; rank - 1];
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
