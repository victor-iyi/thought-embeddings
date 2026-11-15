//! Object headers: the messages that make one object a group or a dataset, and its attributes.

use std::io::{Read, Seek};

use super::btree::MAX_DEPTH;
use super::error::{Hdf5Error, Result};
use super::file::{Hdf5File, absolute};
use super::io::Cursor;
use super::message::{self, Attribute, Dtype, Filter, Layout, Space};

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
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Char, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let text = Value::Char(Char::from_text("hi"));
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("t", &text)], WriteOptions::default())?))?;
  /// let root = file.object(file.root())?;
  /// let t = file.child(root.as_group().expect("the root is a group"), "t")?.expect("the file holds it");
  /// let t = file.object(t)?;
  ///
  /// assert_eq!(t.attribute("MATLAB_class").and_then(|a| a.text()).as_deref(), Some("char"));
  /// assert_eq!(t.attribute("MATLAB_int_decode").and_then(|a| a.integer()), Some(2), "UTF-16 code units");
  /// assert!(t.attribute("MATLAB_empty").is_none());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn attribute(&self, name: &str) -> Option<&Attribute> {
    self.attributes.iter().find(|a| a.name() == name)
  }

  /// The group this object is, or `None` for a dataset.
  #[must_use]
  pub fn as_group(&self) -> Option<&Group> {
    match &self.kind {
      ObjectKind::Group(group) => Some(group),
      ObjectKind::Dataset(_) => None,
    }
  }

  /// The dataset this object is, or `None` for a group.
  #[must_use]
  pub fn as_dataset(&self) -> Option<&Dataset> {
    match &self.kind {
      ObjectKind::Dataset(dataset) => Some(dataset),
      ObjectKind::Group(_) => None,
    }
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
  pub(super) btree: u64,
  /// The local heap (relative address).
  pub(super) heap: u64,
}

/// A dataset: its shape, element type and where its data is.
///
/// HDF5 lists the slowest dimension first and MATLAB the fastest, so `space.shape` is a MATLAB array's dims
/// reversed: a `105 x 4760` matrix has the shape `[4760, 105]`, and its bytes are already in MATLAB's column order.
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
  pub(super) at: u64,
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
  /// Reads the object header at `address` (relative): its attributes and whether it is a group or a dataset.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Unsupported`] for a version 2 object header, a shared message, a new-style (link) group, or a
  /// message this reader does not decode; [`Hdf5Error::Malformed`] for a header that is neither a group nor a
  /// dataset or does not hold together; [`Hdf5Error::Io`] if it cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::{Hdf5File, ObjectKind};
  /// use the_adapter::mat::{Data, Numeric, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let value = Value::Numeric(Numeric::new([2, 3], Data::F32(vec![0.5; 6])));
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &value)], WriteOptions::default())?))?;
  ///
  /// // The root is a group; an address it lists (or a reference holds) names another object.
  /// let root = file.object(file.root())?;
  /// assert!(matches!(root.kind, ObjectKind::Group(_)));
  ///
  /// let (name, address) = file.members(root.as_group().expect("a group"))?.remove(0);
  /// let v = file.object(address)?;
  /// assert_eq!((name.as_str(), v.address), ("v", address));
  ///
  /// // HDF5 lists MATLAB's `2 x 3` slowest dimension first.
  /// assert_eq!(v.as_dataset().expect("a matrix is a dataset").space.shape, [3, 2]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn object(&mut self, address: u64) -> Result<Object> {
    let at = self.absolute(address, address)?;
    let prefix: [u8; 16] = self.reader.array(at)?;

    if prefix[..4] == *b"OHDR" {
      return Err(Hdf5Error::unsupported(at, "a version 2 object header"));
    }

    #[cfg(test)]
    {
      self.headers += 1;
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

  /// Reads the first `count` messages of the object header at `at` into `parts`.
  ///
  /// The messages lie in `blocks`, which continuation messages extend. Each is read from the cached block it lies in.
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
}
