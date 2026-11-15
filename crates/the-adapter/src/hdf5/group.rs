//! Old-style groups: the members listed by a symbol-table B-tree and the local heap of their names.

use std::io::{Read, Seek};

use super::error::{Hdf5Error, Result};
use super::file::Hdf5File;
use super::io::{Cursor, to_usize};
use super::object::Group;

// More than a struct's fields or a file's variables need, kept so the next group allocates nothing; the list of a
// group of hundreds of thousands of referenced objects is given back.
/// The most member entries kept allocated between two listings.
const KEPT_SYMBOLS: usize = 1 << 12;

impl<R: Read + Seek> Hdf5File<R> {
  /// The members of `group` as (name, address) pairs, in the B-tree's (name) order.
  ///
  /// Names sort by their bytes, so MATLAB's hidden `#refs#` group comes before every variable.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] if the B-tree, its symbol nodes or the local heap do not hold together;
  /// [`Hdf5Error::Io`] if they cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::{Cell, Value};
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let cell = Value::Cell(Cell { dims: [1, 1].into(), items: vec![Value::Empty] });
  /// let bytes = write_mat73(&[("b", &cell), ("a", &Value::Empty)], WriteOptions::default())?;
  ///
  /// let mut file = Hdf5File::open(Cursor::new(bytes))?;
  /// let root = file.object(file.root())?;
  /// let members = file.members(root.as_group().expect("the root is a group"))?;
  ///
  /// let names: Vec<&str> = members.iter().map(|(name, _)| name.as_str()).collect();
  /// assert_eq!(names, ["a", "b"], "in name order, whatever order they were written in");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn members(&mut self, group: &Group) -> Result<Vec<(String, u64)>> {
    let mut members = Vec::new();

    self.for_each_member(group, |name, address| {
      members.push((String::from_utf8_lossy(name).into_owned(), address));
    })?;

    Ok(members)
  }

  /// The address of the member of `group` named `name`, or `None` if it has no such member.
  ///
  /// The group's member list is read through once, without building it.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::members`].
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::hdf5::Hdf5File;
  /// use the_adapter::mat::Value;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &Value::Empty)], WriteOptions::default())?))?;
  /// let root = file.object(file.root())?;
  /// let group = root.as_group().expect("the root is a group");
  ///
  /// let v = file.child(group, "v")?.expect("the file holds it");
  /// assert!(file.object(v)?.as_dataset().is_some());
  /// assert_eq!(file.child(group, "w")?, None);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn child(&mut self, group: &Group, name: &str) -> Result<Option<u64>> {
    let mut found = None;

    self.for_each_member(group, |member, address| {
      if found.is_none() && member == name.as_bytes() {
        found = Some(address);
      }
    })?;

    Ok(found)
  }

  /// Calls `visit` with the name and the address of each member of `group`, in the B-tree's (name) order.
  ///
  /// The names are the local heap's own bytes, lent for the call: a caller that only compares or counts them
  /// allocates nothing.
  ///
  /// # Errors
  ///
  /// As [`Hdf5File::members`].
  pub(crate) fn for_each_member(&mut self, group: &Group, mut visit: impl FnMut(&[u8], u64)) -> Result<()> {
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

    let mut symbols = std::mem::take(&mut self.scratch.symbols);

    // Every symbol first, then the names: the heap's bytes are borrowed from the cache only once nothing else reads.
    let visited = self.symbols(group.btree, &mut symbols).and_then(|()| {
      let names = self.reader.bytes_ref(data_at, data_len)?;

      for &(name_at, address) in &symbols {
        let tail = names
          .get(name_at..)
          .ok_or_else(|| Hdf5Error::malformed(data_at, format!("name offset {name_at} past the local heap")))?;

        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        visit(&tail[..end], address);
      }

      Ok(())
    });

    symbols.clear();
    symbols.shrink_to(KEPT_SYMBOLS);
    self.scratch.symbols = symbols;

    visited
  }

  /// Appends to `out`, in the tree's order, every symbol under the group B-tree node at `btree`.
  ///
  /// A symbol is its name's offset in the local heap and its object's address.
  fn symbols(&mut self, btree: u64, out: &mut Vec<(usize, u64)>) -> Result<()> {
    let mut nodes = std::mem::take(&mut self.scratch.symbol_nodes);

    // A group node's keys are offsets into the local heap (one length each); its leaves' children are symbol nodes.
    let key_len = u64::from(self.lengths);

    let listed = self
      .btree_leaves(btree, 0, key_len, |_, node| {
        nodes.push(node);

        Ok(())
      })
      .and_then(|()| nodes.iter().try_for_each(|&node| self.symbol_node(node, out)));

    nodes.clear();
    nodes.shrink_to(KEPT_SYMBOLS);
    self.scratch.symbol_nodes = nodes;

    listed
  }

  /// Appends to `out` the symbols of the symbol node at `address` (relative).
  fn symbol_node(&mut self, address: u64, out: &mut Vec<(usize, u64)>) -> Result<()> {
    let (offsets, entry) = (self.offsets, 2 * u64::from(self.offsets) + 24);
    let at = self.absolute(address, address)?;
    let head: [u8; 8] = self.reader.array(at)?;
    let mut c = Cursor::new(&head, at);
    c.expect(*b"SNOD", "symbol table node")?;
    c.skip(2)?;

    let count = u64::from(c.u16()?);
    let body = self.reader.bytes_ref(at + 8, count * entry)?;
    let mut c = Cursor::new(body, at + 8);
    out.reserve(to_usize(count));

    for _ in 0..count {
      let name_at = to_usize(c.uint(offsets)?);
      let address = c.uint(offsets)?;
      c.skip(24)?;
      out.push((name_at, address));
    }

    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use std::io::Cursor as Bytes;

  use super::*;
  use crate::hdf5::btree::KEPT_NODES;
  use crate::mat::Value;
  use crate::mat73::testing::{WriteOptions, write_mat73};

  #[test]
  fn listing_a_large_group_keeps_no_more_than_the_bounded_working_lists() {
    // More variables than the lists keep room for, all naming the one never-assigned value.
    let count = KEPT_SYMBOLS + 300;
    let names: Vec<String> = (0..count).map(|i| format!("v{i:05}")).collect();
    let variables: Vec<(&str, &Value)> = names.iter().map(|name| (name.as_str(), &Value::Empty)).collect();

    // Two entries to a node: a tree of more nodes than a walk keeps bookkeeping for.
    let options = WriteOptions {
      fanout: Some(2),
      ..WriteOptions::default()
    };

    let bytes = write_mat73(&variables, options).unwrap_or_else(|e| panic!("{e}"));
    let mut file = Hdf5File::open(Bytes::new(bytes)).unwrap_or_else(|e| panic!("{e}"));
    let root = file.object(file.root()).unwrap_or_else(|e| panic!("{e}"));
    let group = root.as_group().unwrap_or_else(|| panic!("the root is a group"));

    let mut seen = 0;

    let visited = file.for_each_member(group, |name, _| {
      // Names come in order, straight from the heap.
      assert_eq!(name, names[seen].as_bytes());
      seen += 1;
    });

    assert!(visited.is_ok(), "{visited:?}");
    assert_eq!(seen, count);

    let scratch = &file.scratch;

    assert!(
      scratch.symbols.capacity() <= KEPT_SYMBOLS,
      "{} symbols kept",
      scratch.symbols.capacity()
    );

    assert!(
      scratch.symbol_nodes.capacity() <= KEPT_SYMBOLS,
      "{} symbol nodes kept",
      scratch.symbol_nodes.capacity()
    );

    // A hash set rounds its room up, by less than twice.
    assert!(
      scratch.seen.capacity() <= 2 * KEPT_NODES && scratch.nodes.capacity() <= KEPT_NODES,
      "{} nodes seen and {} to visit kept",
      scratch.seen.capacity(),
      scratch.nodes.capacity()
    );

    // A lookup reads the same list through, and leaves the same bound behind.
    assert!(matches!(file.child(group, "v00007"), Ok(Some(_))));
    assert!(matches!(file.child(group, "nothing"), Ok(None)));
    assert!(file.scratch.symbols.capacity() <= KEPT_SYMBOLS);
  }
}
