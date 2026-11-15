//! Version 1 B-tree nodes: the index of a group's members and of a dataset's chunks.

use std::collections::HashSet;
use std::io::{Read, Seek};

use super::error::{Hdf5Error, Result};
use super::file::Hdf5File;
use super::io::{Cursor, to_usize};

// Far beyond any real file's; a forged B-tree or continuation chain stops here instead of looping.
/// The deepest B-tree and the longest continuation chain followed.
pub(super) const MAX_DEPTH: usize = 64;

// Room for the tree of a group or a dataset of some thousands of entries, kept so the next walk allocates nothing;
// the bookkeeping of a larger tree (a forged one may have as many nodes as the file has room for) is given back.
/// The most B-tree nodes whose bookkeeping is kept allocated between two walks.
pub(super) const KEPT_NODES: usize = 1 << 10;

impl<R: Read + Seek> Hdf5File<R> {
  /// Visits, in the tree's order, every entry of the leaf nodes under the version 1 B-tree node at `root`.
  ///
  /// # Arguments
  ///
  /// * `root` - The root node's address (relative).
  /// * `kind` - The node type every node must have: 0 for a group's tree, 1 for a dataset's chunks.
  /// * `visit` - Called with each leaf entry's key and child address: a symbol node of a group, or a chunk.
  ///
  /// # Errors
  ///
  /// [`Hdf5Error::Malformed`] for a node of another type, a node reached twice, or a tree deeper than
  /// [`MAX_DEPTH`]; any error of `visit`; [`Hdf5Error::Io`] if a node cannot be read.
  pub(super) fn btree_leaves(
    &mut self,
    root: u64,
    kind: u8,
    key_len: u64,
    mut visit: impl FnMut(Cursor<'_>, u64) -> Result<()>,
  ) -> Result<()> {
    let mut seen = std::mem::take(&mut self.scratch.seen);
    let mut nodes = std::mem::take(&mut self.scratch.nodes);

    nodes.push((root, 0));

    let walked = self.walk_btree(kind, key_len, &mut seen, &mut nodes, &mut visit);

    seen.clear();
    seen.shrink_to(KEPT_NODES);
    nodes.clear();
    nodes.shrink_to(KEPT_NODES);

    self.scratch.seen = seen;
    self.scratch.nodes = nodes;

    walked
  }

  /// Visits the nodes waiting in `nodes` and every node under them, calling `visit` for each leaf entry.
  ///
  /// `nodes` holds (address, depth) pairs, the next one last.
  fn walk_btree(
    &mut self,
    kind: u8,
    key_len: u64,
    seen: &mut HashSet<u64>,
    nodes: &mut Vec<(u64, usize)>,
    visit: &mut impl FnMut(Cursor<'_>, u64) -> Result<()>,
  ) -> Result<()> {
    while let Some((address, depth)) = nodes.pop() {
      let (level, entries, at) = self.btree_head(address, kind, depth, seen)?;
      let first = nodes.len();

      self.btree_entries(at, entries, key_len, |key, child| {
        if level == 0 {
          return visit(key, child);
        }

        nodes.push((child, depth + 1));

        Ok(())
      })?;

      // The node's first child is visited next, so the leaves come out in the tree's order.
      nodes[first..].reverse();
    }

    Ok(())
  }

  /// Reads the head of the version 1 B-tree node at `address`, checking it is of type `kind` (0 groups, 1 chunks).
  ///
  /// Returns its level, its entry count and the absolute offset of its first key.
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
}
