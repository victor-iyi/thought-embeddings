//! Writing a group, a struct's `MATLAB_fields` attribute, and the object header every object opens with.

use super::encode::{Attr, attribute, string_dtype};
use super::{SIZE, UNDEFINED, Writer};

impl Writer {
  /// `MATLAB_fields`: the field names as variable-length sequences of one-byte strings in a global heap.
  pub(super) fn fields_attr(&mut self, fields: &[String]) -> Attr {
    let mut heap = b"GCOL".to_vec();
    heap.extend_from_slice(&[1, 0, 0, 0]);
    heap.extend_from_slice(&[0; SIZE]);

    for (index, name) in fields.iter().enumerate() {
      heap.extend_from_slice(&u16::try_from(index + 1).unwrap_or(u16::MAX).to_le_bytes());
      heap.extend_from_slice(&1_u16.to_le_bytes());
      heap.extend_from_slice(&[0; 4]);
      heap.extend_from_slice(&(name.len() as u64).to_le_bytes());
      heap.extend_from_slice(name.as_bytes());

      while !heap.len().is_multiple_of(8) {
        heap.push(0);
      }
    }

    heap.extend_from_slice(&[0; 16]);

    let size = heap.len() as u64;
    heap[8..16].copy_from_slice(&size.to_le_bytes());

    let collection = self.append(&heap);

    let mut data = Vec::new();

    for (index, name) in fields.iter().enumerate() {
      data.extend_from_slice(&u32::try_from(name.len()).unwrap_or(u32::MAX).to_le_bytes());
      data.extend_from_slice(&collection.to_le_bytes());
      data.extend_from_slice(&u32::try_from(index + 1).unwrap_or(u32::MAX).to_le_bytes());
    }

    let mut dtype = vec![0x19, 0, 0, 0];
    dtype.extend_from_slice(&16_u32.to_le_bytes());
    dtype.extend_from_slice(&string_dtype(1));

    Attr {
      name: "MATLAB_fields",
      dtype,
      dims: vec![fields.len() as u64],
      data,
    }
  }

  /// Writes a group of `members` (name, address) with `attrs`.
  ///
  /// A local heap of names, symbol nodes listing the members in name order, and a B-tree over the symbol nodes.
  pub(super) fn group(&mut self, members: &[(String, u64)], attrs: &[Attr]) -> u64 {
    let mut members = members.to_vec();
    members.sort_by(|a, b| a.0.cmp(&b.0));

    let mut names = vec![0_u8; 8];
    let mut offsets = Vec::new();

    for (name, _) in &members {
      offsets.push(names.len() as u64);
      names.extend_from_slice(name.as_bytes());
      names.push(0);

      while !names.len().is_multiple_of(8) {
        names.push(0);
      }
    }

    let data = self.append(&names);
    let mut heap = b"HEAP".to_vec();
    heap.extend_from_slice(&[0; 4]);
    heap.extend_from_slice(&(names.len() as u64).to_le_bytes());
    heap.extend_from_slice(&UNDEFINED.to_le_bytes());
    heap.extend_from_slice(&data.to_le_bytes());

    let heap = self.append(&heap);

    // Symbol nodes of as many members as the fanout allows; a group of no members still has one, which is empty.
    let fanout = self
      .options
      .fanout
      .map_or(usize::MAX, |fanout| usize::from(fanout.max(2)));
    let symbols: Vec<(u64, u64)> = offsets
      .iter()
      .copied()
      .zip(members.iter().map(|&(_, address)| address))
      .collect();
    let mut nodes = Vec::new();

    if symbols.is_empty() {
      self.symbol_node(&[]);
    }

    // A group B-tree's keys are names, as offsets into the heap: before a child, the last name before it (the
    // empty name at offset 0 for the first), and after the last child, the last name of all.
    let mut before = 0_u64;

    for group in symbols.chunks(fanout) {
      nodes.push((before.to_le_bytes().to_vec(), self.symbol_node(group)));
      before = group.last().map_or(before, |&(name, _)| name);
    }

    let tree = self.btree(0, nodes, &before.to_le_bytes());

    let mut table = tree.to_le_bytes().to_vec();
    table.extend_from_slice(&heap.to_le_bytes());

    self.header(&[(0x0011, table)], attrs)
  }

  /// Writes a symbol node of `symbols` (name offset in the local heap, object address); returns its address.
  fn symbol_node(&mut self, symbols: &[(u64, u64)]) -> u64 {
    let mut node = b"SNOD".to_vec();
    node.extend_from_slice(&[1, 0]);
    node.extend_from_slice(&u16::try_from(symbols.len()).unwrap_or(u16::MAX).to_le_bytes());

    for (name, address) in symbols {
      node.extend_from_slice(&name.to_le_bytes());
      node.extend_from_slice(&address.to_le_bytes());
      node.extend_from_slice(&[0; 24]);
    }

    self.append(&node)
  }

  /// Writes a version 1 object header of `messages` (type, body) and `attrs`; returns its address.
  ///
  /// With a block size in the options, the messages that do not fit the first block go to continuation blocks,
  /// each named by a continuation message at the end of the block before it.
  pub(super) fn header(&mut self, messages: &[(u16, Vec<u8>)], attrs: &[Attr]) -> u64 {
    let mut all: Vec<(u16, Vec<u8>)> = messages.to_vec();
    all.extend(attrs.iter().map(|a| (0x000c, attribute(a))));

    let encoded: Vec<Vec<u8>> = all.iter().map(|(kind, data)| message(*kind, data)).collect();

    // The blocks, in reading order: each takes messages until the next would pass the block size.
    let limit = self.options.header_block.unwrap_or(usize::MAX);
    let mut blocks: Vec<Vec<u8>> = vec![Vec::new()];

    for bytes in &encoded {
      if let Some(block) = blocks.last()
        && !block.is_empty()
        && block.len() + bytes.len() > limit
      {
        blocks.push(Vec::new());
      }

      if let Some(block) = blocks.last_mut() {
        block.extend_from_slice(bytes);
      }
    }

    // Written last block first, so each block knows the address of the one that continues it.
    let continuations = blocks.len() - 1;
    let mut next: Option<(u64, u64)> = None;

    for block in blocks.iter_mut().skip(1).rev() {
      link(block, next);
      next = Some((self.append(block), block.len() as u64));
    }

    let body = &mut blocks[0];
    link(body, next);

    // Version 1, a reserved byte, the message count, the reference count, then the first block's size and padding.
    let messages = u16::try_from(all.len() + continuations).unwrap_or(u16::MAX);
    let mut out = vec![1, 0];
    out.extend_from_slice(&messages.to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(body.len()).unwrap_or(u32::MAX).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(body);

    self.append(&out)
  }
}

/// One object header message of type `kind`: its 8-byte head, then `data` padded to 8 bytes.
fn message(kind: u16, data: &[u8]) -> Vec<u8> {
  let padded = data.len().div_ceil(8) * 8;
  let mut out = kind.to_le_bytes().to_vec();
  out.extend_from_slice(&u16::try_from(padded).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(&[0; 4]);
  out.extend_from_slice(data);
  out.resize(out.len() + padded - data.len(), 0);

  out
}

/// Ends header block `block` with a continuation message naming the next block, if there is one.
///
/// `next` is that block's address and length.
fn link(block: &mut Vec<u8>, next: Option<(u64, u64)>) {
  if let Some((address, length)) = next {
    let mut body = address.to_le_bytes().to_vec();
    body.extend_from_slice(&length.to_le_bytes());
    block.extend_from_slice(&message(0x0010, &body));
  }
}
