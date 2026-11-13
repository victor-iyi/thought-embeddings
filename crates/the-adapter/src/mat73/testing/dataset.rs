//! Writing a dataset: compact, contiguous, or chunked and deflated.

use std::io::Write as _;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use super::encode::{Attr, compact, dataspace};
use super::{UNDEFINED, Writer};

impl Writer {
  /// Writes a dataset of MATLAB dims `dims` holding `bytes` of type `dtype`, laid out per the options.
  pub(super) fn dataset(&mut self, dims: &[u32], dtype: &[u8], bytes: &[u8], attrs: &[Attr]) -> std::io::Result<u64> {
    let shape: Vec<u64> = dims.iter().rev().map(|&d| u64::from(d)).collect();
    let mut messages = vec![(0x0001, dataspace(&shape)), (0x0003, dtype.to_vec())];

    if bytes.len() <= self.options.compact_up_to {
      messages.push((0x0008, compact(bytes)?));
    } else if let Some(chunk) = self.chunk_shape(&shape) {
      let esize = bytes.len() / usize::try_from(shape.iter().product::<u64>().max(1)).unwrap_or(usize::MAX);
      let btree = self.chunked(bytes, &shape, &chunk, esize)?;
      let mut layout = vec![3, 2, u8::try_from(shape.len() + 1).unwrap_or(u8::MAX)];
      layout.extend_from_slice(&btree.to_le_bytes());

      for d in chunk {
        layout.extend_from_slice(&u32::try_from(d).unwrap_or(u32::MAX).to_le_bytes());
      }

      layout.extend_from_slice(&u32::try_from(esize).unwrap_or(u32::MAX).to_le_bytes());
      messages.push((0x0008, layout));
      messages.push((0x000b, self.filters(esize)));
    } else {
      let at = self.append(bytes);
      let mut layout = vec![3, 1];
      layout.extend_from_slice(&at.to_le_bytes());
      layout.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
      messages.push((0x0008, layout));
    }

    Ok(self.header(&messages, attrs))
  }

  /// The chunk shape for a dataset of `shape`, or `None` if the options store it contiguously.
  ///
  /// It is the asked-for shape, no longer than the dataset in any dimension.
  fn chunk_shape(&self, shape: &[u64]) -> Option<Vec<u64>> {
    let chunk = self.options.chunk?;

    // A 2-D dataset always; one of any other number of dimensions (but a scalar) only when asked.
    let chunked = shape.len() == 2 || (self.options.chunk_any_rank && !shape.is_empty());

    if !chunked {
      return None;
    }

    Some(
      shape
        .iter()
        .enumerate()
        .map(|(d, &size)| chunk[d.min(1)].clamp(1, size.max(1)))
        .collect(),
    )
  }

  /// The filters of a chunked dataset of `esize`-byte elements, as (filter id, its one parameter).
  ///
  /// Shuffle (if asked) then deflate.
  fn pipeline(&self, esize: usize) -> Vec<(u16, u32)> {
    let mut filters = Vec::new();

    if self.options.shuffle {
      filters.push((2, u32::try_from(esize).unwrap_or(u32::MAX)));
    }

    filters.push((1, 3));

    filters
  }

  /// The filter pipeline message of a chunked dataset of `esize`-byte elements.
  fn filters(&self, esize: usize) -> Vec<u8> {
    let filters = self.pipeline(esize);
    let mut out = vec![1, u8::try_from(filters.len()).unwrap_or(u8::MAX), 0, 0, 0, 0, 0, 0];

    for (id, value) in filters {
      out.extend_from_slice(&id.to_le_bytes());
      out.extend_from_slice(&0_u16.to_le_bytes());
      out.extend_from_slice(&0_u16.to_le_bytes());
      out.extend_from_slice(&1_u16.to_le_bytes());
      out.extend_from_slice(&value.to_le_bytes());
      out.extend_from_slice(&[0; 4]);
    }

    out
  }

  /// Writes `bytes` (HDF5 shape `shape`) as `chunk`-shaped chunks under a B-tree; returns the B-tree's address.
  ///
  /// Each chunk is deflated unless the options store it plain.
  fn chunked(&mut self, bytes: &[u8], shape: &[u64], chunk: &[u64], esize: usize) -> std::io::Result<u64> {
    // Every filter's bit: a chunk stored plain skipped them all.
    let skipped = (1_u32 << self.pipeline(esize).len()) - 1;
    let mut entries = Vec::new();
    let mut offsets = vec![0_u64; shape.len()];

    loop {
      let mut data = cut(bytes, shape, chunk, &offsets, esize);

      let plain = self
        .options
        .plain_every
        .is_some_and(|every| every > 0 && (entries.len() + 1).is_multiple_of(every));

      let mask = if plain {
        skipped
      } else {
        if self.options.shuffle && esize > 1 {
          data = shuffled(&data, esize);
        }

        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
        encoder.write_all(&data)?;
        data = encoder.finish()?;

        0
      };

      let at = self.append(&data);
      let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
      entries.push((chunk_key(size, mask, &offsets), at));

      // The next chunk: the last dimension moves fastest, as the B-tree orders them.
      let mut d = shape.len();

      loop {
        if d == 0 {
          return Ok(self.btree(1, entries, &chunk_key(0, 0, shape)));
        }

        d -= 1;
        offsets[d] += chunk[d];

        if offsets[d] < shape[d] {
          break;
        }

        offsets[d] = 0;
      }
    }
  }

  /// Writes a version 1 B-tree of node type `kind` over `entries` and returns its root's address.
  ///
  /// Each entry is the key before a child and the child's address; `closing` is the key after the last child. A node
  /// holds at most the options' fanout of children: more are split over several nodes, under as many levels of
  /// parents as it takes to end in one root.
  pub(super) fn btree(&mut self, kind: u8, mut entries: Vec<(Vec<u8>, u64)>, closing: &[u8]) -> u64 {
    let fanout = self
      .options
      .fanout
      .map_or(usize::MAX, |fanout| usize::from(fanout.max(2)));
    let mut level = 0_u8;

    loop {
      let mut parents = Vec::new();
      let mut nodes = entries.chunks(fanout).peekable();

      // A tree of nothing is still one node: no children, one key.
      if nodes.peek().is_none() {
        return self.btree_node(kind, level, &[], closing);
      }

      while let Some(children) = nodes.next() {
        // A node's last key is its right sibling's first.
        let last = nodes.peek().map_or(closing, |next| &next[0].0);
        let at = self.btree_node(kind, level, children, last);

        parents.push((children[0].0.clone(), at));
      }

      if let [(_, root)] = parents[..] {
        return root;
      }

      entries = parents;
      level += 1;
    }
  }

  /// Writes one B-tree node of `children` (the key before each, and its address) closed by the key `last`.
  fn btree_node(&mut self, kind: u8, level: u8, children: &[(Vec<u8>, u64)], last: &[u8]) -> u64 {
    let mut node = b"TREE".to_vec();
    node.extend_from_slice(&[kind, level]);
    node.extend_from_slice(&u16::try_from(children.len()).unwrap_or(u16::MAX).to_le_bytes());
    node.extend_from_slice(&UNDEFINED.to_le_bytes());
    node.extend_from_slice(&UNDEFINED.to_le_bytes());

    for (key, child) in children {
      node.extend_from_slice(key);
      node.extend_from_slice(&child.to_le_bytes());
    }

    node.extend_from_slice(last);

    self.append(&node)
  }
}

/// A chunk B-tree key: the chunk's stored size, its filter mask, its offsets, and the element offset (always 0).
fn chunk_key(size: u32, mask: u32, offsets: &[u64]) -> Vec<u8> {
  let mut key = size.to_le_bytes().to_vec();
  key.extend_from_slice(&mask.to_le_bytes());

  for offset in offsets.iter().chain(&[0]) {
    key.extend_from_slice(&offset.to_le_bytes());
  }

  key
}

/// The bytes of the `chunk`-shaped chunk at `offsets` of `bytes`, with zeros where it runs past the dataset.
///
/// `bytes` is a dataset of `shape` with `esize`-byte elements.
fn cut(bytes: &[u8], shape: &[u64], chunk: &[u64], offsets: &[u64], esize: usize) -> Vec<u8> {
  let rank = shape.len();
  let run = index(chunk[rank - 1].min(shape[rank - 1] - offsets[rank - 1])) * esize;
  let mut data = vec![0_u8; index(chunk.iter().product()) * esize];
  let mut within = vec![0_u64; rank - 1];

  loop {
    // Where this run along the last dimension starts, in the dataset and in the chunk.
    let (mut from, mut to) = (0, 0);

    for d in 0..rank - 1 {
      from = from * shape[d] + offsets[d] + within[d];
      to = to * chunk[d] + within[d];
    }

    let from = index(from * shape[rank - 1] + offsets[rank - 1]) * esize;
    let to = index(to * chunk[rank - 1]) * esize;
    data[to..to + run].copy_from_slice(&bytes[from..from + run]);

    // The next run inside the dataset, the last of the leading dimensions moving fastest.
    let mut d = rank - 1;

    loop {
      if d == 0 {
        return data;
      }

      d -= 1;
      within[d] += 1;

      if within[d] < chunk[d].min(shape[d] - offsets[d]) {
        break;
      }

      within[d] = 0;
    }
  }
}

/// `data` byte-shuffled: every element's first byte, then every second byte, and so on.
fn shuffled(data: &[u8], esize: usize) -> Vec<u8> {
  let n = data.len() / esize;
  let mut out = vec![0; data.len()];

  for (element, value) in data.chunks_exact(esize).enumerate() {
    for (byte, &b) in value.iter().enumerate() {
      out[byte * n + element] = b;
    }
  }

  out
}

/// A count or position as a `usize` (a test file never holds more than memory).
fn index(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}
