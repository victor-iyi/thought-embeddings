//! A MAT v7.3 writer for building test files, laid out the way MATLAB lays its own out.
//!
//! It writes a 512-byte MATLAB header, a version 0 superblock, version 1 object headers, symbol-table groups,
//! compact, contiguous or chunked (deflated, optionally shuffled) datasets, object references, and `MATLAB_fields` as
//! variable-length strings in a global heap: exactly what [`super::Mat73File`] and the HDF5 reader under it accept.
//! Values never assigned ([`Value::Empty`]) share one `canonical empty` dataset, as MATLAB's do.
//!
//! Behind the `testing` feature, meant for dev-dependencies only, so no producer's build carries it.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::{Cell, Data, Numeric, Value};
//! use the_adapter::mat73::Mat73File;
//! use the_adapter::mat73::testing::{WriteOptions, write_mat73};
//!
//! // A cell of a chunked 105 x 40 double matrix and a never-assigned value.
//! let samples = Value::Numeric(Numeric::new([105, 40], Data::F64((0..4200).map(f64::from).collect())));
//! let value = Value::Cell(Cell { dims: [1, 2].into(), items: vec![samples, Value::Empty] });
//! let bytes = write_mat73(&[("c", &value)], WriteOptions::default())?;
//!
//! assert_eq!(Mat73File::open(Cursor::new(bytes))?.read("c")?, Some(value));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::Write as _;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::mat::{Data, Value};

/// How to lay datasets out; the default is MATLAB's own: small ones compact, the rest chunked and deflated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
  /// Datasets of at most this many bytes are stored in their object header.
  pub compact_up_to: usize,
  /// The chunk shape (HDF5 order: slowest dimension first) of every larger 2-D dataset, or `None` to store them
  /// contiguously.
  pub chunk: Option<[u64; 2]>,
  /// Byte-shuffle chunks before deflating them.
  pub shuffle: bool,
}

impl Default for WriteOptions {
  fn default() -> Self {
    Self {
      compact_up_to: 512,
      chunk: Some([16, 52]),
      shuffle: false,
    }
  }
}

/// Bytes per address and per length.
const SIZE: usize = 8;

/// The undefined address.
const UNDEFINED: u64 = u64::MAX;

/// Writes `variables` as a MAT v7.3 file.
///
/// # Errors
///
/// [`std::io::Error`] if a chunk cannot be deflated (it never fails in memory) or a value is too large for a
/// compact dataset's 16-bit size.
pub fn write_mat73(variables: &[(&str, &Value)], options: WriteOptions) -> std::io::Result<Vec<u8>> {
  let mut writer = Writer {
    buf: vec![0; 96],
    options,
    canonical_empty: None,
  };

  let mut members = Vec::new();

  for (name, value) in variables {
    members.push(((*name).to_owned(), writer.value(value)?));
  }

  let root = writer.group(&members, &[]);

  // The superblock: version 0, 8-byte addresses and lengths, base address 512 (after the user block).
  let eof = writer.buf.len() as u64;
  let mut head = Vec::with_capacity(96);
  head.extend_from_slice(b"\x89HDF\r\n\x1a\n");
  head.extend_from_slice(&[0, 0, 0, 0, 0, 8, 8, 0]);
  head.extend_from_slice(&4_u16.to_le_bytes());
  head.extend_from_slice(&16_u16.to_le_bytes());
  head.extend_from_slice(&0_u32.to_le_bytes());

  for address in [512, UNDEFINED, eof, UNDEFINED, 0, root] {
    head.extend_from_slice(&address.to_le_bytes());
  }

  head.extend_from_slice(&[0; 24]);
  writer.buf[..96].copy_from_slice(&head);

  let mut out = Vec::with_capacity(512 + writer.buf.len());

  let mut text =
    "MATLAB 7.3 MAT-file, Platform: test, Created on: Thu Jan  1 00:00:00 1970 HDF5 schema 1.00 .".to_owned();

  while text.len() < 116 {
    text.push(' ');
  }

  out.extend_from_slice(text.as_bytes());
  out.extend_from_slice(&[0; 8]);
  out.extend_from_slice(&0x0200_u16.to_le_bytes());
  out.extend_from_slice(b"IM");
  out.resize(512, 0);
  out.extend_from_slice(&writer.buf);

  Ok(out)
}

/// The file being written: the HDF5 region, addressed from its start.
struct Writer {
  /// The HDF5 region; a position in it is an address.
  buf: Vec<u8>,
  /// Layout choices.
  options: WriteOptions,
  /// The shared `canonical empty` dataset, once written.
  canonical_empty: Option<u64>,
}

/// An attribute to write: name, datatype message, dataspace dims, raw data.
struct Attr {
  /// Its name.
  name: &'static str,
  /// Its datatype message.
  dtype: Vec<u8>,
  /// Its dims (empty for a scalar).
  dims: Vec<u64>,
  /// Its data.
  data: Vec<u8>,
}

impl Writer {
  /// Appends `bytes` 8-byte aligned; returns their address.
  fn append(&mut self, bytes: &[u8]) -> u64 {
    while !self.buf.len().is_multiple_of(8) {
      self.buf.push(0);
    }

    let at = self.buf.len() as u64;
    self.buf.extend_from_slice(bytes);

    at
  }

  /// Writes `value` as an object; returns its address.
  fn value(&mut self, value: &Value) -> std::io::Result<u64> {
    match value {
      Value::Empty => {
        if let Some(at) = self.canonical_empty {
          return Ok(at);
        }

        let at = self.empty("canonical empty", &[0, 0])?;
        self.canonical_empty = Some(at);

        Ok(at)
      }
      Value::Numeric(n) if n.dims.numel() == 0 => self.empty(n.class().name(), &n.dims),
      Value::Numeric(n) => {
        let (dtype, bytes) = numeric(&n.real);
        let class = string_attr("MATLAB_class", n.class().name());

        self.dataset(&n.dims, &dtype, &bytes, &[class])
      }
      Value::Logical(l) if l.dims.numel() == 0 => self.empty("logical", &l.dims),
      Value::Logical(l) => {
        let bytes: Vec<u8> = l.data.iter().map(|&b| u8::from(b)).collect();
        let attrs = [string_attr("MATLAB_class", "logical"), int_attr("MATLAB_int_decode", 1)];

        self.dataset(&l.dims, &int_dtype(1, false), &bytes, &attrs)
      }
      Value::Char(c) if c.dims.numel() == 0 => self.empty("char", &c.dims),
      Value::Char(c) => {
        let bytes: Vec<u8> = c.units.iter().flat_map(|u| u.to_le_bytes()).collect();
        let attrs = [string_attr("MATLAB_class", "char"), int_attr("MATLAB_int_decode", 2)];

        self.dataset(&c.dims, &int_dtype(2, false), &bytes, &attrs)
      }
      Value::Cell(c) if c.dims.numel() == 0 => self.empty("cell", &c.dims),
      Value::Cell(c) => {
        let refs = c
          .items
          .iter()
          .map(|item| self.value(item))
          .collect::<std::io::Result<Vec<_>>>()?;

        let bytes: Vec<u8> = refs.iter().flat_map(|r| r.to_le_bytes()).collect();

        self.dataset(
          &c.dims,
          &reference_dtype(),
          &bytes,
          &[string_attr("MATLAB_class", "cell")],
        )
      }
      Value::Struct(s) if s.dims.numel() == 0 => self.empty("struct", &s.dims),
      Value::Struct(s) => {
        let fields = s.fields.len();
        let mut members = Vec::with_capacity(fields);

        if s.dims.numel() == 1 {
          for (name, value) in s.fields.iter().zip(&s.values) {
            members.push((name.clone(), self.value(value)?));
          }
        } else {
          // Element-major values; each field becomes a dataset of one reference per element.
          let mut refs = vec![Vec::new(); fields];

          for (index, value) in s
            .values
            .iter()
            .enumerate()
            .take(if fields == 0 { 0 } else { usize::MAX })
          {
            let address = self.value(value)?;
            refs[index % fields].extend_from_slice(&address.to_le_bytes());
          }

          for (name, bytes) in s.fields.iter().zip(refs) {
            members.push((name.clone(), self.dataset(&s.dims, &reference_dtype(), &bytes, &[])?));
          }
        }

        let names = self.fields_attr(&s.fields);

        Ok(self.group(&members, &[string_attr("MATLAB_class", "struct"), names]))
      }
    }
  }

  /// Writes an empty array of class `class` marked `MATLAB_empty`, its data the dims.
  fn empty(&mut self, class: &str, dims: &[u32]) -> std::io::Result<u64> {
    let bytes: Vec<u8> = dims.iter().flat_map(|&d| u64::from(d).to_le_bytes()).collect();
    let space = dataspace(&[dims.len() as u64]);
    let layout = compact(&bytes)?;
    let attrs = [string_attr("MATLAB_class", class), uint8_attr("MATLAB_empty", 1)];

    Ok(self.header(
      &[(0x0001, space), (0x0003, int_dtype(8, false)), (0x0008, layout)],
      &attrs,
    ))
  }

  /// Writes a dataset of MATLAB dims `dims` holding `bytes` of type `dtype`, laid out per the options.
  fn dataset(&mut self, dims: &[u32], dtype: &[u8], bytes: &[u8], attrs: &[Attr]) -> std::io::Result<u64> {
    let shape: Vec<u64> = dims.iter().rev().map(|&d| u64::from(d)).collect();
    let mut messages = vec![(0x0001, dataspace(&shape)), (0x0003, dtype.to_vec())];

    if bytes.len() <= self.options.compact_up_to {
      messages.push((0x0008, compact(bytes)?));
    } else if let (Some(chunk), 2) = (self.options.chunk, shape.len()) {
      let esize = bytes.len() / usize::try_from(shape.iter().product::<u64>().max(1)).unwrap_or(usize::MAX);
      let (btree, chunk) = self.chunked(bytes, &shape, chunk, esize)?;
      let mut layout = vec![3, 2, 3];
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

  /// The filter pipeline message: shuffle (if asked) then deflate.
  fn filters(&self, esize: usize) -> Vec<u8> {
    let mut filters: Vec<(u16, u32)> = Vec::new();

    if self.options.shuffle {
      filters.push((2, u32::try_from(esize).unwrap_or(u32::MAX)));
    }

    filters.push((1, 3));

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

  /// Writes `bytes` (HDF5 shape `shape`) as `chunk`-shaped deflated chunks under a one-node B-tree; returns the
  /// B-tree's address and the chunk shape used.
  fn chunked(
    &mut self,
    bytes: &[u8],
    shape: &[u64],
    chunk: [u64; 2],
    esize: usize,
  ) -> std::io::Result<(u64, [u64; 2])> {
    let chunk = [chunk[0].clamp(1, shape[0].max(1)), chunk[1].clamp(1, shape[1].max(1))];
    let mut entries = Vec::new();
    let mut row = 0;

    while row < shape[0] {
      let mut col = 0;

      while col < shape[1] {
        let mut data = vec![0_u8; index(chunk[0] * chunk[1]) * esize];

        for r in 0..chunk[0].min(shape[0] - row) {
          let n = index(chunk[1].min(shape[1] - col)) * esize;
          let from = index((row + r) * shape[1] + col) * esize;
          let to = index(r * chunk[1]) * esize;
          data[to..to + n].copy_from_slice(&bytes[from..from + n]);
        }

        if self.options.shuffle && esize > 1 {
          let n = data.len() / esize;
          let mut shuffled = vec![0; data.len()];

          for (element, value) in data.chunks_exact(esize).enumerate() {
            for (byte, &b) in value.iter().enumerate() {
              shuffled[byte * n + element] = b;
            }
          }

          data = shuffled;
        }

        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
        encoder.write_all(&data)?;

        let packed = encoder.finish()?;
        let at = self.append(&packed);
        entries.push((u32::try_from(packed.len()).unwrap_or(u32::MAX), [row, col], at));
        col += chunk[1];
      }

      row += chunk[0];
    }

    let mut node = b"TREE".to_vec();
    node.extend_from_slice(&[1, 0]);
    node.extend_from_slice(&u16::try_from(entries.len()).unwrap_or(u16::MAX).to_le_bytes());
    node.extend_from_slice(&UNDEFINED.to_le_bytes());
    node.extend_from_slice(&UNDEFINED.to_le_bytes());

    for (size, [r, c], at) in &entries {
      node.extend_from_slice(&size.to_le_bytes());
      node.extend_from_slice(&0_u32.to_le_bytes());

      for offset in [*r, *c, 0] {
        node.extend_from_slice(&offset.to_le_bytes());
      }

      node.extend_from_slice(&at.to_le_bytes());
    }

    node.extend_from_slice(&0_u32.to_le_bytes());
    node.extend_from_slice(&0_u32.to_le_bytes());

    for offset in [shape[0], shape[1], 0] {
      node.extend_from_slice(&offset.to_le_bytes());
    }

    Ok((self.append(&node), chunk))
  }

  /// `MATLAB_fields`: the field names as variable-length sequences of one-byte strings in a global heap.
  fn fields_attr(&mut self, fields: &[String]) -> Attr {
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

  /// Writes a group of `members` (name, address) with `attrs`: a local heap of names, one symbol node, a one-node
  /// B-tree.
  fn group(&mut self, members: &[(String, u64)], attrs: &[Attr]) -> u64 {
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

    let mut snod = b"SNOD".to_vec();
    snod.extend_from_slice(&[1, 0]);
    snod.extend_from_slice(&u16::try_from(members.len()).unwrap_or(u16::MAX).to_le_bytes());

    for ((_, address), offset) in members.iter().zip(&offsets) {
      snod.extend_from_slice(&offset.to_le_bytes());
      snod.extend_from_slice(&address.to_le_bytes());
      snod.extend_from_slice(&[0; 24]);
    }

    let snod = self.append(&snod);

    let mut tree = b"TREE".to_vec();
    let entries = u16::from(!members.is_empty());
    tree.extend_from_slice(&[0, 0]);
    tree.extend_from_slice(&entries.to_le_bytes());
    tree.extend_from_slice(&UNDEFINED.to_le_bytes());
    tree.extend_from_slice(&UNDEFINED.to_le_bytes());
    tree.extend_from_slice(&0_u64.to_le_bytes());

    if entries == 1 {
      tree.extend_from_slice(&snod.to_le_bytes());
      tree.extend_from_slice(&offsets.last().copied().unwrap_or(0).to_le_bytes());
    }

    let tree = self.append(&tree);

    let mut table = tree.to_le_bytes().to_vec();
    table.extend_from_slice(&heap.to_le_bytes());

    self.header(&[(0x0011, table)], attrs)
  }

  /// Writes a version 1 object header of `messages` (type, body) and `attrs`; returns its address.
  fn header(&mut self, messages: &[(u16, Vec<u8>)], attrs: &[Attr]) -> u64 {
    let mut all: Vec<(u16, Vec<u8>)> = messages.to_vec();
    all.extend(attrs.iter().map(|a| (0x000c, attribute(a))));

    let mut body = Vec::new();

    for (kind, data) in &all {
      let padded = data.len().div_ceil(8) * 8;
      body.extend_from_slice(&kind.to_le_bytes());
      body.extend_from_slice(&u16::try_from(padded).unwrap_or(u16::MAX).to_le_bytes());
      body.extend_from_slice(&[0; 4]);
      body.extend_from_slice(data);
      body.resize(body.len() + padded - data.len(), 0);
    }

    let mut out = vec![1, 0];
    out.extend_from_slice(&u16::try_from(all.len()).unwrap_or(u16::MAX).to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(body.len()).unwrap_or(u32::MAX).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&body);

    self.append(&out)
  }
}

/// A count or position as a `usize` (a test file never holds more than memory).
fn index(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

/// A version 1 dataspace message of `dims`.
fn dataspace(dims: &[u64]) -> Vec<u8> {
  let mut out = vec![1, u8::try_from(dims.len()).unwrap_or(u8::MAX), 0, 0, 0, 0, 0, 0];

  for d in dims {
    out.extend_from_slice(&d.to_le_bytes());
  }

  out
}

/// A compact layout message holding `bytes`.
fn compact(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
  let size = u16::try_from(bytes.len()).map_err(|_| std::io::Error::other("too large for a compact dataset"))?;
  let mut out = vec![3, 0];
  out.extend_from_slice(&size.to_le_bytes());
  out.extend_from_slice(bytes);

  Ok(out)
}

/// A version 1 attribute message.
fn attribute(attr: &Attr) -> Vec<u8> {
  let pad = |v: &mut Vec<u8>| {
    while !v.len().is_multiple_of(8) {
      v.push(0);
    }
  };

  let space = dataspace(&attr.dims);
  let mut name = attr.name.as_bytes().to_vec();
  name.push(0);

  let mut out = vec![1, 0];
  out.extend_from_slice(&u16::try_from(name.len()).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(&u16::try_from(attr.dtype.len()).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(&u16::try_from(space.len()).unwrap_or(u16::MAX).to_le_bytes());

  for part in [&name, &attr.dtype, &space] {
    out.extend_from_slice(part);
    pad(&mut out);
  }

  out.extend_from_slice(&attr.data);

  out
}

/// A scalar fixed-length string attribute.
fn string_attr(name: &'static str, text: &str) -> Attr {
  Attr {
    name,
    dtype: string_dtype(text.len()),
    dims: Vec::new(),
    data: text.as_bytes().to_vec(),
  }
}

/// A scalar `int32` attribute.
fn int_attr(name: &'static str, value: i32) -> Attr {
  Attr {
    name,
    dtype: int_dtype(4, true),
    dims: Vec::new(),
    data: value.to_le_bytes().to_vec(),
  }
}

/// A scalar `uint8` attribute.
fn uint8_attr(name: &'static str, value: u8) -> Attr {
  Attr {
    name,
    dtype: int_dtype(1, false),
    dims: Vec::new(),
    data: vec![value],
  }
}

/// A fixed-length string datatype of `size` bytes.
fn string_dtype(size: usize) -> Vec<u8> {
  let mut out = vec![0x13, 0, 0, 0];
  out.extend_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_le_bytes());

  out
}

/// A little-endian integer datatype.
fn int_dtype(size: u16, signed: bool) -> Vec<u8> {
  let mut out = vec![0x10, if signed { 0b1000 } else { 0 }, 0, 0];
  out.extend_from_slice(&u32::from(size).to_le_bytes());
  out.extend_from_slice(&0_u16.to_le_bytes());
  out.extend_from_slice(&(size * 8).to_le_bytes());

  out
}

/// An object reference datatype.
fn reference_dtype() -> Vec<u8> {
  let mut out = vec![0x17, 0, 0, 0];
  out.extend_from_slice(&8_u32.to_le_bytes());

  out
}

/// The datatype and little-endian bytes of numeric data.
fn numeric(data: &Data) -> (Vec<u8>, Vec<u8>) {
  /// Little-endian bytes of a slice of numbers.
  fn le<T: Copy, const N: usize>(values: &[T], f: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| f(v)).collect()
  }

  let float = |size: u32| {
    let (sign, exp_at, exp, mant, bias) = if size == 4 {
      (31, 23, 8, 23, 127_u32)
    } else {
      (63, 52, 11, 52, 1023)
    };

    let mut out = vec![0x11, 0x20, sign, 0];
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&(u16::try_from(size).unwrap_or(0) * 8).to_le_bytes());
    out.extend_from_slice(&[exp_at, exp, 0, mant]);
    out.extend_from_slice(&bias.to_le_bytes());

    out
  };

  match data {
    Data::F64(v) => (float(8), le(v, f64::to_le_bytes)),
    Data::F32(v) => (float(4), le(v, f32::to_le_bytes)),
    Data::I8(v) => (int_dtype(1, true), le(v, i8::to_le_bytes)),
    Data::U8(v) => (int_dtype(1, false), v.clone()),
    Data::I16(v) => (int_dtype(2, true), le(v, i16::to_le_bytes)),
    Data::U16(v) => (int_dtype(2, false), le(v, u16::to_le_bytes)),
    Data::I32(v) => (int_dtype(4, true), le(v, i32::to_le_bytes)),
    Data::U32(v) => (int_dtype(4, false), le(v, u32::to_le_bytes)),
    Data::I64(v) => (int_dtype(8, true), le(v, i64::to_le_bytes)),
    Data::U64(v) => (int_dtype(8, false), le(v, u64::to_le_bytes)),
  }
}
