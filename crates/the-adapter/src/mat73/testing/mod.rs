//! A MAT v7.3 writer for building test files, laid out the way MATLAB lays its own out.
//!
//! It writes a 512-byte MATLAB header, a version 0 superblock, version 1 object headers, symbol-table groups,
//! compact, contiguous or chunked (deflated, optionally shuffled) datasets, object references, and `MATLAB_fields` as
//! variable-length strings in a global heap: exactly what [`super::Mat73File`] and the HDF5 reader under it accept.
//! Values never assigned ([`Value::Empty`]) share one `canonical empty` dataset, as MATLAB's do.
//!
//! [`WriteOptions`] also reaches the layouts a large file has and a small one does not: B-trees of several nodes
//! and levels, object headers continued in further blocks, chunked datasets of any number of dimensions, and chunks
//! stored without their filters. The defaults write none of these.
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

mod dataset;
mod encode;
mod group;

use encode::{compact, dataspace, int_attr, int_dtype, numeric, reference_dtype, string_attr, uint8_attr};

use crate::mat::Value;

/// How to lay a file out.
///
/// The default is MATLAB's own for a small file: small datasets compact, larger 2-D ones chunked and deflated, every
/// B-tree one node, every object header one block.
///
/// Fill in only what a test needs and take the rest from the default, so a test keeps compiling when an option is
/// added.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::{Data, Numeric, Value};
/// use the_adapter::mat73::Mat73File;
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
///
/// // A 3-D array in chunks of 2 x 2 x 2, three chunks to a B-tree node, every other chunk stored unfiltered.
/// let options = WriteOptions {
///   compact_up_to: 0,
///   chunk: Some([2, 2]),
///   chunk_any_rank: true,
///   fanout: Some(3),
///   plain_every: Some(2),
///   ..WriteOptions::default()
/// };
///
/// let value = Value::Numeric(Numeric::new([3, 4, 5], Data::I16((0..60).collect())));
/// let bytes = write_mat73(&[("v", &value)], options)?;
///
/// assert_eq!(Mat73File::open(Cursor::new(bytes))?.read("v")?, Some(value));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
  /// Datasets of at most this many bytes are stored in their object header.
  pub compact_up_to: usize,
  /// The chunk shape of every larger 2-D dataset, or `None` to store them contiguously.
  ///
  /// The shape is in HDF5 order: slowest dimension first. Only 2-D datasets are chunked unless
  /// [`WriteOptions::chunk_any_rank`] is set.
  pub chunk: Option<[u64; 2]>,
  /// Byte-shuffle chunks before deflating them.
  pub shuffle: bool,
  /// Chunk larger datasets of any number of dimensions, not only 2-D ones.
  ///
  /// A chunk is [`WriteOptions::chunk`]'s first entry long in the first dimension and its second entry long in every
  /// other.
  pub chunk_any_rank: bool,
  /// Store every chunk whose number is a multiple of this one unfiltered; `None` filters them all.
  ///
  /// Chunks count from 1, in file order. A chunk stored unfiltered marks every filter as skipped in its filter mask.
  pub plain_every: Option<usize>,
  /// The most entries a B-tree node or a symbol node holds (at least 2).
  ///
  /// More are split over several nodes under as many levels as it takes. `None` writes one node, however many entries.
  pub fanout: Option<u16>,
  /// The most bytes of messages an object header block holds before the header continues in another block.
  ///
  /// `None` writes every header in one block.
  pub header_block: Option<usize>,
}

impl Default for WriteOptions {
  fn default() -> Self {
    Self {
      compact_up_to: 512,
      chunk: Some([16, 52]),
      shuffle: false,
      chunk_any_rank: false,
      plain_every: None,
      fanout: None,
      header_block: None,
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
}
