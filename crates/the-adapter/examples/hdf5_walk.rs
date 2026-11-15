//! Walks an HDF5 file (such as a MAT v7.3 file) and prints its structure.
//!
//! The superblock, then every group, dataset and attribute with each object header's size, each dataset's shape, type,
//! storage layout and filters, and the object its first object reference points at.
//!
//! It is a tour of the HDF5 subset MATLAB writes, as [`Hdf5File`] reads it. The superblock and the object header
//! prefixes are decoded here by hand from the raw bytes, to show what the format stores; everything else comes from
//! the reader. MATLAB's own conventions show through: `MATLAB_class` on every object, `MATLAB_fields` (a
//! variable-length attribute in the global heap) on structs, and the hidden `#refs#` group that cells and struct
//! arrays reference.
//!
//! ```sh
//! # A small synthetic MAT v7.3 file, written in memory by the crate's testing writer:
//! cargo run -p the-adapter --example hdf5_walk
//! # Any HDF5 file, such as a ZuCo 2.0 results file (`the ingest fetch --dataset zuco2` downloads them):
//! cargo run --release -p the-adapter --example hdf5_walk -- "res/data/zuco2/Matlab files/resultsYAC_NR.mat"
//! # More members per group, deeper:
//! cargo run --release -p the-adapter --example hdf5_walk -- <file.h5> --members 20 --depth 6
//! ```
//!
//! A group lists at most `--members` members (default 6) and the walk stops at `--depth` (default 4), so a file
//! with hundreds of thousands of objects in `#refs#` still prints a page.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::PathBuf;

use anyhow::{Context, bail};
use the_adapter::hdf5::{Attribute, Dataset, Dtype, Filter, Hdf5File, Layout, ObjectKind};
use the_adapter::mat::{Cell, Char, Data, Dims, Numeric, Struct, Value};
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

/// The superblock signature, searched for at offset 0, 512, 1024, 2048, ...
const SIGNATURE: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

/// What to walk and how far.
struct Arguments {
  /// The file, or `None` for the synthetic one.
  path: Option<PathBuf>,
  /// Members listed per group.
  members: usize,
  /// The deepest level walked (the root is level 0).
  depth: usize,
}

fn main() -> anyhow::Result<()> {
  let arguments = parse_arguments()?;

  // 1. Choose the input. The reader takes anything that reads and seeks, so the synthetic file never leaves memory.
  //    Steps 2 to 5 are in `walk`.
  let Some(path) = arguments.path.clone() else {
    let bytes = synthetic()?;

    return walk("a synthetic file in memory", &arguments, || Ok(Cursor::new(&bytes[..])));
  };

  if !path.is_file() {
    bail!(
      "no file at {}; ZuCo 2.0's results files land in res/data/zuco2 after `the ingest fetch --dataset zuco2`",
      path.display()
    );
  }

  walk(&path.display().to_string(), &arguments, || File::open(&path))
}

/// Prints the superblock of the file `open` opens (called `label` in the report), then its object tree from the root.
///
/// The file is opened twice: once for the reader, once for the bytes decoded by hand.
fn walk<S: Read + Seek>(label: &str, arguments: &Arguments, open: impl Fn() -> io::Result<S>) -> anyhow::Result<()> {
  // 2. Decode the superblock by hand from a raw handle, then open the reader on a second one.
  let mut raw = open().with_context(|| format!("open {label}"))?;
  let sb = superblock(&mut raw)?;
  let mut h5 = Hdf5File::open(open()?)?;

  println!("{label}  {} bytes", h5.len());

  // 3. MATLAB's header text is the first 116 bytes of the user block; the rest is flags and padding.
  let text = h5.user_block_prefix(116)?;
  let text = String::from_utf8_lossy(&text);

  println!(
    "user block: {} bytes  {:?}",
    h5.user_block_len(),
    text.trim_end_matches(['\0', ' '])
  );

  // 4. What the superblock holds.
  println!(
    "superblock v{} at {}: {}-byte addresses, {}-byte lengths, group K {}/{}, base {}, end of file {}, root header \
     at {}",
    sb.version, sb.at, sb.offsets, sb.lengths, sb.group_k.0, sb.group_k.1, sb.base, sb.end, sb.root
  );

  // 5. Walk the object tree from the root, depth first.
  let root = h5.root();

  let mut walker = Walker {
    h5,
    raw,
    base: sb.base,
    seen: HashSet::new(),
    members: arguments.members,
    depth: arguments.depth,
  };

  walker.object("/", root, 0)
}

/// The walk's state: the reader, a raw handle for header prefixes, and the objects already printed.
struct Walker<S> {
  /// The reader.
  h5: Hdf5File<S>,
  /// A second handle on the file, for the bytes decoded by hand.
  raw: S,
  /// The superblock's base address.
  base: u64,
  /// Objects printed so far (an HDF5 file may link one object twice).
  seen: HashSet<u64>,
  /// Members listed per group.
  members: usize,
  /// The deepest level walked.
  depth: usize,
}

impl<S: Read + Seek> Walker<S> {
  /// Prints the object at `address` under `name`, its attributes, and (for a group) its members.
  fn object(&mut self, name: &str, address: u64, level: usize) -> anyhow::Result<()> {
    let pad = "  ".repeat(level);

    let header = match header_prefix(&mut self.raw, self.base + address)? {
      Some((messages, bytes)) => format!("header v1: {messages} messages, first block {bytes} bytes"),
      None => "header: not version 1".to_owned(),
    };

    if !self.seen.insert(address) {
      println!("{pad}{name}  @{address}  (printed above)");
      return Ok(());
    }

    let object = self.h5.object(address)?;

    match &object.kind {
      ObjectKind::Group(_) => println!("{pad}{name}  group @{address}  {header}"),
      ObjectKind::Dataset(dataset) => println!("{pad}{name}  dataset @{address}  {header}  {}", describe(dataset)),
    }

    for attribute in &object.attributes {
      println!("{pad}  @{} = {}", attribute.name(), self.attribute(attribute)?);
    }

    match object.kind {
      ObjectKind::Dataset(dataset) => self.first_reference(&dataset, level),
      ObjectKind::Group(group) => {
        if level >= self.depth {
          return Ok(());
        }

        let mut members = self.h5.members(&group)?;
        // MATLAB's hidden groups (`#refs#`, `#subsystem#`) last, after the variables that reference into them.
        members.sort_by_key(|(name, _)| name.starts_with('#'));

        for (member, at) in members.iter().take(self.members) {
          self.object(member, *at, level + 1)?;
        }

        if members.len() > self.members {
          println!("{pad}  ... and {} more members", members.len() - self.members);
        }

        Ok(())
      }
    }
  }

  /// For a dataset of object references, walks the object its first reference points at, one level down.
  fn first_reference(&mut self, dataset: &Dataset, level: usize) -> anyhow::Result<()> {
    if !matches!(dataset.dtype, Dtype::Reference { .. }) || dataset.space.numel() == Some(0) || level >= self.depth {
      return Ok(());
    }

    let references = self.h5.read_references(dataset)?;

    let Some(&target) = references.first() else {
      return Ok(());
    };

    self.object(&format!("-> reference 1 of {}", references.len()), target, level + 1)
  }

  /// An attribute's value: text, an integer, the strings of a variable-length list, or its size.
  fn attribute(&mut self, attribute: &Attribute) -> anyhow::Result<String> {
    if let Some(text) = attribute.text() {
      return Ok(format!("{text:?}"));
    }

    if let Some(n) = attribute.integer() {
      return Ok(format!("{n} ({})", dtype(&attribute.dtype)));
    }

    if matches!(attribute.dtype, Dtype::VarLen { .. }) {
      let strings = self.h5.strings(attribute)?;

      return Ok(format!(
        "[{}] (variable-length, in the global heap)",
        strings.join(", ")
      ));
    }

    Ok(format!(
      "{} bytes of {}",
      attribute.data().len(),
      dtype(&attribute.dtype)
    ))
  }
}

/// Reads `[file] [--members N] [--depth N]`; `--help` prints the usage.
fn parse_arguments() -> anyhow::Result<Arguments> {
  let mut arguments = Arguments {
    path: None,
    members: 6,
    depth: 4,
  };

  let mut args = std::env::args().skip(1);

  while let Some(arg) = args.next() {
    let mut number = |name: &str| -> anyhow::Result<usize> {
      args
        .next()
        .with_context(|| format!("{name} needs a number"))?
        .parse()
        .context(name.to_owned())
    };

    match arg.as_str() {
      "--help" | "-h" => {
        println!(
          "usage: hdf5_walk [file] [--members N] [--depth N]\n\nPrints an HDF5 file's superblock, groups, datasets \
           (shape, type, layout, filters) and attributes.\nWith no file, walks a small synthetic MAT v7.3 file written \
           in memory. Real files: res/data/zuco2/Matlab files/*.mat (`the ingest fetch --dataset zuco2`)."
        );

        std::process::exit(0);
      }
      "--members" => arguments.members = number("--members")?,
      "--depth" => arguments.depth = number("--depth")?,
      _ if arg.starts_with('-') => bail!("unknown option {arg}; see --help"),
      _ => arguments.path = Some(PathBuf::from(arg)),
    }
  }

  Ok(arguments)
}

/// A dataset's shape, element type, layout and filters.
fn describe(dataset: &Dataset) -> String {
  let shape: Vec<String> = dataset.space.shape.iter().map(u64::to_string).collect();

  let shape = if dataset.space.null {
    "null".to_owned()
  } else {
    format!("[{}]", shape.join(", "))
  };

  let layout = match &dataset.layout {
    Layout::Compact { size, .. } => format!("compact ({size} bytes in the header)"),
    Layout::Contiguous {
      address: Some(at),
      size,
    } => format!("contiguous ({size} bytes at @{at})"),
    Layout::Contiguous { address: None, .. } => "contiguous, never written".to_owned(),
    Layout::Chunked { chunk, .. } => {
      let chunk: Vec<String> = chunk.iter().map(u64::to_string).collect();
      format!("chunked [{}]", chunk.join(", "))
    }
  };

  let filters: Vec<String> = dataset
    .filters
    .iter()
    .map(|f| match f {
      Filter::Deflate => "deflate".to_owned(),
      Filter::Shuffle(size) => format!("shuffle({size})"),
    })
    .collect();

  let filters = if filters.is_empty() {
    String::new()
  } else {
    format!(", {}", filters.join(" + "))
  };

  format!("{shape} {}, {layout}{filters}", dtype(&dataset.dtype))
}

/// An element type's name.
fn dtype(dtype: &Dtype) -> String {
  match dtype {
    Dtype::Int { size, signed: true } => format!("int{}", size * 8),
    Dtype::Int { size, signed: false } => format!("uint{}", size * 8),
    Dtype::Float { size } => format!("float{}", size * 8),
    Dtype::String { size } => format!("string[{size}]"),
    Dtype::Reference { .. } => "reference".to_owned(),
    Dtype::VarLen { base } => format!("vlen<{}>", self::dtype(base)),
  }
}

/// The superblock fields this walk prints, decoded from the raw bytes.
struct Superblock {
  /// Its absolute offset (after the user block).
  at: u64,
  /// Its version (MATLAB writes 0).
  version: u8,
  /// Bytes per address.
  offsets: u8,
  /// Bytes per length.
  lengths: u8,
  /// Group leaf node K and internal node K: how full symbol-table B-tree nodes get.
  group_k: (u16, u16),
  /// The address every other address is relative to.
  base: u64,
  /// The end-of-file address the writer recorded.
  end: u64,
  /// The root group's object header (relative).
  root: u64,
}

/// Decodes the superblock (versions 0 and 1) straight from the file's bytes.
fn superblock(file: &mut (impl Read + Seek)) -> anyhow::Result<Superblock> {
  let len = file.seek(SeekFrom::End(0))?;
  let mut at = 0;
  let mut head = [0; 24];

  loop {
    if at + 24 > len {
      bail!("no HDF5 signature at 0, 512, 1024, ...: not an HDF5 file");
    }

    file.seek(SeekFrom::Start(at))?;
    file.read_exact(&mut head)?;

    if head[..8] == SIGNATURE {
      break;
    }

    at = if at == 0 { 512 } else { at * 2 };
  }

  // Signature, then one version byte each for the superblock, free space, root symbol table and shared headers.
  let version = head[8];

  if version > 1 {
    bail!("superblock version {version}: only 0 and 1 are decoded here");
  }

  let (offsets, lengths) = (head[13], head[14]);

  let group_k = (
    u16::from_le_bytes([head[16], head[17]]),
    u16::from_le_bytes([head[18], head[19]]),
  );

  // Consistency flags (4 bytes), then for version 1 the indexed-storage K and 2 reserved bytes.
  let fixed = 24 + if version == 1 { 4 } else { 0 };

  // Base, free space, end of file and driver addresses, then the root's symbol table entry (name offset, header).
  let mut body = vec![0; 6 * usize::from(offsets)];
  file.seek(SeekFrom::Start(at + fixed))?;
  file.read_exact(&mut body)?;

  let address = |i: usize| uint(&body[i * usize::from(offsets)..(i + 1) * usize::from(offsets)]);

  Ok(Superblock {
    at,
    version,
    offsets,
    lengths,
    group_k,
    base: address(0),
    end: address(2),
    root: address(5),
  })
}

/// A little-endian unsigned integer of up to 8 bytes.
fn uint(bytes: &[u8]) -> u64 {
  bytes.iter().rev().fold(0, |n, &b| (n << 8) | u64::from(b))
}

/// The prefix of the version 1 object header at absolute offset `at`.
///
/// Returns its message count and the size of its first block (the rest follow continuation messages), or `None` for
/// another version.
fn header_prefix(file: &mut (impl Read + Seek), at: u64) -> anyhow::Result<Option<(u16, u32)>> {
  let mut prefix = [0; 12];
  file.seek(SeekFrom::Start(at))?;
  file.read_exact(&mut prefix)?;

  // Version, a reserved byte, the message count, the reference count, then the size of the first header block.
  if prefix[0] != 1 {
    return Ok(None);
  }

  Ok(Some((
    u16::from_le_bytes([prefix[2], prefix[3]]),
    u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]),
  )))
}

/// A MAT v7.3 file with one of each structure.
///
/// A 1 x 1 struct (a group of fields), a struct array (fields of references), a cell (references into `#refs#`), a
/// chunked matrix large enough to deflate and shuffle, and a never-assigned value.
fn synthetic() -> anyhow::Result<Vec<u8>> {
  let matrix = |seed: u32| {
    let values = (0..105 * 40).map(|i| f64::from(i % 97 + seed)).collect();
    Value::Numeric(Numeric::new([105, 40], Data::F64(values)))
  };

  let trials = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["content".into(), "rawEEG".into()],
    values: vec![
      Value::Char(Char::from_text("first")),
      Value::Cell(Cell {
        dims: Dims::row(1),
        items: vec![matrix(0)],
      }),
      Value::Char(Char::from_text("second")),
      Value::Empty,
    ],
  });

  let info = Value::Struct(Struct {
    dims: Dims::row(1),
    fields: vec!["subject".into(), "rate".into()],
    values: vec![
      Value::Char(Char::from_text("S01")),
      Value::Numeric(Numeric::new([1, 1], Data::F64(vec![500.0]))),
    ],
  });

  let options = WriteOptions {
    shuffle: true,
    ..WriteOptions::default()
  };

  Ok(write_mat73(&[("info", &info), ("trials", &trials)], options)?)
}
