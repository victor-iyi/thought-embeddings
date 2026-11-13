//! Prints the tree of a MAT v5 file: each variable's class, dims and storage, its struct fields and cells.
//!
//! It teaches the streaming reader. A top-level struct array is read one element at a time with
//! [`StructArrayReader::next_element`], so even a 1 GB results file prints in bounded memory. The tree shows one
//! element (the first, or `--element N`). Every element is still read, and the last line says how many there were.
//!
//! ```sh
//! # A small synthetic file, built in memory:
//! cargo run -p the-adapter --example mat_tree
//! # Any MAT v5 file, such as a ZuCo 1.0 results file (use release: a real file inflates hundreds of MB):
//! cargo run --release -p the-adapter --example mat_tree -- "res/data/zuco1/Matlab files/resultsZAB_TSR.mat"
//! # The second element, two levels deep:
//! cargo run --release -p the-adapter --example mat_tree -- <file.mat> --element 2 --depth 2
//! ```
//!
//! Each line reads `name  class dims  [storage]`, with a preview of short text and the first numbers.

use std::fmt::Write as _;
use std::io::{BufRead, Cursor, Seek};
use std::path::PathBuf;

use anyhow::{Context, bail};
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{
  ArrayClass, Cell, Char, Data, DataType, Dims, Logical, MatFile, Numeric, NumericClass, Struct, StructArrayReader,
  Value, VariableHeader,
};

/// How deep the tree is printed unless `--depth` says otherwise.
const DEPTH: usize = 6;

/// Characters of a char array shown in its line.
const PREVIEW_CHARS: usize = 40;

/// Numbers of a numeric array shown in its line.
const PREVIEW_NUMBERS: usize = 4;

/// What to print and how deep.
struct Arguments {
  /// The file, or `None` for the synthetic one.
  path: Option<PathBuf>,
  /// The deepest level printed (variables are level 0).
  depth: usize,
  /// The element of a top-level struct array shown, counting from 1.
  element: usize,
}

fn main() -> anyhow::Result<()> {
  let arguments = parse_arguments()?;

  // 1. Open the file. Any `Read + Seek` works, so the synthetic file never touches the disk.
  if let Some(path) = &arguments.path {
    let file = MatFile::open(path).with_context(|| format!("open {}", path.display()))?;
    println!("{}", path.display());

    print_tree(file, &arguments)
  } else {
    let file = MatFile::from_reader(Cursor::new(synthetic()?))?;
    println!("synthetic file");

    print_tree(file, &arguments)
  }
}

/// Prints every variable of `file`: steps 2 and 3 of the example.
fn print_tree<R: BufRead + Seek>(mut file: MatFile<R>, arguments: &Arguments) -> anyhow::Result<()> {
  // 2. The 116-byte text header says which program wrote the file.
  println!("{} bytes, header: {}", file.len(), file.header().text.trim_end());

  // 3. Walk the variables in file order. A struct array streams; anything else is read whole.
  while let Some(variable) = file.next_variable()? {
    let header = variable.header().clone();

    if header.class == Some(ArrayClass::Struct) {
      print_struct_array(&header, variable.into_struct_array()?, arguments)?;
    } else {
      let value = variable.read()?;
      println!("{}", line(&header.name, &value, 0));
      children(&value, 1, arguments.depth);
    }
  }

  Ok(())
}

/// Streams a top-level struct array, printing one element's tree and a count of all of them.
fn print_struct_array<R: BufRead>(
  header: &VariableHeader,
  mut reader: StructArrayReader<'_, R>,
  arguments: &Arguments,
) -> anyhow::Result<()> {
  println!(
    "{}  struct {}  fields: {}",
    header.name,
    header.dims,
    reader.fields().join(", ")
  );

  let (len, mut elements) = (reader.len(), 0);

  // Only one element is in memory at a time; the others are read and dropped.
  while let Some(element) = reader.next_element()? {
    if element.index() + 1 == arguments.element && arguments.depth > 0 {
      println!("  (element {} of {len})", arguments.element);

      for (field, value) in element.iter() {
        println!("{}", line(field, value, 1));
        children(value, 2, arguments.depth);
      }
    }

    elements += 1;
  }

  let position = reader.position();

  println!(
    "  {elements} elements streamed, {} stored bytes inflated to {}",
    position.input, position.output
  );

  Ok(())
}

/// Reads `[file.mat] [--depth N] [--element N]`; `--help` prints the usage.
fn parse_arguments() -> anyhow::Result<Arguments> {
  let mut arguments = Arguments {
    path: None,
    depth: DEPTH,
    element: 1,
  };

  let mut args = std::env::args().skip(1);

  while let Some(arg) = args.next() {
    match arg.as_str() {
      "--help" | "-h" => {
        println!(
          "usage: mat_tree [file.mat] [--depth N] [--element N]\n\nPrints the tree of a MAT v5 file (variables, \
           classes, dims, struct fields, cells).\nWith no file, prints a small synthetic one built in memory."
        );

        std::process::exit(0);
      }
      "--depth" => arguments.depth = number(args.next(), "--depth")?,
      "--element" => arguments.element = number(args.next(), "--element")?,
      _ if arg.starts_with('-') => bail!("unknown option {arg}; see --help"),
      _ => arguments.path = Some(PathBuf::from(arg)),
    }
  }

  Ok(arguments)
}

/// Parses the value that follows `option`.
fn number(value: Option<String>, option: &str) -> anyhow::Result<usize> {
  value
    .with_context(|| format!("{option} needs a number"))?
    .parse()
    .with_context(|| option.to_owned())
}

/// Prints what sits under `value` (struct fields, a cell's first non-empty item) at `level`, down to `depth`.
fn children(value: &Value, level: usize, depth: usize) {
  if level > depth {
    return;
  }

  match value {
    Value::Struct(s) => {
      let Some(first) = s.element(0) else { return };

      if s.len() > 1 {
        println!("{}(element 1 of {})", indent(level), s.len());
      }

      for (field, value) in s.fields.iter().zip(first) {
        println!("{}", line(field, value, level));
        children(value, level + 1, depth);
      }
    }
    Value::Cell(c) => {
      let Some((index, item)) = c.items.iter().enumerate().find(|(_, v)| !matches!(v, Value::Empty)) else {
        return;
      };

      println!("{}", line(&format!("{{{}}}", index + 1), item, level));
      children(item, level + 1, depth);
    }
    _ => {}
  }
}

/// One node's line: its name, class, dims and storage, plus a preview of its contents.
fn line(name: &str, value: &Value, level: usize) -> String {
  let mut out = format!("{}{name}  ", indent(level));

  let _ = match value {
    Value::Empty => write!(out, "[] (zero-byte, no class)"),
    Value::Numeric(n) => write!(
      out,
      "{} {}  [{}]{}",
      n.class().name(),
      n.dims,
      n.storage,
      numbers(&n.real)
    ),
    Value::Logical(l) => write!(out, "logical {}  [{}]", l.dims, l.storage),
    Value::Char(c) => {
      let text: String = c.text().chars().take(PREVIEW_CHARS).collect();
      write!(out, "char {}  [{}]  {text:?}", c.dims, c.storage)
    }
    Value::Cell(c) => {
      let empty = c.items.iter().filter(|v| v.numel() == 0).count();
      write!(out, "cell {}  ({empty} empty)", c.dims)
    }
    Value::Struct(s) => write!(out, "struct {}  fields: {}", s.dims, s.fields.join(", ")),
  };

  out
}

/// The first few numbers of `data`, as `  = 1.5, 2, ...`.
fn numbers(data: &Data) -> String {
  let shown: Vec<String> = match data {
    Data::F64(v) => v.iter().take(PREVIEW_NUMBERS).map(f64::to_string).collect(),
    Data::F32(v) => v.iter().take(PREVIEW_NUMBERS).map(f32::to_string).collect(),
    other => match other.clone().into_class(NumericClass::Double) {
      Some(Data::F64(v)) => v.iter().take(PREVIEW_NUMBERS).map(f64::to_string).collect(),
      _ => Vec::new(),
    },
  };

  if shown.is_empty() {
    return String::new();
  }

  let more = if data.len() > shown.len() { ", ..." } else { "" };

  format!("  = {}{more}", shown.join(", "))
}

/// Two spaces per level.
fn indent(level: usize) -> String {
  "  ".repeat(level)
}

/// A small file with one of each kind of node.
///
/// It holds a struct array of sentences, each with text, an EEG matrix and a nested struct array of words. A word's
/// EEG sits in a cell, or is a zero-byte `[]` for a skipped word. A logical mask follows.
fn synthetic() -> anyhow::Result<Vec<u8>> {
  let mut sentences = Vec::new();

  for sentence in 0..3_u16 {
    let mut words = Vec::new();

    for word in 0..4_u16 {
      let fixated = (sentence + word) % 3 != 2;

      let eeg = Value::Cell(Cell {
        dims: Dims::new(&[1, 1]),
        items: vec![matrix(4, 3, sentence * 10 + word)],
      });

      words.push(Value::Char(Char::from_text(&format!("word{word}"))));
      words.push(if fixated { eeg } else { Value::Empty });
    }

    let content = Value::Char(Char::from_text(&format!("Sentence {sentence} reads well.")));

    let words = Value::Struct(Struct {
      dims: Dims::row(4),
      fields: vec!["content".into(), "rawEEG".into()],
      values: words,
    });

    sentences.extend([content, matrix(4, 20, sentence), words]);
  }

  let corpus = Value::Struct(Struct {
    dims: Dims::row(3),
    fields: vec!["content".into(), "rawData".into(), "word".into()],
    values: sentences,
  });

  let mask = Value::Logical(Logical {
    dims: Dims::row(3),
    storage: DataType::UInt8,
    data: vec![true, false, true],
  });

  Ok(write_mat(
    &[("sentenceData", &corpus), ("bad", &mask)],
    WriteOptions::default(),
  )?)
}

/// A `rows x columns` `single` matrix of small deterministic numbers.
fn matrix(rows: u16, columns: u16, seed: u16) -> Value {
  let values = (0..rows * columns)
    .map(|i| f32::from(seed) + f32::from(i) / 4.0)
    .collect();

  Value::Numeric(Numeric::new([u32::from(rows), u32::from(columns)], Data::F32(values)))
}
