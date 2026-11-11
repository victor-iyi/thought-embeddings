//! Prints the tree of a MAT v5 file: each variable's class, dims and storage, struct fields, cell sizes, and what
//! sits under them, read with the streaming reader.
//!
//! A top-level struct array is streamed with [`StructArrayReader::next_element`]: one element is in memory at a time,
//! so even a 1 GB results file prints with bounded memory. The tree shows one element (the first, or `--element N`);
//! every element is still read, and the line under the variable says how many there were and how many bytes they
//! inflated to. Nested struct arrays and cells show their first element (or first non-empty item), down to `--depth`.
//!
//! ```sh
//! # A small synthetic file, written to a temp dir under the workspace's res/tmp:
//! cargo run -p the-adapter --example mat_tree
//! # Any MAT v5 file, such as a ZuCo 1.0 results file (release: a real file inflates hundreds of MB):
//! cargo run --release -p the-adapter --example mat_tree -- "res/data/zuco1/Matlab files/resultsZAB_TSR.mat"
//! # The second sentence, two levels deep:
//! cargo run --release -p the-adapter --example mat_tree -- <file.mat> --element 2 --depth 2
//! ```
//!
//! It prints one line per node: `name  class dims  [storage]` with a preview of short text and the first numbers.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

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

  let Some(path) = arguments.path.clone() else {
    let scratch = the_store::workspace_res()?
      .context("run inside the thought-embeddings workspace, whose res/tmp holds the synthetic file")?
      .join("tmp");

    std::fs::create_dir_all(&scratch)?;

    let dir = tempfile::tempdir_in(&scratch)?;
    let path = dir.path().join("synthetic.mat");
    std::fs::write(&path, synthetic()?)?;

    return print_tree(&path, &arguments);
  };

  print_tree(&path, &arguments)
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
          "usage: mat_tree [file.mat] [--depth N] [--element N]\n\nPrints the tree of a MAT v5 file (variables, classes, dims, struct \
           fields, cell sizes).\nWith no file, writes a small synthetic one under res/tmp and prints that."
        );

        std::process::exit(0);
      }
      "--depth" => {
        arguments.depth = args
          .next()
          .context("--depth needs a number")?
          .parse()
          .context("--depth")?;
      }
      "--element" => {
        arguments.element = args
          .next()
          .context("--element needs a number")?
          .parse()
          .context("--element")?;
      }
      _ if arg.starts_with('-') => bail!("unknown option {arg}; see --help"),
      _ => arguments.path = Some(PathBuf::from(arg)),
    }
  }

  Ok(arguments)
}

/// Prints every variable of the file at `path`.
fn print_tree(path: &Path, arguments: &Arguments) -> anyhow::Result<()> {
  let mut file = MatFile::open(path).with_context(|| format!("open {}", path.display()))?;
  println!("{}  {} bytes", path.display(), file.len());
  println!("header: {}", file.header().text.trim_end());

  while let Some(variable) = file.next_variable()? {
    let header = variable.header().clone();

    if header.class == Some(ArrayClass::Struct) {
      let reader = variable.into_struct_array()?;
      print_struct_array(&header, reader, arguments)?;
    } else {
      let value = variable.read()?;
      println!("{}", line(&header.name, &value, 0));
      children(&value, 1, arguments.depth);
    }
  }

  Ok(())
}

/// Streams a top-level struct array, printing one element's tree and a count of all of them.
fn print_struct_array<R: std::io::BufRead>(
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
    Value::Cell(c) => write!(
      out,
      "cell {}  ({} empty)",
      c.dims,
      c.items.iter().filter(|v| v.numel() == 0).count()
    ),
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

/// A small file with one of each kind of node: a struct array of sentences, each with text, an EEG matrix and a
/// nested struct array of words whose EEG segments sit in cells (a zero-byte `[]` for a skipped word), plus a
/// logical mask.
fn synthetic() -> anyhow::Result<Vec<u8>> {
  let mut sentences = Vec::new();

  for sentence in 0..3_u16 {
    let mut words = Vec::new();

    for word in 0..4_u16 {
      let fixated = (sentence + word) % 3 != 2;
      words.push(Value::Char(Char::from_text(&format!("word{word}"))));

      words.push(if fixated {
        Value::Cell(Cell {
          dims: Dims::new(&[1, 1]),
          items: vec![matrix(4, 3, sentence * 10 + word)],
        })
      } else {
        Value::Empty
      });
    }

    sentences.push(Value::Char(Char::from_text(&format!(
      "Sentence {sentence} reads well."
    ))));

    sentences.push(matrix(4, 20, sentence));

    sentences.push(Value::Struct(Struct {
      dims: Dims::row(4),
      fields: vec!["content".into(), "rawEEG".into()],
      values: words,
    }));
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
