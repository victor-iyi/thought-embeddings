//! Opens a MAT v7.3 file with [`Mat73File`], lists its variables, reads one, and shows what the `in_order` switch of
//! [`Mat73File::open_with`] costs.
//!
//! A v7.3 file is HDF5 underneath, and its objects sit wherever MATLAB put them, so a parse jumps around the file.
//! `in_order = true` reads every gap before a read past the furthest byte so far: a source that fingerprints its
//! bytes in one pass, like the engine's hashing `Source`, then sees all of them. `in_order = false` (what
//! [`Mat73File::open`] does) reads only what the parse needs. The example reads the variable both ways through a byte
//! counter, prints bytes read, time and MB/s for each, and checks the two reads decoded the same values. The
//! synthetic file is written in order, so both read it once; a MATLAB file shows the difference (`resultsYAC_NR.mat`,
//! 1,340,390,157 bytes: 2925.2 MB read in order, 1585.1 MB out of order; `resultsYDR_TSR.mat`, 1,085,815,679 bytes:
//! 2362.4 MB and 1277.0 MB).
//!
//! A struct array is streamed with [`Mat73File::struct_array`] (one element in memory at a time); any other
//! variable is read whole. The first numeric array found is printed: its path, class, dims and first values.
//!
//! ```sh
//! # A small synthetic v7.3 file, written by the crate's testing writer to a temp dir under res/tmp:
//! cargo run -p the-adapter --example mat73_read
//! # A real file, such as a ZuCo 2.0 results file (`the ingest fetch --dataset zuco2` downloads them):
//! cargo run --release -p the-adapter --example mat73_read -- "res/data/zuco2/Matlab files/resultsYAC_NR.mat"
//! # A named variable instead of the first:
//! cargo run --release -p the-adapter --example mat73_read -- <file.mat> --variable sentenceData
//! ```

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, bail};
use the_adapter::mat::{Cell, Char, Data, Dims, Numeric, Struct, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

/// Bytes per megabyte, for the report.
const MB: f64 = 1e6;

/// Values of the first numeric array printed.
const PREVIEW: usize = 6;

/// Channels of the synthetic recordings.
const CHANNELS: u32 = 105;

/// What to read.
struct Arguments {
  /// The file, or `None` for the synthetic one.
  path: Option<PathBuf>,
  /// The variable, or `None` for the first listed.
  variable: Option<String>,
}

/// A reader that counts the bytes it hands out, shared so the count outlives the file that owns the reader.
struct Counting<R> {
  /// The source.
  inner: R,
  /// Bytes read so far.
  read: Arc<AtomicU64>,
}

impl<R: Read> Read for Counting<R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    let n = self.inner.read(buf)?;
    self.read.fetch_add(n as u64, Ordering::Relaxed);

    Ok(n)
  }
}

impl<R: Seek> Seek for Counting<R> {
  fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
    self.inner.seek(to)
  }
}

/// What one read of the variable found.
#[derive(Default, PartialEq)]
struct Summary {
  /// Struct elements streamed (`0` for a variable read whole).
  elements: u64,
  /// Numeric arrays decoded.
  arrays: u64,
  /// Bytes of numeric data decoded.
  bytes: u64,
  /// The first numeric array and its MATLAB path.
  first: Option<(String, Numeric)>,
}

impl Summary {
  /// Adds every numeric array in `value`, found at MATLAB path `path`.
  fn add(&mut self, path: &str, value: &Value) {
    match value {
      Value::Numeric(n) => {
        self.arrays += 1;
        self.bytes += n.real.as_bytes().len() as u64;

        if self.first.is_none() {
          self.first = Some((path.to_owned(), n.clone()));
        }
      }
      Value::Cell(c) => {
        for (i, item) in c.items.iter().enumerate() {
          self.add(&format!("{path}{{{}}}", i + 1), item);
        }
      }
      Value::Struct(s) => {
        for (i, element) in s.elements().enumerate() {
          for (field, value) in s.fields.iter().zip(element) {
            self.add(&format!("{path}({}).{field}", i + 1), value);
          }
        }
      }
      _ => {}
    }
  }
}

fn main() -> anyhow::Result<()> {
  let arguments = parse_arguments()?;

  let Some(path) = arguments.path else {
    let scratch = the_store::workspace_res()?
      .context("run inside the thought-embeddings workspace, whose res/tmp holds the synthetic file")?
      .join("tmp");

    std::fs::create_dir_all(&scratch)?;

    let dir = tempfile::tempdir_in(&scratch)?;
    let path = dir.path().join("synthetic.mat");

    std::fs::write(
      &path,
      write_mat73(&[("sentenceData", &synthetic(8))], WriteOptions::default())?,
    )?;

    return run(&path, arguments.variable.as_deref());
  };

  if !path.is_file() {
    bail!(
      "no file at {}; ZuCo 2.0's results files land in res/data/zuco2 after `the ingest fetch --dataset zuco2`",
      path.display()
    );
  }

  run(&path, arguments.variable.as_deref())
}

/// Reads `[file.mat] [--variable NAME]`; `--help` prints the usage.
fn parse_arguments() -> anyhow::Result<Arguments> {
  let mut arguments = Arguments {
    path: None,
    variable: None,
  };

  let mut args = std::env::args().skip(1);

  while let Some(arg) = args.next() {
    match arg.as_str() {
      "--help" | "-h" => {
        println!(
          "usage: mat73_read [file.mat] [--variable NAME]\n\nLists a MAT v7.3 file's variables and reads one (default: \
           the first) in order and out of order, printing bytes read and MB/s.\nWith no file, writes a small \
           synthetic one under res/tmp. Real files: res/data/zuco2/Matlab files/*.mat (`the ingest fetch --dataset \
           zuco2`)."
        );

        std::process::exit(0);
      }
      "--variable" => arguments.variable = Some(args.next().context("--variable needs a name")?),
      _ if arg.starts_with('-') => bail!("unknown option {arg}; see --help"),
      _ => arguments.path = Some(PathBuf::from(arg)),
    }
  }

  Ok(arguments)
}

/// Lists the file's variables, then reads `variable` (or the first) both ways and compares them.
fn run(path: &Path, variable: Option<&str>) -> anyhow::Result<()> {
  let mut file = Mat73File::open(BufReader::new(File::open(path)?)).with_context(|| path.display().to_string())?;
  let names = file.list()?;
  println!("{}  {} bytes", path.display(), file.len());
  println!("header: {}", file.header());
  println!("variables: {}", names.join(", "));

  let Some(name) = variable.or(names.first().map(String::as_str)) else {
    bail!("the file holds no variables");
  };

  let mut summaries = Vec::new();

  for in_order in [true, false] {
    let read = Arc::new(AtomicU64::new(0));

    // No BufReader: the HDF5 layer caches its own metadata blocks, so this counts the bytes taken from the file.
    let source = Counting {
      inner: File::open(path)?,
      read: Arc::clone(&read),
    };

    let started = Instant::now();
    let summary = read_variable(Mat73File::open_with(source, in_order)?, name)?;
    let seconds = started.elapsed().as_secs_f64();

    #[expect(clippy::cast_precision_loss, reason = "a report")]
    let (read_mb, decoded_mb) = (read.load(Ordering::Relaxed) as f64 / MB, summary.bytes as f64 / MB);

    println!(
      "in_order = {in_order:<5}: {:.1} MB read, {decoded_mb:.1} MB of numbers decoded ({} arrays, {} struct \
       elements), {seconds:.3} s, {:.0} MB/s read, {:.0} MB/s decoded",
      read_mb,
      summary.arrays,
      summary.elements,
      read_mb / seconds,
      decoded_mb / seconds,
    );

    summaries.push(summary);
  }

  if summaries[0] != summaries[1] {
    bail!("the two reads decoded different values");
  }

  println!("both reads decoded the same values");

  if let Some((at, numeric)) = &summaries[0].first {
    println!(
      "first numeric array: {at}  {} {}  = {}",
      numeric.class().name(),
      numeric.dims,
      preview(&numeric.real)
    );
  }

  Ok(())
}

/// Reads variable `name`: a struct array streamed element by element, anything else whole.
fn read_variable<R: Read + Seek>(mut file: Mat73File<R>, name: &str) -> anyhow::Result<Summary> {
  let mut summary = Summary::default();

  // `struct_array` refuses a variable that is not a struct; that one is read whole below, where a genuinely broken
  // file fails with its own error.
  if let Ok(Some(mut array)) = file.struct_array(name) {
    while let Some(element) = array.next_element()? {
      summary.elements += 1;

      let index = element.index() + 1;

      for (field, value) in element.iter() {
        summary.add(&format!("{name}({index}).{field}"), value);
      }
    }

    return Ok(summary);
  }

  let value = file.read(name)?.with_context(|| format!("no variable {name}"))?;
  summary.add(name, &value);

  Ok(summary)
}

/// The first values of `data`, as `1.5, 2, ...`.
fn preview(data: &Data) -> String {
  let shown: Vec<String> = match data {
    Data::F64(v) => v.iter().take(PREVIEW).map(f64::to_string).collect(),
    Data::F32(v) => v.iter().take(PREVIEW).map(f32::to_string).collect(),
    _ => return format!("({} values)", data.len()),
  };

  let more = if data.len() > shown.len() { ", ..." } else { "" };

  format!("{}{more}", shown.join(", "))
}

/// A struct array of `sentences` sentences, each with its text, a `single` EEG matrix and words whose EEG segments
/// sit in cells (a never-assigned value for a skipped word), laid out as ZuCo 2.0's are.
fn synthetic(sentences: u32) -> Value {
  let mut values = Vec::new();

  for sentence in 0..sentences {
    let mut words = Vec::new();

    for word in 0..6 {
      words.push(Value::Char(Char::from_text(&format!("word{word}"))));

      words.push(if (sentence + word) % 4 == 3 {
        Value::Empty
      } else {
        Value::Cell(Cell {
          dims: Dims::new(&[1, 1]),
          items: vec![eeg(60, sentence * 6 + word)],
        })
      });
    }

    values.push(Value::Char(Char::from_text(&format!(
      "Sentence {sentence} of the synthetic corpus."
    ))));

    values.push(eeg(500, sentence));

    values.push(Value::Struct(Struct {
      dims: Dims::row(6),
      fields: vec!["content".into(), "rawEEG".into()],
      values: words,
    }));
  }

  Value::Struct(Struct {
    dims: Dims::row(sentences),
    fields: vec!["content".into(), "rawData".into(), "word".into()],
    values,
  })
}

/// A `CHANNELS x samples` `single` matrix of a deterministic wave.
fn eeg(samples: u32, seed: u32) -> Value {
  let values = (0..CHANNELS * samples)
    .map(|i| {
      #[expect(clippy::cast_precision_loss, reason = "indices below 2^24 are exact")]
      let (i, seed) = (i as f32, seed as f32);

      ((i / 40.0 + seed).sin() * 20.0 * 256.0).round() / 256.0
    })
    .collect();

  Value::Numeric(Numeric::new([CHANNELS, samples], Data::F32(values)))
}
