//! Reads a MAT v7.3 file with [`Mat73File`] and shows what the `in_order` switch of [`Mat73File::open_with`] costs.
//!
//! It lists the file's variables and reads one twice, once in order and once as needed.
//!
//! A v7.3 file is HDF5 underneath, and its objects sit wherever MATLAB put them, so a parse jumps around the file.
//! `in_order = true` reads every gap before a read past the furthest byte so far: a source that fingerprints its
//! bytes in one pass, like the engine's hashing `Source`, then sees all of them. `in_order = false` (what
//! [`Mat73File::open`] does) reads only what the parse needs. The example reads the variable both ways through a byte
//! counter, prints bytes read, time and MB/s for each, and checks the two reads decoded the same values. The
//! synthetic file is small enough for the reader's cache to hold, so both read it about once; a MATLAB file of a
//! gigabyte is read about twice in order.
//!
//! The last line says how the parse moved through the file: how many of the bytes it asked for lay just ahead of
//! where a front-to-back reader would be, how many were jumps far ahead, and how many lay behind. From these it
//! works out what an in-order parse would read if it caught up only across short gaps and left the rest to the
//! fingerprint's own pass.
//!
//! A struct array is streamed with [`Mat73File::struct_array`] (one element in memory at a time); any other
//! variable is read whole. The first numeric array found is printed: its path, class, dims and first values.
//!
//! ```sh
//! # A small synthetic v7.3 file, written in memory by the crate's testing writer:
//! cargo run -p the-adapter --example mat73_read
//! # A real file, such as a ZuCo 2.0 results file (`the ingest fetch --dataset zuco2` downloads them):
//! cargo run --release -p the-adapter --example mat73_read -- "res/data/zuco2/Matlab files/resultsYAC_NR.mat"
//! # A named variable instead of the first:
//! cargo run --release -p the-adapter --example mat73_read -- <file.mat> --variable sentenceData
//! ```

use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use anyhow::{Context, bail};
use the_adapter::mat::{Cell, Char, Data, Dims, Numeric, Struct, Value};
use the_adapter::mat73::testing::{WriteOptions, write_mat73};
use the_adapter::mat73::{Mat73Error, Mat73File};

/// Bytes per megabyte, for the report.
const MB: f64 = 1e6;

/// The longest gap a front-to-back reader is taken to read across; a read further ahead counts as a jump.
const NEAR: u64 = 32 << 20;

/// How far behind itself a front-to-back reader is taken to remember what it read.
const KEPT: u64 = 8 << 20;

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

fn main() -> anyhow::Result<()> {
  let arguments = parse_arguments()?;
  let variable = arguments.variable.as_deref();

  // 1. Choose the input. The reader takes anything that reads and seeks, so the synthetic file never leaves memory.
  //    Steps 2 to 5 are in `run`.
  let Some(path) = arguments.path else {
    let bytes = write_mat73(&[("sentenceData", &synthetic(8))], WriteOptions::default())?;

    return run("a synthetic file in memory", variable, || Ok(Cursor::new(&bytes[..])));
  };

  if !path.is_file() {
    bail!(
      "no file at {}; ZuCo 2.0's results files land in res/data/zuco2 after `the ingest fetch --dataset zuco2`",
      path.display()
    );
  }

  // No `BufReader`: the reader seeks before most reads, which would empty the buffer, and keeps its own cache of
  // the file's metadata.
  run(&path.display().to_string(), variable, || File::open(&path))
}

/// Lists the variables of the file `open` opens, then reads `variable` (or the first) both ways and compares them.
///
/// `label` names the file in the report.
fn run<R: Read + Seek>(label: &str, variable: Option<&str>, open: impl Fn() -> io::Result<R>) -> anyhow::Result<()> {
  // 2. Open the file and list its variables.
  let file = Mat73File::open(open()?).with_context(|| label.to_owned())?;
  let (len, names) = (file.len(), file.list()?);

  println!("{label}  {len} bytes");
  println!("header: {}", file.header());
  println!("variables: {}", names.join(", "));

  let Some(name) = variable.or(names.first().map(String::as_str)) else {
    bail!("the file holds no variables");
  };

  // 3. Read the variable twice, through a byte counter: in order, then only as needed.
  let mut passes = Vec::new();

  for in_order in [true, false] {
    let reads = Rc::new(RefCell::new(Reads::default()));

    let source = Counting {
      inner: open()?,
      at: 0,
      reads: Rc::clone(&reads),
    };

    let started = Instant::now();
    let summary = read_variable(Mat73File::open_with(source, in_order)?, name)?;
    let seconds = started.elapsed().as_secs_f64();
    let (reads, decoded_mb) = (*reads.borrow(), mb(summary.bytes));

    println!(
      "in_order = {in_order:<5}: {:.1} MB read, {decoded_mb:.1} MB of numbers decoded ({} arrays, {} struct \
       elements), {seconds:.3} s, {:.0} MB/s read, {:.0} MB/s decoded",
      mb(reads.bytes),
      summary.arrays,
      summary.elements,
      mb(reads.bytes) / seconds,
      decoded_mb / seconds,
    );

    passes.push((summary, reads));
  }

  let [(ordered, in_order), (unordered, as_needed)] = &passes[..] else {
    bail!("two passes were made");
  };

  // 4. Both reads must decode the same values.
  if ordered != unordered {
    bail!("the two reads decoded different values");
  }

  println!("both reads decoded the same values");

  // 5. Say where the reads lay. What the parse asked for comes from the pass that read nothing else. A parse that
  //    fingerprints its file reads every byte once in order; on top of that come the reads a front-to-back reader
  //    could not have served on its way.
  let extra = as_needed.jumped + as_needed.behind;

  println!(
    "read order (as needed): {:.1} MB up to {} MiB ahead of a front-to-back reader, {:.1} MB up to {} MiB behind it, \
     {:.1} MB further ahead, {:.1} MB further behind",
    mb(as_needed.ahead),
    NEAR >> 20,
    mb(as_needed.just_behind),
    KEPT >> 20,
    mb(as_needed.jumped),
    mb(as_needed.behind),
  );

  println!(
    "an in-order parse that reads ahead only across gaps of {} MiB would read about {:.1} MB (the file once, and \
     {:.1} MB again); this in-order parse read {:.1} MB",
    NEAR >> 20,
    mb(len + extra),
    mb(extra),
    mb(in_order.bytes),
  );

  if let Some((at, numeric)) = &ordered.first {
    println!(
      "first numeric array: {at}  {} {}  = {}",
      numeric.class().name(),
      numeric.dims,
      preview(&numeric.real)
    );
  }

  Ok(())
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
           the first) in order and out of order, printing bytes read and MB/s.\nWith no file, reads a small \
           synthetic one written in memory. Real files: res/data/zuco2/Matlab files/*.mat (`the ingest fetch \
           --dataset zuco2`)."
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

/// Megabytes, for the report.
#[expect(clippy::cast_precision_loss, reason = "a report")]
fn mb(bytes: u64) -> f64 {
  bytes as f64 / MB
}

/// What a parse read, and where each read lay relative to a reader that moves through the file front to back.
///
/// That reader's place is the `front`: it starts at 0 and moves to the end of every read that starts at most
/// [`NEAR`] bytes ahead of it. A read further ahead is a jump, which leaves the front where it is.
#[derive(Default, Clone, Copy)]
struct Reads {
  /// Bytes read in all.
  bytes: u64,
  /// Where the front-to-back reader has got to.
  front: u64,
  /// Bytes of reads that started at the front or at most [`NEAR`] ahead of it.
  ahead: u64,
  /// Bytes of reads that started further ahead: jumps.
  jumped: u64,
  /// Bytes of reads that started behind the front but within [`KEPT`] of it.
  just_behind: u64,
  /// Bytes of reads that started further behind.
  behind: u64,
}

impl Reads {
  /// Counts a read of `len` bytes at offset `at`.
  fn add(&mut self, at: u64, len: u64) {
    self.bytes += len;

    if at > self.front + NEAR {
      self.jumped += len;
    } else if at >= self.front {
      self.ahead += len;
      self.front = at + len;
    } else if at + KEPT >= self.front {
      self.just_behind += len;
      self.front = self.front.max(at + len);
    } else {
      self.behind += len;
    }
  }
}

/// A reader that records every read it serves, shared so the record outlives the file that owns the reader.
struct Counting<R> {
  /// The source.
  inner: R,
  /// Where the next read starts.
  at: u64,
  /// The reads so far.
  reads: Rc<RefCell<Reads>>,
}

impl<R: Read> Read for Counting<R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    let n = self.inner.read(buf)?;

    self.reads.borrow_mut().add(self.at, n as u64);
    self.at += n as u64;

    Ok(n)
  }
}

impl<R: Seek> Seek for Counting<R> {
  fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
    self.at = self.inner.seek(to)?;

    Ok(self.at)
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

/// Reads variable `name`: a struct array streamed element by element, anything else whole.
fn read_variable<R: Read + Seek>(mut file: Mat73File<R>, name: &str) -> anyhow::Result<Summary> {
  let mut summary = Summary::default();

  // A variable that is not a struct is read whole; a broken file fails here with its own error.
  match file.struct_array(name) {
    Ok(Some(array)) => {
      for element in array {
        let element = element?;
        let index = element.index() + 1;

        summary.elements += 1;

        for (field, value) in element.iter() {
          summary.add(&format!("{name}({index}).{field}"), value);
        }
      }

      return Ok(summary);
    }
    Ok(None) | Err(Mat73Error::WrongClass { .. }) => {}
    Err(error) => return Err(error.into()),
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

/// A struct array of `sentences` sentences, laid out as a v7.3 reading corpus is.
///
/// Each sentence has its text, a `single` EEG matrix and six words. A word's EEG segments sit in a cell, or the word
/// holds a never-assigned value when it was skipped.
fn synthetic(sentences: u32) -> Value {
  let mut values = Vec::new();

  for sentence in 0..sentences {
    let mut words = Vec::new();

    for word in 0..6 {
      let segments = Value::Cell(Cell {
        dims: Dims::new(&[1, 1]),
        items: vec![eeg(60, sentence * 6 + word)],
      });

      let skipped = (sentence + word) % 4 == 3;

      words.push(Value::Char(Char::from_text(&format!("word{word}"))));
      words.push(if skipped { Value::Empty } else { segments });
    }

    let content = Value::Char(Char::from_text(&format!(
      "Sentence {sentence} of the synthetic corpus."
    )));

    let words = Value::Struct(Struct {
      dims: Dims::row(6),
      fields: vec!["content".into(), "rawEEG".into()],
      values: words,
    });

    values.extend([content, eeg(500, sentence), words]);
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
