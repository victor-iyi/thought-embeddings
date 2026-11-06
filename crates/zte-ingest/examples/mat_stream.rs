//! Streams every variable of a MAT file and reports throughput; `--inflate-only` measures the zlib ceiling instead.
//!
//! `cargo run --release -p zte-ingest --example mat_stream -- /abs/path/results.mat [--inflate-only]`

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::time::Instant;

use anyhow::{Context, bail};
use flate2::bufread::ZlibDecoder;
use zte_ingest::mat::{ArrayClass, MatFile, Value};

const MB: f64 = 1e6;

fn main() -> anyhow::Result<()> {
  let mut args = std::env::args().skip(1);
  let Some(path) = args.next() else {
    bail!("usage: mat_stream <file.mat> [--inflate-only]");
  };
  let inflate_only = args.next().is_some_and(|a| a == "--inflate-only");

  let start = Instant::now();
  let (input, output, elements) = if inflate_only { inflate(&path)? } else { stream(&path)? };
  let seconds = start.elapsed().as_secs_f64();
  #[expect(clippy::cast_precision_loss, reason = "a report")]
  let (input_mb, output_mb) = (input as f64 / MB, output as f64 / MB);
  println!(
    "{} {path}: {elements} elements, {input_mb:.1} MB in, {output_mb:.1} MB out, {seconds:.3} s, {:.0} MB/s in, \
     {:.0} MB/s out",
    if inflate_only { "inflate-only" } else { "parse" },
    input_mb / seconds,
    output_mb / seconds,
  );

  Ok(())
}

/// Parses every variable, streaming struct arrays one element at a time.
fn stream(path: &str) -> anyhow::Result<(u64, u64, usize)> {
  let mut file = MatFile::open(path)?;
  let len = file.len();
  let (mut output, mut elements) = (0, 0);
  let mut census = Census::default();
  while let Some(variable) = file.next_variable()? {
    if variable.header().class == Some(ArrayClass::Struct) {
      let mut reader = variable.into_struct_array()?;
      while let Some(element) = reader.next_element()? {
        elements += 1;
        census.add_all(element.values());
      }
      output += reader.position().output;
    } else {
      census.add(&variable.read()?);
      elements += 1;
    }
  }

  println!(
    "values {}, zero-byte [] {}, chars with U+FFFD {}",
    census.values, census.empty, census.replacement
  );

  Ok((len, output, elements))
}

/// Counts of decoded values, checked as the file streams.
#[derive(Default)]
struct Census {
  values: u64,
  empty: u64,
  replacement: u64,
}

impl Census {
  fn add_all(&mut self, values: &[Value]) {
    for value in values {
      self.add(value);
    }
  }

  fn add(&mut self, value: &Value) {
    self.values += 1;
    match value {
      Value::Empty => self.empty += 1,
      Value::Char(c) if c.has_replacement() => self.replacement += 1,
      Value::Cell(c) => self.add_all(&c.items),
      Value::Struct(s) => self.add_all(&s.values),
      _ => {}
    }
  }
}

/// Inflates every compressed element to nowhere, with the same buffering the reader uses.
fn inflate(path: &str) -> anyhow::Result<(u64, u64, usize)> {
  let mut source = BufReader::with_capacity(1 << 20, File::open(path).context("open")?);
  let len = source.seek(SeekFrom::End(0))?;
  let (mut offset, mut output, mut elements) = (128, 0, 0);
  while offset < len {
    source.seek(SeekFrom::Start(offset))?;
    let mut tag = [0; 8];
    source.read_exact(&mut tag)?;
    let dtype = u32::from_le_bytes([tag[0], tag[1], tag[2], tag[3]]);
    let size = u64::from(u32::from_le_bytes([tag[4], tag[5], tag[6], tag[7]]));
    if dtype == 15 {
      let mut zlib = BufReader::with_capacity(256 << 10, ZlibDecoder::new((&mut source).take(size)));
      output += io::copy(&mut zlib, &mut io::sink())?;
      elements += 1;
    }
    offset += 8 + size;
  }

  Ok((len, output, elements))
}
