//! Streams every variable of a MAT v5 file and compares its throughput with the zlib ceiling.
//!
//! It is a benchmark that also teaches the streaming reader. A parse opens the file with [`MatFile::buffered`], reads
//! each top-level variable, and streams a struct array one element at a time with
//! [`Variable::into_struct_array`](the_adapter::mat::Variable::into_struct_array), so memory stays bounded by one
//! element. The ceiling inflates every compressed element to nowhere, through buffers of the reader's own sizes: no
//! parse of the file can be faster. Each line gives the bytes in (the file) and out (decoded), their ratio, and the
//! speed.
//!
//! ```sh
//! # A small synthetic reading corpus, built in memory, parsed and then inflated:
//! cargo run -p the-adapter --example mat_stream
//! # A larger one, timed in release (`--synthetic` alone builds 5 sentences, as no argument does):
//! cargo run --release -p the-adapter --example mat_stream -- --synthetic 50
//! # A real file, parsed, or only inflated:
//! cargo run --release -p the-adapter --example mat_stream -- /abs/path/results.mat [--inflate-only]
//! ```

use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::time::Instant;

use anyhow::{Context, bail};
use flate2::bufread::ZlibDecoder;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{
  ArrayClass, Cell, Char, Data, Dims, FILE_BUFFER, MatFile, Numeric, STREAM_BUFFER, Struct, Value, VariableHeader,
};

/// Bytes per megabyte, for the report.
const MB: f64 = 1e6;

/// Sentences in the synthetic corpus when no count is given.
const SENTENCES: u32 = 5;

/// Channels of the synthetic recordings.
const CHANNELS: u32 = 105;

/// What a run reads, and how.
enum Mode {
  /// Build a synthetic corpus of this many sentences, then parse it and inflate it.
  Synthetic(u32),
  /// Read a file: parse it, or only inflate it when the flag is set.
  File(String, bool),
}

fn main() -> anyhow::Result<()> {
  match parse_arguments()? {
    Mode::Synthetic(sentences) => {
      // 1. Build the file in memory. Its samples compress like recorded EEG, so the speeds compare with a real file.
      let started = Instant::now();
      let bytes = synthetic(sentences)?;

      println!(
        "wrote {sentences} sentences in {:.2} s",
        started.elapsed().as_secs_f64()
      );

      let open = || io::Result::Ok(Cursor::new(bytes.as_slice()));

      // 2. Parse it: every value is decoded, one struct element at a time.
      report("synthetic", open, false)?;

      // 3. Inflate it only: the most any parse could achieve.
      report("synthetic", open, true)
    }
    Mode::File(path, inflate_only) => report(&path, || File::open(&path), inflate_only),
  }
}

/// Reads the input `open` gives once (parsing it, or only inflating it) and prints the throughput.
fn report<R: Read + Seek>(name: &str, open: impl Fn() -> io::Result<R>, inflate_only: bool) -> anyhow::Result<()> {
  // Finding the compressed elements is not part of the ceiling: only inflating them is timed.
  let compressed = if inflate_only { Some(compressed(open()?)?) } else { None };

  let start = Instant::now();

  let (input, output, count) = match &compressed {
    Some(elements) => inflate(open()?, elements)?,
    None => stream(open()?)?,
  };

  let seconds = start.elapsed().as_secs_f64();

  #[expect(clippy::cast_precision_loss, reason = "a report")]
  let (input_mb, output_mb) = (input as f64 / MB, output as f64 / MB);

  let (mode, counted) = if inflate_only {
    ("inflate-only", "compressed elements inflated")
  } else {
    ("parse", "struct elements streamed")
  };

  println!(
    "{mode} {name}: {count} {counted}, {input_mb:.1} MB in, {output_mb:.1} MB out (ratio {:.2}), {seconds:.3} s, \
     {:.0} MB/s in, {:.0} MB/s out",
    output_mb / input_mb,
    input_mb / seconds,
    output_mb / seconds,
  );

  Ok(())
}

/// Reads `[file.mat [--inflate-only]] | [--synthetic [sentences]]`.
fn parse_arguments() -> anyhow::Result<Mode> {
  let mut args = std::env::args().skip(1);

  let Some(first) = args.next() else {
    return Ok(Mode::Synthetic(SENTENCES));
  };

  match first.as_str() {
    "--synthetic" => {
      let sentences = args
        .next()
        .map_or(Ok(SENTENCES), |count| count.parse())
        .context("sentences")?;

      Ok(Mode::Synthetic(sentences))
    }
    "--help" | "-h" => {
      println!("usage: mat_stream [<file.mat> [--inflate-only] | --synthetic [sentences]]");

      std::process::exit(0);
    }
    _ if first.starts_with('-') => bail!("unknown option {first}; see --help"),
    _ => Ok(Mode::File(first, args.next().is_some_and(|a| a == "--inflate-only"))),
  }
}

/// Parses every variable, streaming struct arrays one element at a time.
///
/// Returns the file's bytes, the bytes struct arrays inflated to, and the struct elements streamed.
fn stream<R: Read + Seek>(source: R) -> anyhow::Result<(u64, u64, usize)> {
  let mut file = MatFile::buffered(source)?;
  let len = file.len();
  let (mut output, mut elements, mut whole) = (0, 0, 0);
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
      whole += 1;
    }
  }

  println!(
    "variables read whole {whole}, values {}, zero-byte [] {}, chars with U+FFFD {}",
    census.values, census.empty, census.replacement
  );

  Ok((len, output, elements))
}

/// Counts of decoded values, checked as the file streams.
#[derive(Default)]
struct Census {
  /// Every value decoded, nested ones included.
  values: u64,
  /// Zero-byte `[]` values.
  empty: u64,
  /// Char values holding U+FFFD, the replacement character.
  replacement: u64,
}

impl Census {
  /// Counts each of `values` and everything inside them.
  fn add_all(&mut self, values: &[Value]) {
    for value in values {
      self.add(value);
    }
  }

  /// Counts `value` and everything inside it.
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

/// The headers of the compressed top-level elements of `source`.
///
/// The reader says where each element lies and whether it is compressed, so none of the format is repeated here.
fn compressed<R: Read + Seek>(source: R) -> anyhow::Result<Vec<VariableHeader>> {
  let mut headers = MatFile::buffered(source)?.list()?;
  headers.retain(|header| header.compressed);

  Ok(headers)
}

/// Inflates each of `elements` to nowhere, through buffers of the reader's own sizes.
///
/// Returns the file's bytes, the inflated bytes, and the compressed elements.
fn inflate<R: Read + Seek>(source: R, elements: &[VariableHeader]) -> anyhow::Result<(u64, u64, usize)> {
  let mut source = BufReader::with_capacity(FILE_BUFFER, source);
  let len = source.seek(SeekFrom::End(0))?;
  let mut output = 0;

  for element in elements {
    // An element's stored bytes follow its 8-byte tag.
    source.seek(SeekFrom::Start(element.offset + 8))?;

    let stored = (&mut source).take(element.stored_len);
    let mut zlib = BufReader::with_capacity(STREAM_BUFFER, ZlibDecoder::new(stored));

    output += io::copy(&mut zlib, &mut io::sink())?;
  }

  Ok((len, output, elements.len()))
}

/// A file shaped like a natural-reading corpus.
///
/// It holds `sentences` sentences. Each has its text, a whole-sentence EEG matrix and 15 words. Each word holds a
/// cell of EEG segments, or `[]` when the word was skipped.
fn synthetic(sentences: u32) -> anyhow::Result<Vec<u8>> {
  let mut values = Vec::new();

  for sentence in 0..sentences {
    let mut words = Vec::new();

    for word in 0..15 {
      let fixated = (sentence + word) % 4 != 0;
      let fixations = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::from(u32::from(fixated))])));

      let segments = Value::Cell(Cell {
        dims: Dims::new(&[1, 1]),
        items: vec![eeg(100, sentence * 15 + word)],
      });

      words.push(Value::Char(Char::from_text(&format!("word{word}"))));
      words.push(fixations);
      words.push(if fixated { segments } else { Value::Empty });
    }

    let content = Value::Char(Char::from_text(&format!(
      "Sentence {sentence} of the synthetic corpus."
    )));

    let words = Value::Struct(Struct {
      dims: Dims::row(15),
      fields: names(&["content", "nFixations", "rawEEG"]),
      values: words,
    });

    values.extend([content, eeg(2000, sentence), words]);
  }

  let corpus = Value::Struct(Struct {
    dims: Dims::row(sentences),
    fields: names(&["content", "rawData", "word"]),
    values,
  });

  Ok(write_mat(&[("sentenceData", &corpus)], WriteOptions::default())?)
}

/// Owned copies of field names.
fn names(fields: &[&str]) -> Vec<String> {
  fields.iter().map(|&field| field.to_owned()).collect()
}

/// Distinct noise values added to each sample.
const NOISE_LEVELS: u64 = 4096;

/// Microvolts between neighbouring noise values.
const NOISE_STEP: f32 = 0.01;

// Real ZuCo 1.0 files hold their EEG as `single` and inflate 1.28 (resultsZAB_TSR.mat: 565.3 MB in, 721.7 MB out) and
// 1.25 (resultsZDN_NR.mat: 529.9 MB in, 662.3 MB out), measured with `--inflate-only`. Rounded to this, the synthetic
// samples inflate 1.27 (`--synthetic 5`, 20 and 50 alike; 0.003 gave 1.26, 0.004 gave 1.30), so their MB/s compare
// with a real file's; the earlier full-entropy `double` noise barely compressed (1.04).
/// The resolution every sample is rounded to, in microvolts.
const QUANTUM: f32 = 0.0035;

/// A `CHANNELS x samples` `single` matrix: a smooth wave plus quantised noise, which compresses like recorded EEG.
fn eeg(samples: u32, seed: u32) -> Value {
  let mut state = u64::from(seed) | 1;

  let values = (0..CHANNELS * samples)
    .map(|i| {
      // xorshift64: cheap, deterministic noise.
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      let level = f32::from(u16::try_from(state % NOISE_LEVELS).unwrap_or(0));

      #[expect(clippy::cast_precision_loss, reason = "a sample index below 2^24 is exact")]
      let wave = (i as f32 / 40.0).sin() * 20.0;

      ((wave + level * NOISE_STEP) / QUANTUM).round() * QUANTUM
    })
    .collect();

  Value::Numeric(Numeric::new([CHANNELS, samples], Data::F32(values)))
}
