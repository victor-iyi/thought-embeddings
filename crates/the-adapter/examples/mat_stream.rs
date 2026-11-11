//! Streams every variable of a MAT file and reports throughput against the zlib ceiling.
//!
//! The walkthrough: open a file with [`MatFile::open`], read each top-level variable, stream struct arrays one
//! element at a time with [`Variable::into_struct_array`](the_adapter::mat::Variable::into_struct_array) (memory stays
//! bounded by one element), and count what was decoded. `--inflate-only` inflates every compressed element to
//! nowhere instead, with the reader's buffering: the most any parse of the file could achieve. Each line reports
//! the bytes in (the file) and out (decoded), their ratio, and what was counted: struct elements streamed when
//! parsing, `miCOMPRESSED` elements inflated in `--inflate-only` (a MATLAB file holds one per variable).
//!
//! ```sh
//! # A real file:
//! cargo run --release -p the-adapter --example mat_stream -- /abs/path/results.mat [--inflate-only]
//! # A synthetic file shaped like a reading corpus (sentences of words with EEG segments), written to a temp dir:
//! cargo run --release -p the-adapter --example mat_stream -- --synthetic 50
//! ```

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, bail};
use flate2::bufread::ZlibDecoder;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ArrayClass, ByteOrder, Cell, Char, Data, DataType, Dims, MatFile, Numeric, Struct, Value};

/// Bytes per megabyte, for the report.
const MB: f64 = 1e6;

/// Channels of the synthetic recordings.
const CHANNELS: u32 = 105;

fn main() -> anyhow::Result<()> {
  let mut args = std::env::args().skip(1);

  let Some(first) = args.next() else {
    bail!("usage: mat_stream <file.mat> [--inflate-only] | mat_stream --synthetic <sentences>");
  };

  if first == "--synthetic" {
    let sentences: u32 = args.next().as_deref().unwrap_or("50").parse().context("sentences")?;

    // Scratch under the workspace's `res/`, beside the store's own, so nothing this crate writes leaves `res/`.
    let scratch = the_store::workspace_res()?
      .context("run inside the thought-embeddings workspace, whose res/tmp holds the scratch file")?
      .join("tmp");

    std::fs::create_dir_all(&scratch)?;

    let dir = tempfile::tempdir_in(&scratch)?;
    let path = dir.path().join("synthetic.mat");
    let started = Instant::now();
    std::fs::write(&path, synthetic(sentences)?)?;

    println!(
      "wrote {} sentences in {:.2} s",
      sentences,
      started.elapsed().as_secs_f64()
    );

    report(&path, false)?;
    report(&path, true)?;

    return Ok(());
  }

  let inflate_only = args.next().is_some_and(|a| a == "--inflate-only");

  report(Path::new(&first), inflate_only)
}

/// Reads `path` once (parsing it, or only inflating it) and prints the throughput.
fn report(path: &Path, inflate_only: bool) -> anyhow::Result<()> {
  let start = Instant::now();
  let (input, output, count) = if inflate_only { inflate(path)? } else { stream(path)? };
  let seconds = start.elapsed().as_secs_f64();

  #[expect(clippy::cast_precision_loss, reason = "a report")]
  let (input_mb, output_mb) = (input as f64 / MB, output as f64 / MB);

  let (mode, counted) = if inflate_only {
    ("inflate-only", "compressed elements inflated")
  } else {
    ("parse", "struct elements streamed")
  };

  println!(
    "{mode} {}: {count} {counted}, {input_mb:.1} MB in, {output_mb:.1} MB out (ratio {:.2}), {seconds:.3} s, \
     {:.0} MB/s in, {:.0} MB/s out",
    path.display(),
    output_mb / input_mb,
    input_mb / seconds,
    output_mb / seconds,
  );

  Ok(())
}

/// Parses every variable, streaming struct arrays one element at a time; returns (file bytes, bytes parsed from
/// struct arrays, struct elements).
fn stream(path: &Path) -> anyhow::Result<(u64, u64, usize)> {
  let mut file = MatFile::open(path)?;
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

/// Inflates every compressed element to nowhere, with the same buffering the reader uses; returns (file bytes,
/// inflated bytes, compressed elements).
fn inflate(path: &Path) -> anyhow::Result<(u64, u64, usize)> {
  let mut source = BufReader::with_capacity(1 << 20, File::open(path).context("open")?);
  let len = source.seek(SeekFrom::End(0))?;
  let mut header = [0; 128];
  source.seek(SeekFrom::Start(0))?;
  source.read_exact(&mut header)?;

  let order = if &header[126..] == b"MI" {
    ByteOrder::Big
  } else {
    ByteOrder::Little
  };

  let (mut offset, mut output, mut elements) = (128, 0, 0);

  while offset < len {
    source.seek(SeekFrom::Start(offset))?;

    let mut tag = [0; 8];
    source.read_exact(&mut tag)?;

    let dtype = order.u32([tag[0], tag[1], tag[2], tag[3]]);
    let size = u64::from(order.u32([tag[4], tag[5], tag[6], tag[7]]));

    if dtype == DataType::Compressed.code() {
      let mut zlib = BufReader::with_capacity(256 << 10, ZlibDecoder::new((&mut source).take(size)));
      output += io::copy(&mut zlib, &mut io::sink())?;
      elements += 1;
    }

    // A plain element is padded to 8 bytes; a compressed one is not.
    offset += 8
      + if dtype == DataType::Compressed.code() {
        size
      } else {
        size.next_multiple_of(8)
      };
  }

  Ok((len, output, elements))
}

/// A file shaped like a natural-reading corpus: `sentences` sentences, each with its text, a whole-sentence EEG
/// matrix and 15 words that each hold a cell of EEG segments (empty for skipped words).
fn synthetic(sentences: u32) -> anyhow::Result<Vec<u8>> {
  let word_fields = ["content", "nFixations", "rawEEG"];
  let mut values = Vec::new();

  for sentence in 0..sentences {
    let mut words = Vec::new();

    for word in 0..15 {
      let fixated = (sentence + word) % 4 != 0;
      words.push(Value::Char(Char::from_text(&format!("word{word}"))));

      words.push(Value::Numeric(Numeric::new(
        [1, 1],
        Data::F64(vec![f64::from(u32::from(fixated))]),
      )));

      words.push(if fixated {
        Value::Cell(Cell {
          dims: Dims::new(&[1, 1]),
          items: vec![eeg(100, sentence * 15 + word)],
        })
      } else {
        Value::Empty
      });
    }

    values.push(Value::Char(Char::from_text(&format!(
      "Sentence {sentence} of the synthetic corpus."
    ))));

    values.push(eeg(2000, sentence));

    values.push(Value::Struct(Struct {
      dims: Dims::row(15),
      fields: word_fields.iter().map(|&f| f.to_owned()).collect(),
      values: words,
    }));
  }

  let corpus = Value::Struct(Struct {
    dims: Dims::row(sentences),
    fields: ["content", "rawData", "word"].iter().map(|&f| f.to_owned()).collect(),
    values,
  });

  Ok(write_mat(&[("sentenceData", &corpus)], WriteOptions::default())?)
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

/// A `CHANNELS x samples` `single` matrix: a deterministic smooth wave plus quantised noise, compressing like
/// recorded EEG.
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
