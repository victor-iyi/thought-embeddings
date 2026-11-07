//! A synthetic ZuCo-shaped corpus built with the MAT test writer, shared by the L2 and IR tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]
#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::fs;
use std::path::Path;

use the_data::zuco1::layout::EEG_CHANNELS;
use the_ingest::mat::testing::{WriteOptions, write_mat};
use the_ingest::mat::{ByteOrder, Cell, Char, Data, Dims, Numeric, Struct, Value};

/// A deterministic stream of distinct finite floats in [1, 2), so every row is unique.
pub struct Noise(pub u64);

impl Noise {
  pub fn rows(&mut self, rows: usize, channels: usize) -> Vec<f32> {
    (0..rows * channels)
      .map(|_| {
        self.0 = self
          .0
          .wrapping_mul(6_364_136_223_846_793_005)
          .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(self.0 >> 41).unwrap();
        f32::from_bits(0x3f80_0000 | bits)
      })
      .collect()
  }

  /// Eye-tracking rows (time, x, y, pupil) whose time column steps by 2 ms, as a 500 Hz tracker's does.
  pub fn et(&mut self, rows: usize) -> Vec<f32> {
    let mut data = self.rows(rows, 4);
    for (t, sample) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
      sample[0] = 1000.0 + 2.0 * f32::from(u16::try_from(t).unwrap());
    }
    data
  }
}

pub fn single(channels: u32, data: Vec<f32>) -> Value {
  let rows = u32::try_from(data.len()).unwrap() / channels;
  Value::Numeric(Numeric::new([channels, rows], Data::F32(data)))
}

pub fn double(dims: impl Into<Dims>, data: Vec<f64>) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(data)))
}

pub fn nan() -> Value {
  double([1, 1], vec![f64::from_bits(0xfff8_0000_0000_0000)])
}

pub fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

pub fn cell(items: Vec<Value>) -> Value {
  let n = u32::try_from(items.len()).unwrap();
  Value::Cell(Cell {
    dims: [1, n].into(),
    items,
  })
}

pub fn rows_of(buffer: &[f32], from: usize, to: usize) -> Vec<f32> {
  buffer[from * EEG_CHANNELS..to * EEG_CHANNELS].to_vec()
}

pub fn structure(fields: &[&str], elements: Vec<Vec<Value>>) -> Value {
  let n = u32::try_from(elements.len()).unwrap();
  Value::Struct(Struct {
    dims: [1, n].into(),
    fields: fields.iter().map(|&f| f.to_owned()).collect(),
    values: elements.into_iter().flatten().collect(),
  })
}

pub const WORD: [&str; 5] = ["content", "FFD", "rawEEG", "rawET", "nFixations"];
pub const SENTENCE: [&str; 4] = ["content", "rawData", "word", "omissionRate"];

/// Five sentences exercising every segment kind, both alignments, presence states and field-order differences.
pub fn corpus_value() -> Value {
  corpus_value_seeded(7)
}

/// [`corpus_value`] with every sample drawn from `seed`: the same texts and structure, other EEG and eye tracking.
pub fn corpus_value_seeded(seed: u64) -> Value {
  let mut noise = Noise(seed);
  let buffers: Vec<Vec<f32>> = [12, 10, 9, 8].iter().map(|&t| noise.rows(t, EEG_CHANNELS)).collect();
  let et = |noise: &mut Noise, rows| single(4, noise.et(rows));

  // Sentence 0: a slice of its own buffer and a NaN placeholder; a non-fixated word with `1 x 0` doubles.
  let s0_words = structure(
    &WORD,
    vec![
      vec![
        text("The"),
        double([1, 1], vec![2.5]),
        cell(vec![single(105, rows_of(&buffers[0], 2, 5)), nan()]),
        cell(vec![et(&mut noise, 3), et(&mut noise, 1)]),
        double([1, 1], vec![2.0]),
      ],
      vec![
        text("cat"),
        Value::Empty,
        double([1, 0], vec![]),
        double([1, 0], vec![]),
        double([1, 1], vec![0.0]),
      ],
    ],
  );

  // Sentence 1: a prefix slice (its buffer's last 2 rows, then 3 of its own) and an own segment.
  let mut prefix = rows_of(&buffers[1], 8, 10);
  prefix.extend(noise.rows(3, EEG_CHANNELS));
  let s1_words = structure(
    &WORD,
    vec![
      vec![
        text("sat"),
        nan(),
        cell(vec![single(105, prefix)]),
        cell(vec![et(&mut noise, 5)]),
        double([1, 1], vec![1.0]),
      ],
      vec![
        text("down"),
        double([1, 1], vec![f64::NAN]),
        cell(vec![single(105, noise.rows(4, EEG_CHANNELS))]),
        cell(vec![et(&mut noise, 4)]),
        double([1, 1], vec![1.0]),
      ],
    ],
  );

  // Sentence 2: segments sliced from sentence 3's buffer (+1) and sentence 1's (-1), as in ZJS_NR.
  let s2_words = structure(
    &WORD,
    vec![vec![
      text("on"),
      double([1, 1], vec![3.0]),
      cell(vec![
        single(105, rows_of(&buffers[3], 1, 4)),
        single(105, rows_of(&buffers[1], 0, 2)),
      ]),
      cell(vec![et(&mut noise, 3), et(&mut noise, 2)]),
      double([1, 1], vec![2.0]),
    ]],
  );

  // Sentence 3: the word struct has another field order and lacks FFD.
  let s3_words = structure(
    &["rawET", "content", "nFixations", "rawEEG"],
    vec![vec![
      cell(vec![et(&mut noise, 2)]),
      text("the"),
      double([1, 1], vec![1.0]),
      cell(vec![single(105, rows_of(&buffers[3], 5, 7))]),
    ]],
  );

  let sentences = vec![
    vec![
      text("The cat"),
      single(105, buffers[0].clone()),
      s0_words,
      Value::Numeric(Numeric {
        storage: the_ingest::mat::DataType::UInt8,
        ..Numeric::new([1, 1], Data::F64(vec![0.0]))
      }),
    ],
    vec![text("sat down"), single(105, buffers[1].clone()), s1_words, nan()],
    vec![
      text("on"),
      single(105, buffers[2].clone()),
      s2_words,
      double([1, 1], vec![0.5]),
    ],
    vec![
      text("the"),
      single(105, buffers[3].clone()),
      s3_words,
      double([1, 1], vec![0.0]),
    ],
    // Sentence 4: no EEG (a NaN placeholder), `word` is not a struct, and the text holds U+FFFD.
    vec![text("St. Paul\u{FFFD}s"), nan(), nan(), Value::Empty],
  ];

  structure(&SENTENCE, sentences)
}

pub fn write_corpus_file(dir: &Path, name: &str, value: &Value) -> std::path::PathBuf {
  let options = WriteOptions {
    order: ByteOrder::Little,
    compress: true,
    small_elements: true,
  };
  let path = dir.join(name);
  fs::write(&path, write_mat(&[("sentenceData", value)], options).unwrap()).unwrap();
  path
}
