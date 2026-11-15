//! A synthetic ZuCo-shaped corpus built with the MAT test writers (v5 for ZuCo 1.0, v7.3 for ZuCo 2.0), shared by the
//! L2 and IR tests.

// Not `expect`: which items go unused differs from one test binary to the next, and one binary uses them all.
#![allow(dead_code, unused_imports, reason = "each test binary uses a different subset")]
#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::fs;
use std::path::Path;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, Cell, Char, Data, DataType, Logical, Numeric, Struct, Value};
use the_adapter::mat73::testing::write_mat73;
use the_adapter::samples::Precision;
use the_data::zuco::Corpus;
use the_data::zuco::layout::EEG_CHANNELS;
// The value builders, and the unit a results file name stands for, are the library's own test fixtures.
pub use the_data::zuco::testing::{cell, double, single, structure, text, unit};

/// A deterministic stream of distinct finite floats in [1, 2), so every row is unique.
pub struct Noise(pub u64);

impl Noise {
  /// The next `rows` rows of `channels` values each, time-major.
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

// Its sign bit is set (`fff8000000000000`), unlike `f64::NAN`'s: the golden tests pin these bits.
/// A `1 x 1` double NaN: ZuCo's placeholder for a missing matrix.
pub fn nan() -> Value {
  double([1, 1], vec![f64::from_bits(0xfff8_0000_0000_0000)])
}

/// Rows `from..to` of an EEG `buffer` (105 values per row), copied.
pub fn rows_of(buffer: &[f32], from: usize, to: usize) -> Vec<f32> {
  buffer[from * EEG_CHANNELS..to * EEG_CHANNELS].to_vec()
}

/// The fields of the corpus's `word` structs, in file order.
pub const WORD: [&str; 5] = ["content", "FFD", "rawEEG", "rawET", "nFixations"];

/// The fields of the corpus's `sentenceData`, in file order.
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
        storage: the_adapter::mat::DataType::UInt8,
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

/// Writes `value` as the `sentenceData` of a MAT v5 file `name` in `dir`, compressed; returns the file's path.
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

/// `value` as ZuCo 2.0 stores it: every `single` array as `double`, every storage type the one a v7.3 file gives.
///
/// Each sample is moved three quarters of an `f32` step up. So it is no `f32`, and rounding it to nearest is told
/// apart from truncating it. NaNs and infinities stay as they are.
pub fn as_zuco2(value: &Value) -> Value {
  let nudge = |v: f32| {
    if v.is_finite() {
      f64::from(v) + 0.75 * (f64::from(v.next_up()) - f64::from(v))
    } else {
      f64::from(v)
    }
  };

  match value {
    Value::Numeric(Numeric {
      dims,
      real: Data::F32(data),
      imag: None,
      ..
    }) => Value::Numeric(Numeric::new(
      dims.clone(),
      Data::F64(data.iter().map(|&v| nudge(v)).collect()),
    )),
    // A v7.3 file stores every array in its class's own type, and chars as UTF-16 code units.
    Value::Numeric(n) => Value::Numeric(Numeric::new(n.dims.clone(), n.real.clone())),
    Value::Char(c) => Value::Char(Char {
      storage: DataType::UInt16,
      ..c.clone()
    }),
    Value::Logical(l) => Value::Logical(Logical {
      storage: DataType::UInt8,
      ..l.clone()
    }),
    Value::Cell(c) => Value::Cell(Cell {
      dims: c.dims.clone(),
      items: c.items.iter().map(as_zuco2).collect(),
    }),
    Value::Struct(s) => Value::Struct(Struct {
      dims: s.dims.clone(),
      fields: s.fields.clone(),
      values: s.values.iter().map(as_zuco2).collect(),
    }),
    Value::Empty => Value::Empty,
  }
}

/// Writes `value` as the `sentenceData` of a MAT v7.3 file `name` in `dir`, chunked and deflated (`shuffle`d or not);
/// returns the file's path.
pub fn write_corpus_file_v73(dir: &Path, name: &str, value: &Value, shuffle: bool) -> std::path::PathBuf {
  let options = the_adapter::mat73::testing::WriteOptions {
    shuffle,
    ..the_adapter::mat73::testing::WriteOptions::default()
  };

  let path = dir.join(name);
  fs::write(&path, write_mat73(&[("sentenceData", value)], options).unwrap()).unwrap();

  path
}

/// Writes `value` as the results file `name` of `corpus` in `dir`, as the corpus stores it: MAT v5 as it is for a
/// single-precision corpus, and for a double-precision one MAT v7.3 with every sample moved off the `f32` grid
/// ([`as_zuco2`]), so rounding is told apart from truncating.
pub fn write_file_of(corpus: &Corpus, dir: &Path, name: &str, value: &Value) -> std::path::PathBuf {
  match corpus.precision {
    Precision::Single => write_corpus_file(dir, name, value),
    Precision::Double => write_corpus_file_v73(dir, name, &as_zuco2(value), true),
  }
}

/// Runs `work` on a pool of `threads` threads: every parallel step inside it sees that many.
pub fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap()
    .install(work)
}
