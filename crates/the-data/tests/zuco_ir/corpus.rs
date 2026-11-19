//! The synthetic two-subject corpus of this binary, and the engine build that reads it.

use std::collections::BTreeMap;
use std::path::Path;

use the_adapter::Adapter;
use the_adapter::mat::Value;
use the_adapter::mat73::Mat73File;
use the_data::zuco::layout::EEG_CHANNELS;
use the_data::zuco1::ZUCO1;
use the_data::zuco2::ZUCO2;
use the_ingest::{BuildSummary, Options};
use the_store::Store;

use crate::synthetic::{
  Noise, WORD, as_zuco2, cell, corpus_value_seeded, double, nan, rows_of, single, structure, text, write_corpus_file,
  write_corpus_file_v73,
};

/// Sentence 5: a whitespace-only word, a slot with eye tracking but no EEG, and a NaN eye-tracking placeholder.
pub fn with_extra_sentence(seed: u64) -> Value {
  let Value::Struct(mut sentences) = corpus_value_seeded(seed) else {
    unreachable!("the corpus is a struct array")
  };

  let mut noise = Noise(seed + 1000);
  let buffer = noise.rows(6, EEG_CHANNELS);

  let words = structure(
    &WORD,
    vec![
      vec![
        text("  "),
        double([1, 1], vec![4.0]),
        cell(vec![single(105, rows_of(&buffer, 0, 2))]),
        cell(vec![single(4, noise.et(2))]),
        double([1, 1], vec![1.0]),
      ],
      vec![
        text("here"),
        Value::Empty,
        cell(vec![single(105, rows_of(&buffer, 3, 5))]),
        cell(vec![single(4, noise.et(3)), single(4, noise.et(2)), nan()]),
        double([1, 1], vec![3.0]),
      ],
    ],
  );

  sentences.values.extend([
    text("Extra words here"),
    single(105, buffer),
    words,
    double([1, 1], vec![0.0]),
  ]);

  sentences.dims = [1, 6].into();

  Value::Struct(sentences)
}

/// Which corpus a synthetic source stands for.
#[derive(Clone, Copy)]
pub enum Corpus {
  /// ZuCo 1.0: MAT v5, single samples, subjects `Z..`.
  Zuco1,
  /// ZuCo 2.0: MAT v7.3, double samples, subjects `Y..`.
  Zuco2,
}

impl Corpus {
  /// The adapter the engine runs for this corpus.
  pub fn adapter(self) -> &'static (dyn Adapter + Send) {
    match self {
      Self::Zuco1 => &ZUCO1,
      Self::Zuco2 => &ZUCO2,
    }
  }
}

/// Writes the two-subject corpus into `dir`; returns each file's `sentenceData` as the native reader reads it back.
pub fn corpus_of(dir: &Path, corpus: Corpus) -> BTreeMap<String, Value> {
  std::fs::create_dir_all(dir).unwrap();

  let mut files = BTreeMap::new();

  for (subject, seed) in [("AA", 7), ("AB", 11)] {
    let value = with_extra_sentence(seed);

    let read = match corpus {
      Corpus::Zuco1 => {
        let name = format!("resultsZ{subject}_NR.mat");
        write_corpus_file(dir, &name, &value);

        (name, value)
      }
      Corpus::Zuco2 => {
        let name = format!("resultsY{subject}_NR.mat");
        let path = write_corpus_file_v73(dir, &name, &as_zuco2(&value), seed == 11);

        let back = Mat73File::open(std::fs::File::open(path).unwrap())
          .unwrap()
          .read("sentenceData")
          .unwrap();

        assert_eq!(
          back.as_ref(),
          Some(&as_zuco2(&value)),
          "the v7.3 file reads back as written"
        );

        (name, back.unwrap())
      }
    };

    files.insert(read.0, read.1);
  }

  files
}

/// [`corpus_of`] for ZuCo 1.0.
pub fn corpus(dir: &Path) -> BTreeMap<String, Value> {
  corpus_of(dir, Corpus::Zuco1)
}

/// Builds the source folder `source` into `store` with `corpus`'s adapter.
pub fn build_of(store: &Store, source: &Path, corpus: Corpus) -> BuildSummary {
  the_ingest::build(store, corpus.adapter(), source, &Options::default()).unwrap()
}

/// [`build_of`] for ZuCo 1.0.
pub fn build(store: &Store, source: &Path) -> BuildSummary {
  build_of(store, source, Corpus::Zuco1)
}
