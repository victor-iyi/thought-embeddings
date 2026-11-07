//! The L2 writer, its digest and the pipeline, on synthetic ZuCo-shaped files built with the MAT test writer.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

mod rebuild;
mod strategies;

use proptest::prelude::*;
use proptest::sample::subsequence;
use zte_ingest::mat::testing::{WriteOptions, write_mat};
use zte_ingest::mat::{ByteOrder, Cell, Char, Data, Dims, MatFile, Numeric, Struct, Value};
use zte_ingest::pipeline::{self, Options, ParityStatus, write_l2};
use zte_ingest::zuco::layout::{self, ALIGNMENT_NONE, EEG_CHANNELS, segment};
use zte_ingest::zuco::{Digest, L2File, PatternDigest, SegmentKind, digest};
use zte_ingest::{IngestError, probe, probe_with};
use zte_store::{Cancel, Determinism, Recipe, Store, StoreError};

/// A deterministic stream of distinct finite floats in [1, 2), so every row is unique.
struct Noise(u64);

impl Noise {
  fn rows(&mut self, rows: usize, channels: usize) -> Vec<f32> {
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
}

fn single(channels: u32, data: Vec<f32>) -> Value {
  let rows = u32::try_from(data.len()).unwrap() / channels;
  Value::Numeric(Numeric::new([channels, rows], Data::F32(data)))
}

fn double(dims: impl Into<Dims>, data: Vec<f64>) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(data)))
}

fn nan() -> Value {
  double([1, 1], vec![f64::from_bits(0xfff8_0000_0000_0000)])
}

fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

fn cell(items: Vec<Value>) -> Value {
  let n = u32::try_from(items.len()).unwrap();
  Value::Cell(Cell {
    dims: [1, n].into(),
    items,
  })
}

fn rows_of(buffer: &[f32], from: usize, to: usize) -> Vec<f32> {
  buffer[from * EEG_CHANNELS..to * EEG_CHANNELS].to_vec()
}

fn structure(fields: &[&str], elements: Vec<Vec<Value>>) -> Value {
  let n = u32::try_from(elements.len()).unwrap();
  Value::Struct(Struct {
    dims: [1, n].into(),
    fields: fields.iter().map(|&f| f.to_owned()).collect(),
    values: elements.into_iter().flatten().collect(),
  })
}

const WORD: [&str; 5] = ["content", "FFD", "rawEEG", "rawET", "nFixations"];
const SENTENCE: [&str; 4] = ["content", "rawData", "word", "omissionRate"];

/// Five sentences exercising every segment kind, both alignments, presence states and field-order differences.
fn corpus_value() -> Value {
  let mut noise = Noise(7);
  let buffers: Vec<Vec<f32>> = [12, 10, 9, 8].iter().map(|&t| noise.rows(t, EEG_CHANNELS)).collect();
  let et = |noise: &mut Noise, rows| single(4, noise.rows(rows, 4));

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
        storage: zte_ingest::mat::DataType::UInt8,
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

fn write_corpus_file(dir: &Path, name: &str, value: &Value) -> std::path::PathBuf {
  let options = WriteOptions {
    order: ByteOrder::Little,
    compress: true,
    small_elements: true,
  };
  let path = dir.join(name);
  fs::write(&path, write_mat(&[("sentenceData", value)], options).unwrap()).unwrap();
  path
}

// The digest specification applied to a value tree directly: the oracle the L2 digest must agree with.
#[derive(Default)]
struct Oracle(BTreeMap<String, (blake3::Hasher, u64)>);

impl Oracle {
  fn feed(&mut self, pattern: String, parts: &[&[u8]]) {
    let entry = self.0.entry(pattern).or_default();
    for part in parts {
      entry.0.update(part);
    }
    entry.1 += 1;
  }

  fn visit(&mut self, value: &Value, path: &str) {
    let tag = |name: &str| [(name.len() as u64).to_le_bytes().to_vec(), name.as_bytes().to_vec()].concat();
    let dims_record = |dims: &[u32]| {
      let mut out = (dims.len() as u64).to_le_bytes().to_vec();
      for &d in dims {
        out.extend(u64::from(d).to_le_bytes());
      }
      out
    };
    let Some(dims) = value.dims() else {
      self.feed(
        path.to_owned(),
        &[&tag("empty"), &dims_record(&zte_ingest::zuco::digest::EMPTY_DIMS)],
      );
      return;
    };
    if value.numel() == 0 {
      self.feed(path.to_owned(), &[&tag("empty"), &dims_record(dims)]);
      return;
    }
    match value {
      Value::Struct(s) => {
        self.feed(format!("{path}#dims"), &[&dims_record(dims)]);
        for element in s.elements() {
          for (name, item) in s.fields.iter().zip(element) {
            self.visit(item, &format!("{path}.{name}"));
          }
        }
      }
      Value::Cell(c) => {
        self.feed(format!("{path}#dims"), &[&dims_record(dims)]);
        for item in &c.items {
          self.visit(item, &format!("{path}{{}}"));
        }
      }
      Value::Char(c) => {
        let utf8 = c.text().into_bytes();
        self.feed(
          path.to_owned(),
          &[
            &tag("char"),
            &dims_record(dims),
            &(utf8.len() as u64).to_le_bytes(),
            &utf8,
          ],
        );
      }
      Value::Logical(l) => {
        let bytes: Vec<u8> = l.data.iter().map(|&b| u8::from(b)).collect();
        self.feed(path.to_owned(), &[&tag("logical"), &dims_record(dims), &bytes]);
      }
      Value::Numeric(n) => {
        let imag = n.imag.as_ref().map_or(&[][..], |(_, d)| d.as_bytes());
        self.feed(
          path.to_owned(),
          &[&tag(n.class().name()), &dims_record(dims), n.real.as_bytes(), imag],
        );
      }
      Value::Empty => unreachable!("handled above"),
    }
  }

  fn digest(value: &Value) -> Digest {
    let mut oracle = Self::default();
    oracle.visit(value, "sentenceData");
    oracle
      .0
      .into_iter()
      .map(|(name, (hasher, count))| {
        (
          name,
          PatternDigest {
            blake3: hasher.finalize().to_hex().to_string(),
            count,
          },
        )
      })
      .collect()
  }
}

fn parse_to(dir: &Path, source: &Path) -> zte_ingest::zuco::FileReport {
  let (_, report, _) = write_l2(source, dir, &Cancel::new(), &mut |_| {}).unwrap();
  report
}

#[test]
fn the_l2_digest_equals_the_specification_applied_to_the_values() {
  let work = tempfile::tempdir().unwrap();
  let value = corpus_value();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let ours = digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap();

  assert_eq!(ours, Oracle::digest(&value));
  assert!(ours.contains_key("sentenceData.word.rawEEG{}"));
  assert_eq!(ours["sentenceData.word.rawEEG{}"].count, 7);
}

#[test]
fn every_segment_kind_and_alignment_is_recorded() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  let report = parse_to(&out, &source);

  let eeg = &report.segments.eeg;
  assert_eq!(eeg.get("slice"), Some(&4), "{eeg:?}");
  assert_eq!(eeg.get("prefix_slice"), Some(&1));
  assert_eq!(eeg.get("own"), Some(&1));
  assert_eq!(eeg.get("other"), Some(&1), "the 1 x 1 NaN placeholder");
  let alignment = &report.segments.alignment;
  assert_eq!(alignment.get("0"), Some(&3), "{alignment:?}");
  assert_eq!(alignment.get("+1"), Some(&1));
  assert_eq!(alignment.get("-1"), Some(&1));
  assert_eq!(alignment.get("none"), Some(&1));
  assert_eq!(report.segments.shifted_sentences.get("+1"), Some(&vec![2]));
  assert_eq!(report.segments.shifted_sentences.get("-1"), Some(&vec![2]));

  let l2 = L2File::open(&out).unwrap();
  let segments = l2.segments().unwrap();
  let shifted = segments
    .iter()
    .find(|s| s[segment::SENTENCE] == 2 && s[segment::CELL] == 0)
    .unwrap();
  assert_eq!(shifted[segment::BUFFER], 3);
  assert_eq!(shifted[segment::ALIGNMENT], 1);
  let prefix = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::PrefixSlice as i64)
    .unwrap();
  assert_eq!((prefix[segment::ROWS_IN], prefix[segment::OWN_ROWS]), (2, 3));
  let placeholder = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::Other as i64)
    .unwrap();
  assert_eq!(placeholder[segment::ALIGNMENT], ALIGNMENT_NONE);
  assert_eq!(placeholder[segment::CELL], 1, "cell order is kept");

  // Own rows: the prefix slice's 3-row tail and the 4-row own segment.
  assert_eq!(report.samples.eeg_own_rows, 7);
  assert_eq!(report.samples.segment_rows, 3 + 5 + 4 + 3 + 2 + 2);
  assert_eq!(report.sentences, 5);
  assert_eq!(report.sentences_with_raw, 4);
}

#[test]
fn missing_empty_and_nan_are_kept_apart() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  let report = parse_to(&out, &source);

  let ffd = report.fields["sentenceData.word.FFD"];
  assert_eq!(ffd.missing, 1, "sentence 3's word struct lacks FFD");
  assert_eq!(ffd.empty, 1, "a zero-byte [] in sentence 0");
  assert_eq!(ffd.present, 4);
  assert_eq!(
    (ffd.nan, ffd.with_nan),
    (2, 2),
    "two NaN values, never standing for absence"
  );

  let raw = report.fields["sentenceData.rawData"];
  assert_eq!((raw.present, raw.with_nan), (5, 1));
  let content = report.fields["sentenceData.content"];
  assert_eq!((content.non_ascii, content.replacement), (1, 1));
  let omission = report.fields["sentenceData.omissionRate"];
  assert_eq!(omission.empty, 1);
  assert_eq!(
    report.words, 6,
    "elements of the word structs; sentence 4's word is a double"
  );
}

#[test]
fn field_order_differences_keep_each_structs_own_order() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let schema: serde_json::Value = serde_json::from_slice(&fs::read(out.join(layout::SCHEMA)).unwrap()).unwrap();
  let sets = schema["field_sets"].as_array().unwrap();
  assert!(sets.contains(&serde_json::json!(WORD)));
  assert!(sets.contains(&serde_json::json!(["rawET", "content", "nFixations", "rawEEG"])));
}

#[test]
fn writing_twice_gives_identical_bytes() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let (a, b) = (work.path().join("a"), work.path().join("b"));
  parse_to(&a, &source);
  parse_to(&b, &source);

  let files = |dir: &Path| {
    let mut out = Vec::new();
    for group in ["samples", "index", "fields"] {
      for entry in fs::read_dir(dir.join(group)).unwrap() {
        let path = entry.unwrap().path();
        out.push((path.strip_prefix(dir).unwrap().to_owned(), fs::read(&path).unwrap()));
      }
    }
    out.push((layout::REPORT.into(), fs::read(dir.join(layout::REPORT)).unwrap()));
    out.sort();
    out
  };
  assert_eq!(files(&a), files(&b));
}

#[test]
fn probe_lists_every_pattern_with_its_classes() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let probe = probe(&source).unwrap();

  let variable = &probe.variables[0];
  assert_eq!(
    (variable.name.as_str(), variable.class.as_str(), variable.dims.as_str()),
    ("sentenceData", "struct", "1x5")
  );
  let words = variable
    .paths
    .iter()
    .find(|p| p.pattern == "sentenceData.word")
    .unwrap();
  assert_eq!(words.classes.get("struct"), Some(&4));
  assert_eq!(words.classes.get("double/miDOUBLE"), Some(&1));
  let omission = variable
    .paths
    .iter()
    .find(|p| p.pattern == "sentenceData.omissionRate")
    .unwrap();
  assert_eq!(
    omission.classes.get("double/miUINT8"),
    Some(&1),
    "the storage type is recorded"
  );
}

fn corpus(dir: &Path) {
  let value = corpus_value();
  write_corpus_file(dir, "resultsZAA_NR.mat", &value);
  write_corpus_file(
    dir,
    "resultsZAB_SR.mat",
    &structure(
      &SENTENCE,
      vec![vec![
        text("x"),
        single(105, Noise(3).rows(4, EEG_CHANNELS)),
        nan(),
        nan(),
      ]],
    ),
  );
  fs::write(dir.join("notes.txt"), "ignored").unwrap();
}

#[test]
fn a_second_parse_is_all_hits_and_keeps_the_same_index() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();

  let first = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  let second = pipeline::parse(&store, work.path(), &Options::default()).unwrap();

  assert_eq!(first.created(), 2);
  assert_eq!(second.created(), 0);
  assert_eq!(first.key, second.key);
  assert_eq!(second.index.files.len(), 2);
  assert!(second.index.files.iter().all(|f| f.parity == ParityStatus::Unchecked));
  assert_eq!(second.index.files[1].eeg_offset, first.index.files[0].samples.eeg_rows);
}

#[test]
fn a_parsed_but_unchecked_corpus_is_pinned_unverified_and_the_gate_refuses_it() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();

  let parsed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();

  assert!(!parsed.index.verified);
  let (_, pinned) = pipeline::pinned_index(&store).unwrap().unwrap();
  assert!(!pinned.verified, "status and resume still see the pinned index");
  match pinned.require_verified() {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(unchecked, ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]);
      assert_eq!(failed, [] as [String; 0]);
    }
    other => panic!("expected Unverified, got {other:?}"),
  }
  assert!(matches!(
    pipeline::verified_index(&store),
    Err(IngestError::Unverified { .. })
  ));
}

fn write_reference(references: &Path, stem: &str, digest: &Digest) {
  fs::write(
    references.join(format!("{stem}.json")),
    zte_ingest::zuco::digest::to_json(digest).unwrap(),
  )
  .unwrap();
}

fn single_sentence() -> Value {
  structure(
    &SENTENCE,
    vec![vec![
      text("x"),
      single(105, Noise(3).rows(4, EEG_CHANNELS)),
      nan(),
      nan(),
    ]],
  )
}

#[test]
fn only_a_corpus_whose_every_file_passes_is_verified() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));

  let partial = pipeline::verify(&store, &references, &Cancel::new()).unwrap();
  assert!(!partial.index.verified, "one file has no reference");
  assert_eq!(partial.missing(), ["resultsZAB_SR.mat"]);
  assert_eq!((partial.checked(), partial.failed()), (1, 0));

  write_reference(&references, "resultsZAB_SR", &Oracle::digest(&single_sentence()));
  let full = pipeline::verify(&store, &references, &Cancel::new()).unwrap();
  assert!(full.index.verified);
  full.index.require_verified().unwrap();
  let (key, _) = pipeline::verified_index(&store).unwrap();
  assert_eq!(key, full.key);
}

#[test]
fn verify_refuses_a_missing_or_empty_reference_directory() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();

  let typo = work.path().join("no-such-dir");
  assert!(matches!(
    pipeline::verify(&store, &typo, &Cancel::new()),
    Err(IngestError::NoReferences { .. })
  ));
  let empty = work.path().join("empty");
  fs::create_dir(&empty).unwrap();
  fs::write(empty.join("resultsZZZ_NR.json"), "{}").unwrap();
  assert!(matches!(
    pipeline::verify(&store, &empty, &Cancel::new()),
    Err(IngestError::NoReferences { .. })
  ));
  assert_eq!(
    pipeline::pinned_index(&store).unwrap().unwrap().0,
    parsed.key,
    "a refused verify changes nothing"
  );
}

#[test]
fn a_reference_computed_from_another_source_is_refused() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));
  let sidecar = references.join("resultsZAA_NR.source.json");

  fs::write(&sidecar, format!("{{\"source_blake3\": \"{}\"}}", "0".repeat(64))).unwrap();
  assert!(matches!(
    pipeline::verify(&store, &references, &Cancel::new()),
    Err(IngestError::StaleReference { .. })
  ));

  let source = parsed.index.files[0].source_blake3;
  fs::write(
    &sidecar,
    format!("{{\"source_blake3\": \"{source}\", \"scipy\": \"1.18.1\"}}"),
  )
  .unwrap();
  let summary = pipeline::verify(&store, &references, &Cancel::new()).unwrap();
  assert!(matches!(summary.index.files[0].parity, ParityStatus::Pass { .. }));
}

#[test]
fn verify_passes_on_a_true_reference_and_fails_on_a_wrong_one() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  pipeline::parse(&store, work.path(), &Options::default()).unwrap();

  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  let mut truth = Oracle::digest(&corpus_value());
  fs::write(
    references.join("resultsZAA_NR.json"),
    zte_ingest::zuco::digest::to_json(&truth).unwrap(),
  )
  .unwrap();
  let summary = pipeline::verify(&store, &references, &Cancel::new()).unwrap();
  assert!(matches!(summary.index.files[0].parity, ParityStatus::Pass { .. }));
  assert_eq!(
    summary.index.files[1].parity,
    ParityStatus::Unchecked,
    "no reference for this one"
  );
  assert!(!summary.index.verified);

  // A parse after verify carries the parity forward: same index, nothing redone.
  let again = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  assert_eq!(again.key, summary.key);

  truth.get_mut("sentenceData.content").unwrap().count += 1;
  fs::write(
    references.join("resultsZAA_NR.json"),
    zte_ingest::zuco::digest::to_json(&truth).unwrap(),
  )
  .unwrap();
  let failed = pipeline::verify(&store, &references, &Cancel::new()).unwrap();
  assert!(matches!(
    failed.index.files[0].parity,
    ParityStatus::Fail { mismatched: 1, .. }
  ));
  assert_eq!(failed.failed(), 1);
  assert!(matches!(
    failed.index.require_verified(),
    Err(IngestError::Unverified { failed, .. }) if failed == ["resultsZAA_NR.mat"]
  ));
}

#[test]
fn a_parse_cancelled_mid_file_publishes_nothing_and_leaves_no_staging() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  let recipe = Recipe::new("test.l2", zte_store::producer!("test/l2", 1));

  let result = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut after_first = |_| cancel.cancel();
    match write_l2(&source, dir, &cancel, &mut after_first) {
      Ok((entries, _, _)) => Ok(entries),
      Err(IngestError::Cancelled) => Err(Box::new(StoreError::Cancelled)),
      Err(error) => Err(Box::new(error)),
    }
  });

  assert!(matches!(result, Err(StoreError::Cancelled)));
  assert!(!store.contains(&recipe.key()));
  assert_eq!(fs::read_dir(work.path().join("store/tmp")).unwrap().count(), 0);
}

#[test]
fn a_cancelled_corpus_parse_publishes_no_index_and_a_rerun_does_only_the_unfinished_files() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = pipeline::parse(&store, work.path(), &Options { jobs: 1, cancel });
  assert!(matches!(stopped, Err(IngestError::Cancelled)));
  assert!(pipeline::pinned_index(&store).unwrap().is_none());

  // One file finished before an interruption: the rerun parses only the other.
  let source = work.path().join("resultsZAA_NR.mat");
  let finished = pipeline::l2_recipe(store.fingerprint(&source).unwrap()).unwrap();
  store
    .get_or_create_prehashed(&finished, Determinism::Exact, |dir| {
      Ok(write_l2(&source, dir, &Cancel::new(), &mut |_| {})?.0)
    })
    .unwrap();
  let resumed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  assert_eq!(resumed.created(), 1);
  assert_eq!(resumed.files.len(), 2);
  assert_eq!(fs::read_dir(work.path().join("store/tmp")).unwrap().count(), 0);
}

#[test]
fn a_file_holding_other_variables_besides_sentence_data_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let path = work.path().join("resultsZAA_NR.mat");
  let extra = double([1, 1], vec![1.0]);
  let bytes = write_mat(
    &[("sentenceData", &single_sentence()), ("extra", &extra)],
    WriteOptions::default(),
  )
  .unwrap();
  fs::write(&path, bytes).unwrap();

  let error = write_l2(&path, &work.path().join("l2"), &Cancel::new(), &mut |_| {}).unwrap_err();
  assert!(
    matches!(&error, IngestError::NotZuco { reason, .. } if reason.contains("extra")),
    "{error}"
  );
}

#[test]
fn digest_and_probe_stop_when_cancelled() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(
    digest(&L2File::open(&out).unwrap(), &cancel)
      .unwrap_err()
      .is_cancelled()
  );
  assert!(probe_with(&source, &cancel).unwrap_err().is_cancelled());
}

use rebuild::rebuild;

fn read_back(path: &Path) -> Value {
  MatFile::open(path)
    .unwrap()
    .find("sentenceData")
    .unwrap()
    .unwrap()
    .read()
    .unwrap()
}

#[test]
fn the_l2_tables_rebuild_exactly_the_value_the_reader_returns() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  assert_eq!(rebuild(&out), read_back(&source));
}

fn sentences() -> impl Strategy<Value = Value> {
  let names = vec!["content", "rawData", "word", "a", "bb"];
  (subsequence(names, 0..4).prop_shuffle(), 0_usize..4).prop_flat_map(|(fields, n)| {
    let fields: Vec<String> = fields.into_iter().map(String::from).collect();
    prop::collection::vec(strategies::value(), fields.len() * n).prop_map(move |values| {
      Value::Struct(Struct {
        dims: Dims::row(u32::try_from(n).unwrap()),
        fields: fields.clone(),
        values,
      })
    })
  })
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

  #[test]
  fn any_sentence_array_rebuilds_from_l2_exactly(value in sentences()) {
    let work = tempfile::tempdir().unwrap();
    let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
    let out = work.path().join("l2");
    parse_to(&out, &source);

    prop_assert_eq!(rebuild(&out), read_back(&source));
  }
}

#[test]
fn a_pinned_index_that_fails_verification_is_lost_not_absent_and_a_parse_heals_it() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  let artifact = store.get(&parsed.key).unwrap().unwrap();
  let path = artifact.path("corpus.json").unwrap();
  let mut permissions = fs::metadata(&path).unwrap().permissions();
  #[allow(
    clippy::permissions_set_readonly_false,
    reason = "the test corrupts a store file on purpose"
  )]
  permissions.set_readonly(false);
  fs::set_permissions(&path, permissions).unwrap();
  let mut text = fs::read(&path).unwrap();
  let last = text.len() - 2;
  text[last] ^= 1;
  fs::write(&path, text).unwrap();
  assert!(matches!(
    store.verify(&parsed.key, true),
    Err(StoreError::Corrupt { .. })
  ));

  assert!(matches!(pipeline::pinned_index(&store), Err(IngestError::LostIndex(key)) if key == parsed.key));

  let healed = pipeline::parse(&store, work.path(), &Options::default()).unwrap();
  assert_eq!(healed.key, parsed.key);
  assert_eq!(pipeline::pinned_index(&store).unwrap().unwrap().0, parsed.key);
}
