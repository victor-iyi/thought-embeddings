//! The L2 writer, its digest, and the engine running the ZuCo adapter, on synthetic ZuCo-shaped files built with the
//! MAT test writer.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

mod rebuild;

#[path = "../../the-adapter/tests/strategies/mod.rs"]
mod strategies;

mod synthetic;

use synthetic::{
  Noise, SENTENCE, WORD, corpus_value, double, nan, rows_of, single, structure, text, write_corpus_file,
};

use proptest::prelude::*;
use proptest::sample::subsequence;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Dims, MatFile, Struct, Value};
use the_adapter::parity::{Digest, PatternDigest};
use the_data::zuco::layout::{self, ALIGNMENT_NONE, EEG_CHANNELS, NONE, segment};
use the_data::zuco::{L2File, SegmentKind, digest};
use the_data::zuco1::ZUCO1;
use the_ingest::{
  BuildSummary, IngestError, Options, ParityStatus, VerifySummary, pinned_source, probe, probe_with, verified_source,
};
use the_store::{Cancel, Determinism, Recipe, Store, StoreError};

const DATASET: &str = "zuco1";

fn write_l2(
  source: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<the_store::FileEntry>, the_data::zuco::FileReport), IngestError> {
  let file = fs::File::open(source).unwrap();
  the_data::zuco1::write_l2(file, source, dir, cancel, progress)
}

fn build(store: &Store, root: &Path) -> BuildSummary {
  the_ingest::build(store, &ZUCO1, root, &Options::default()).unwrap()
}

fn verify(store: &Store, references: &Path) -> Result<VerifySummary, IngestError> {
  the_ingest::verify(store, &ZUCO1, references, &Options::default())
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
        &[&tag("empty"), &dims_record(&the_data::zuco::EMPTY_DIMS)],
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

fn parse_to(dir: &Path, source: &Path) -> the_data::zuco::FileReport {
  let (_, report) = write_l2(source, dir, &Cancel::new(), &mut |_| {}).unwrap();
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
  assert_eq!((prefix[segment::PREFIX_START], prefix[segment::OWN_START]), (0, NONE));

  let own = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::Own as i64)
    .unwrap();

  assert_eq!(
    (
      own[segment::OWN_START],
      own[segment::OWN_ROWS],
      own[segment::PREFIX_START]
    ),
    (0, 4, NONE)
  );

  let placeholder = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::Other as i64)
    .unwrap();

  assert_eq!(placeholder[segment::ALIGNMENT], ALIGNMENT_NONE);
  assert_eq!(placeholder[segment::CELL], 1, "cell order is kept");

  // Own rows: the 4-row own segment; prefix rows: the prefix slice whole, its 2-row head and 3-row tail.
  assert_eq!(report.samples.eeg_own_rows, 4);
  assert_eq!(report.samples.eeg_prefix_rows, 5);
  assert_eq!(report.samples.segment_rows, 3 + 5 + 4 + 3 + 2 + 2);
  assert_eq!(report.sentences, 5);
  assert_eq!(report.sentences_with_raw, 4);
}

#[test]
fn the_last_sentence_finds_its_eeg_in_the_previous_buffer_and_a_sentence_shifted_twice_is_listed_once() {
  let mut noise = Noise(11);
  let buffers: Vec<Vec<f32>> = [6, 10, 5].iter().map(|&t| noise.rows(t, EEG_CHANNELS)).collect();

  let one_word = |content: &str, eeg: Vec<Vec<f32>>| {
    structure(
      &["content", "rawEEG"],
      vec![vec![
        text(content),
        synthetic::cell(eeg.into_iter().map(|rows| single(105, rows)).collect()),
      ]],
    )
  };

  let sentence = |content: &str, buffer: &[f32], words| vec![text(content), single(105, buffer.to_vec()), words];

  // Sentence 0: two fixations in sentence 1's buffer (+1); sentence 1: one in its own; sentence 2, the last: one in
  // sentence 1's buffer (-1), which only the finish step can place.
  let value = structure(
    &["content", "rawData", "word"],
    vec![
      sentence(
        "a",
        &buffers[0],
        one_word("a", vec![rows_of(&buffers[1], 0, 2), rows_of(&buffers[1], 3, 5)]),
      ),
      sentence("b", &buffers[1], one_word("b", vec![rows_of(&buffers[1], 5, 8)])),
      sentence("c", &buffers[2], one_word("c", vec![rows_of(&buffers[1], 6, 9)])),
    ],
  );

  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");

  let report = parse_to(&out, &source);

  let alignment = &report.segments.alignment;
  assert_eq!(alignment.get("+1"), Some(&2), "{alignment:?}");
  assert_eq!(alignment.get("0"), Some(&1), "{alignment:?}");
  assert_eq!(alignment.get("-1"), Some(&1), "{alignment:?}");

  let shifted = &report.segments.shifted_sentences;

  assert_eq!(
    shifted.get("+1"),
    Some(&vec![0]),
    "two segments, one sentence: {shifted:?}"
  );

  assert_eq!(shifted.get("-1"), Some(&vec![2]), "{shifted:?}");
  assert_eq!(report.samples.eeg_own_rows, 0, "every segment was found in a buffer");

  let l2 = L2File::open(&out).unwrap();

  let last = l2
    .segments()
    .unwrap()
    .iter()
    .find(|s| s[segment::SENTENCE] == 2)
    .copied()
    .unwrap();

  assert_eq!(last[segment::KIND], SegmentKind::Slice as i64);
  assert_eq!((last[segment::ALIGNMENT], last[segment::BUFFER]), (-1, 1));

  let buffer_start = i64::try_from(l2.sentences().unwrap()[1][layout::sentence::EEG_START]).unwrap();
  assert_eq!((last[segment::START], last[segment::ROWS_IN]), (buffer_start + 6, 3));
  assert_eq!(rebuild(&out), read_back(&source));
}

#[test]
fn empty_values_of_every_shape_and_class_digest_with_their_own_dims() {
  use the_adapter::mat::{Cell, Char, DataType};

  // Every empty but the zero-byte `[]` keeps its own dims in the digest; `1 x 0` alone would hide a wrong rule.
  let empties = vec![
    double([0, 3], vec![]),
    double([0, 0], vec![]),
    double([3, 0], vec![]),
    Value::Char(Char {
      dims: [0, 0].into(),
      storage: DataType::Utf8,
      units: vec![],
    }),
    Value::Cell(Cell {
      dims: [0, 2].into(),
      items: vec![],
    }),
    Value::Struct(Struct {
      dims: [0, 1].into(),
      fields: vec!["inner".to_owned()],
      values: vec![],
    }),
    Value::Empty,
  ];

  let names: Vec<String> = (0..empties.len()).map(|i| format!("e{i}")).collect();
  let names: Vec<&str> = names.iter().map(String::as_str).collect();
  let value = structure(&names, vec![empties]);
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let ours = digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap();

  assert_eq!(ours, Oracle::digest(&value));

  // The spec bytes, written out once more for the 0 x 3 double: tag "empty", length-prefixed, then dims [0, 3].
  let mut spec = blake3::Hasher::new();
  spec.update(&5_u64.to_le_bytes());
  spec.update(b"empty");

  for word in [2_u64, 0, 3] {
    spec.update(&word.to_le_bytes());
  }

  assert_eq!(ours["sentenceData.e0"].blake3, spec.finalize().to_hex().to_string());

  assert_ne!(
    ours["sentenceData.e0"], ours["sentenceData.e1"],
    "a 0 x 3 and a 0 x 0 double differ"
  );

  assert_eq!(rebuild(&out), read_back(&source));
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
fn a_second_build_is_all_hits_and_keeps_the_same_indexes() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();

  let first = build(&store, work.path());
  let second = build(&store, work.path());

  assert_eq!((first.parsed(), first.lowered()), (2, 2));
  assert!(second.nothing_done());
  assert_eq!((first.source_key, first.key), (second.source_key, second.key));
  assert_eq!(second.source.units.len(), 2);
  assert!(second.source.units.iter().all(|u| u.parity == ParityStatus::Unchecked));
  assert_eq!(second.source.units[1].summary["sentences"], 1);

  // The first build hashed each source in the pass that parsed it; the store now knows both without reading them.
  for unit in &second.source.units {
    let path = work.path().join(&unit.sources[0].path);
    assert_eq!(store.cached_fingerprint(&path).unwrap(), Some(unit.sources[0].blake3));

    assert_eq!(
      unit.sources[0].blake3,
      the_store::Key::from(blake3::hash(&fs::read(&path).unwrap()))
    );
  }
}

#[test]
fn a_parsed_but_unchecked_corpus_is_pinned_unverified_and_the_gate_refuses_it() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();

  let parsed = build(&store, work.path());

  assert!(!parsed.source.verified && !parsed.index.verified);

  let (_, pinned) = pinned_source(&store, DATASET).unwrap().unwrap();
  assert!(!pinned.verified, "status and resume still see the pinned index");

  match pinned.require_verified() {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(unchecked, ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]);
      assert_eq!(failed, [] as [String; 0]);
    }
    other => panic!("expected Unverified, got {other:?}"),
  }

  assert!(matches!(
    verified_source(&store, DATASET),
    Err(IngestError::Unverified { .. })
  ));
}

fn write_reference(references: &Path, stem: &str, digest: &Digest) {
  fs::write(
    references.join(format!("{stem}.json")),
    the_adapter::parity::to_json(digest).unwrap(),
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
  build(&store, work.path());

  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));

  let partial = verify(&store, &references).unwrap();
  assert!(!partial.source.verified, "one file has no reference");
  assert_eq!(partial.missing(), ["resultsZAB_SR.mat"]);
  assert_eq!((partial.checked(), partial.failed()), (1, 0));

  write_reference(&references, "resultsZAB_SR", &Oracle::digest(&single_sentence()));

  let full = verify(&store, &references).unwrap();
  assert!(full.source.verified);

  full.source.require_verified().unwrap();

  let (key, _) = verified_source(&store, DATASET).unwrap();
  assert_eq!(key, full.source_key);

  // The dataset index is republished with the verification.
  let (_, dataset) = the_ingest::pinned_dataset(&store, DATASET).unwrap().unwrap();
  assert!(dataset.index().verified);

  assert_eq!(
    Some(the_ingest::pinned_dataset(&store, DATASET).unwrap().unwrap().0),
    full.dataset
  );
}

#[test]
fn verify_refuses_a_missing_or_empty_reference_directory() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = build(&store, work.path());

  let typo = work.path().join("no-such-dir");
  assert!(matches!(verify(&store, &typo), Err(IngestError::NoReferences { .. })));

  let empty = work.path().join("empty");
  fs::create_dir(&empty).unwrap();
  fs::write(empty.join("resultsZZZ_NR.json"), "{}").unwrap();

  assert!(matches!(verify(&store, &empty), Err(IngestError::NoReferences { .. })));

  assert_eq!(
    pinned_source(&store, DATASET).unwrap().unwrap().0,
    parsed.source_key,
    "a refused verify changes nothing"
  );
}

#[test]
fn a_reference_computed_from_another_source_is_refused() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let parsed = build(&store, work.path());
  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();
  write_reference(&references, "resultsZAA_NR", &Oracle::digest(&corpus_value()));

  let sidecar = references.join("resultsZAA_NR.source.json");

  fs::write(&sidecar, format!("{{\"source_blake3\": \"{}\"}}", "0".repeat(64))).unwrap();

  assert!(matches!(
    verify(&store, &references),
    Err(IngestError::StaleReference { .. })
  ));

  let source = parsed.source.units[0].sources[0].blake3;

  fs::write(
    &sidecar,
    format!("{{\"source_blake3\": \"{source}\", \"scipy\": \"1.18.1\"}}"),
  )
  .unwrap();

  let summary = verify(&store, &references).unwrap();
  assert!(matches!(summary.source.units[0].parity, ParityStatus::Pass { .. }));
}

#[test]
fn verify_passes_on_a_true_reference_and_fails_on_a_wrong_one() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  build(&store, work.path());

  let references = work.path().join("references");
  fs::create_dir(&references).unwrap();

  let mut truth = Oracle::digest(&corpus_value());

  fs::write(
    references.join("resultsZAA_NR.json"),
    the_adapter::parity::to_json(&truth).unwrap(),
  )
  .unwrap();

  let summary = verify(&store, &references).unwrap();
  assert!(matches!(summary.source.units[0].parity, ParityStatus::Pass { .. }));

  assert_eq!(
    summary.source.units[1].parity,
    ParityStatus::Unchecked,
    "no reference for this one"
  );

  assert!(!summary.source.verified);

  // A build after verify carries the parity forward: same index, nothing redone.
  let again = build(&store, work.path());
  assert_eq!(again.source_key, summary.source_key);
  assert!(again.nothing_done() || again.outcome == the_store::Outcome::Hit);

  truth.get_mut("sentenceData.content").unwrap().count += 1;

  fs::write(
    references.join("resultsZAA_NR.json"),
    the_adapter::parity::to_json(&truth).unwrap(),
  )
  .unwrap();

  let failed = verify(&store, &references).unwrap();

  assert!(matches!(
    failed.source.units[0].parity,
    ParityStatus::Fail { mismatched: 1, .. }
  ));

  assert_eq!(failed.failed(), 1);

  assert!(matches!(
    failed.source.require_verified(),
    Err(IngestError::Unverified { failed, .. }) if failed == ["resultsZAA_NR.mat"]
  ));
}

#[test]
fn a_parse_cancelled_mid_file_publishes_nothing_and_leaves_no_staging() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  let recipe = Recipe::new("test.l2", the_store::producer!("test/l2", 1));

  let result = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut after_first = |_| cancel.cancel();

    match write_l2(&source, dir, &cancel, &mut after_first) {
      Ok((entries, _)) => Ok(entries),
      Err(IngestError::Cancelled) => Err(Box::new(StoreError::Cancelled)),
      Err(error) => Err(Box::new(error)),
    }
  });

  assert!(matches!(result, Err(StoreError::Cancelled)));
  assert!(!store.contains(&recipe.key()));
  assert_eq!(fs::read_dir(work.path().join("store/tmp")).unwrap().count(), 0);
}

#[test]
fn a_cancelled_build_publishes_no_index_and_a_rerun_does_only_the_unfinished_units() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = the_ingest::build(&store, &ZUCO1, work.path(), &Options { jobs: 1, cancel });
  assert!(matches!(stopped, Err(IngestError::Cancelled)));
  assert!(pinned_source(&store, DATASET).unwrap().is_none());

  // One file finished before an interruption (built alone): the rerun parses and lowers only the other.
  let aside = work.path().join("aside.mat");
  fs::rename(work.path().join("resultsZAB_SR.mat"), &aside).unwrap();
  build(&store, work.path());
  fs::rename(&aside, work.path().join("resultsZAB_SR.mat")).unwrap();

  let resumed = build(&store, work.path());
  assert_eq!((resumed.parsed(), resumed.lowered()), (1, 1));
  assert_eq!(resumed.units.len(), 2);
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
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("extra")),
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
  let parsed = build(&store, work.path());
  let artifact = store.get(&parsed.source_key).unwrap().unwrap();
  let path = artifact.path("source.json").unwrap();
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
    store.verify(&parsed.source_key, true),
    Err(StoreError::Corrupt { .. })
  ));

  assert!(matches!(pinned_source(&store, DATASET), Err(IngestError::LostIndex(key)) if key == parsed.source_key));

  let healed = build(&store, work.path());
  assert_eq!(healed.source_key, parsed.source_key);
  assert_eq!(pinned_source(&store, DATASET).unwrap().unwrap().0, parsed.source_key);
}

/// [`corpus_value`] with three more sentence fields: a `105 x 1` double (bulk, identical in every sentence, so it
/// dedups), a 4-character label and a `1 x 4` uint16 holding the label's code units (same bytes, other frame).
fn corpus_with_bulk_values() -> Value {
  let Value::Struct(sentences) = corpus_value() else {
    unreachable!("the corpus is a struct array")
  };

  let fields = sentences.fields.len();
  let mut values = Vec::new();

  for element in sentences.values.chunks(fields) {
    values.extend(element.iter().cloned());
    values.push(double([105, 1], (0..105).map(f64::from).collect()));
    values.push(text("abcd"));

    values.push(Value::Numeric(the_adapter::mat::Numeric::new(
      [1, 4],
      the_adapter::mat::Data::U16("abcd".encode_utf16().collect()),
    )));
  }

  let mut names = sentences.fields.clone();
  names.extend(["mean_t1", "label", "codes"].map(str::to_owned));

  Value::Struct(Struct {
    dims: sentences.dims,
    fields: names,
    values,
  })
}

/// Every row of `fields/blocks.npy`: offset, bytes, frame.
fn block_rows(dir: &Path) -> Vec<[u64; layout::block::WIDTH]> {
  let npy = the_store::Npy::open(dir.join(layout::FIELDS_BLOCKS)).unwrap();
  assert_eq!(npy.shape(), [npy.shape()[0], layout::block::WIDTH as u64]);

  npy.as_slice::<u64>().unwrap().as_chunks().0.to_vec()
}

#[test]
fn char_and_one_element_values_sit_in_the_small_frame_and_every_other_block_in_the_bulk_frame() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let l2 = L2File::open(&out).unwrap();
  let blocks = block_rows(&out);

  let mut used = [0; 2];

  for (row, kinds) in l2.nodes().unwrap().iter().zip(l2.kinds().unwrap()) {
    if layout::Source::from_code(kinds[layout::kind::SOURCE]) != Some(layout::Source::Block) {
      continue;
    }

    let numel = l2.dims_of(row).unwrap().iter().map(|&d| d as usize).product();
    let char = kinds[layout::kind::CLASS] == the_adapter::mat::ArrayClass::Char.code();
    let frame = layout::Frame::of(char, numel);
    let id = row[layout::node::REF] as usize;

    assert_eq!(blocks[id][layout::block::FRAME], frame as u64, "row {row:?}");

    used[frame as usize] += 1;
  }

  assert!(used.iter().all(|&n| n > 0), "both frames hold values: {used:?}");

  // Each frame is its blocks back to back, in id order, with no bytes repeated inside it.
  for frame in layout::Frame::ALL {
    let mut end = 0;
    let mut seen = std::collections::HashSet::new();

    for (id, block) in blocks
      .iter()
      .enumerate()
      .filter(|(_, b)| b[layout::block::FRAME] == frame as u64)
    {
      assert_eq!(block[layout::block::OFFSET], end, "block {id} of {frame:?}");

      end += block[layout::block::BYTES];

      assert!(
        seen.insert(l2.block(u32::try_from(id).unwrap()).unwrap().to_vec()),
        "block {id} repeats bytes"
      );
    }
  }

  // The same eight bytes as a char label and as a uint16 vector are two blocks, one per frame.
  let paths = l2.patterns();

  let reference = |pattern: &str| {
    let path = paths.iter().position(|p| p == pattern).unwrap();

    let row = l2
      .nodes()
      .unwrap()
      .iter()
      .find(|r| r[layout::node::PATH] as usize == path)
      .unwrap();

    row[layout::node::REF]
  };

  let (label, codes) = (reference("sentenceData.label"), reference("sentenceData.codes"));
  assert_ne!(label, codes);
  assert_eq!(l2.block(label).unwrap(), l2.block(codes).unwrap());

  let report = L2File::report(&out).unwrap();

  assert_eq!(
    report.blocks.unique_bytes,
    blocks.iter().map(|b| b[layout::block::BYTES]).sum::<u64>()
  );

  assert!(report.blocks.small_unique_bytes > 0 && report.blocks.small_unique_bytes < report.blocks.unique_bytes);
}

#[test]
fn the_lowering_inflates_the_small_frame_alone_and_the_digest_both() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let unit = the_adapter::Unit {
    name: "resultsZAA_NR.mat".to_owned(),
    subject: "ZAA".to_owned(),
    session: None,
    task: Some("NR".to_owned()),
    files: vec!["resultsZAA_NR.mat".to_owned()],
    bytes: 0,
  };

  let l2 = L2File::open(&out).unwrap();
  assert!(!l2.is_inflated(layout::Frame::Small) && !l2.is_inflated(layout::Frame::Bulk));

  let (meta, _) = the_data::zuco::lower_file(
    &the_data::zuco1::ZUCO1,
    &l2,
    &unit,
    &[],
    &work.path().join("ir"),
    &Cancel::new(),
  )
  .unwrap();

  assert!(meta.counts.events.values().sum::<u64>() > 0);

  assert!(
    l2.is_inflated(layout::Frame::Small),
    "texts and measures come from the small frame"
  );

  assert!(!l2.is_inflated(layout::Frame::Bulk), "the lowering reads no bulk value");

  digest(&l2, &Cancel::new()).unwrap();
  assert!(l2.is_inflated(layout::Frame::Bulk), "the digest reads every value");
}

#[test]
fn a_frame_longer_than_its_blocks_fails_its_own_blocks_only() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let blocks = block_rows(&out);

  let first = |frame: layout::Frame| {
    let id = blocks
      .iter()
      .position(|b| b[layout::block::FRAME] == frame as u64)
      .unwrap();

    u32::try_from(id).unwrap()
  };

  let small = l2_small_bytes(&out, &blocks);
  fs::remove_file(out.join(layout::FIELDS_SMALL)).unwrap();

  let mut writer = the_store::BlobWriter::create(&out, layout::FIELDS_SMALL).unwrap();
  std::io::Write::write_all(&mut writer, &small).unwrap();
  std::io::Write::write_all(&mut writer, b"extra").unwrap();
  writer.finish().unwrap();

  let l2 = L2File::open(&out).unwrap();
  let error = l2.block(first(layout::Frame::Small)).unwrap_err();

  assert!(
    matches!(&error, IngestError::Layout { reason, .. } if reason.contains("holds more than")),
    "{error}"
  );

  assert!(l2.block(first(layout::Frame::Bulk)).is_ok(), "the bulk frame is intact");
}

/// The small frame's decompressed bytes, read through a fresh [`L2File`].
fn l2_small_bytes(dir: &Path, blocks: &[[u64; layout::block::WIDTH]]) -> Vec<u8> {
  let l2 = L2File::open(dir).unwrap();
  let mut bytes = Vec::new();

  for (id, _) in blocks
    .iter()
    .enumerate()
    .filter(|(_, b)| b[layout::block::FRAME] == layout::Frame::Small as u64)
  {
    bytes.extend_from_slice(l2.block(u32::try_from(id).unwrap()).unwrap());
  }

  bytes
}

#[test]
fn values_split_across_both_frames_rebuild_and_digest_exactly() {
  let work = tempfile::tempdir().unwrap();
  let value = corpus_with_bulk_values();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  assert_eq!(rebuild(&out), read_back(&source));

  assert_eq!(
    digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap(),
    Oracle::digest(&value)
  );
}

#[test]
fn a_one_element_value_of_every_numeric_class_reads_back_as_its_scalar_and_nothing_else_does() {
  use the_adapter::mat::{Data, DataType, Logical, Numeric};

  let numeric = |data: Data| Value::Numeric(Numeric::new([1, 1], data));

  let cases: Vec<(&str, Value, Option<f64>)> = vec![
    ("f64", numeric(Data::F64(vec![-2.5])), Some(-2.5)),
    ("f32", numeric(Data::F32(vec![0.25])), Some(0.25)),
    ("i8", numeric(Data::I8(vec![-128])), Some(-128.0)),
    ("u8", numeric(Data::U8(vec![255])), Some(255.0)),
    ("i16", numeric(Data::I16(vec![-300])), Some(-300.0)),
    ("u16", numeric(Data::U16(vec![65_535])), Some(65_535.0)),
    ("i32", numeric(Data::I32(vec![-70_000])), Some(-70_000.0)),
    ("u32", numeric(Data::U32(vec![4_000_000_000])), Some(4e9)),
    ("i64", numeric(Data::I64(vec![-(1 << 40)])), Some(-(2f64.powi(40)))),
    ("u64", numeric(Data::U64(vec![1 << 50])), Some(2f64.powi(50))),
    (
      "flag",
      Value::Logical(Logical {
        dims: [1, 1].into(),
        storage: DataType::UInt8,
        data: vec![true],
      }),
      Some(1.0),
    ),
    ("pair", double([1, 2], vec![1.0, 2.0]), None),
    ("none", double([1, 0], vec![]), None),
    ("word", text("x"), None),
    (
      "complex",
      Value::Numeric(Numeric {
        imag: Some((DataType::Double, Data::F64(vec![1.0]))),
        ..Numeric::new([1, 1], Data::F64(vec![3.0]))
      }),
      None,
    ),
  ];

  let names: Vec<&str> = cases.iter().map(|(name, ..)| *name).collect();
  let value = structure(&names, vec![cases.iter().map(|(_, v, _)| v.clone()).collect()]);
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let l2 = L2File::open(&out).unwrap();

  let nodes = l2.nodes().unwrap();
  let kinds = l2.kinds().unwrap();

  for (name, _, expected) in &cases {
    let path = l2
      .patterns()
      .iter()
      .position(|p| *p == format!("sentenceData.{name}"))
      .unwrap();

    let row = nodes
      .iter()
      .position(|r| r[layout::node::PATH] as usize == path)
      .unwrap();

    let scalar = l2.scalar(&nodes[row], kinds[row]).unwrap();
    assert_eq!(scalar.map(f64::to_bits), expected.map(f64::to_bits), "{name}");

    let is_text = *name == "word";
    assert_eq!(l2.text(&nodes[row], kinds[row]).unwrap().is_some(), is_text, "{name}");
  }

  assert!(
    !l2.is_inflated(layout::Frame::Bulk),
    "scalars and text never touch the bulk frame"
  );
}

#[test]
fn a_blocks_table_of_another_width_is_refused_not_misread() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let old: Vec<u64> = block_rows(&out).iter().flat_map(|b| [b[0], b[1]]).collect();
  fs::remove_file(out.join(layout::FIELDS_BLOCKS)).unwrap();
  the_store::NpyWriter::write_array(&out, layout::FIELDS_BLOCKS, &[old.len() as u64 / 2, 2], &old).unwrap();

  let l2 = L2File::open(&out).unwrap();
  let error = l2.block(0).unwrap_err();

  assert!(
    matches!(&error, IngestError::Layout { reason, .. } if reason.contains("expected (n, 3)")),
    "{error}"
  );
}

#[test]
fn complex_and_logical_values_rebuild_and_digest_as_the_specification_says() {
  use the_adapter::mat::{Data, DataType, Numeric};

  let complex = |dims: [u32; 2], re: Vec<f64>, im: Vec<f64>| {
    Value::Numeric(Numeric {
      imag: Some((DataType::Double, Data::F64(im))),
      ..Numeric::new(dims, Data::F64(re))
    })
  };

  // A scalar (small frame), a vector (bulk frame) and a vector whose imaginary part equals its real part (one block),
  // then a logical vector, which digests one byte per element.
  let value = structure(
    &["z", "zs", "same", "flags"],
    vec![vec![
      complex([1, 1], vec![1.0], vec![-1.0]),
      complex([1, 3], vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]),
      complex([1, 2], vec![7.0, 8.0], vec![7.0, 8.0]),
      Value::Logical(the_adapter::mat::Logical {
        dims: [1, 3].into(),
        storage: DataType::UInt8,
        data: vec![true, false, true],
      }),
    ]],
  );

  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  let report = parse_to(&out, &source);

  assert_eq!(
    report.blocks.values, 7,
    "a real and an imaginary block per complex value, one for the logical"
  );

  assert_eq!(report.blocks.unique, 6, "identical parts of one frame share a block");
  assert_eq!(rebuild(&out), read_back(&source));

  assert_eq!(
    digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap(),
    Oracle::digest(&value)
  );
}
