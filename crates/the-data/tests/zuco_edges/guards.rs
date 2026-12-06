//! The adapter's own guards: discovery, the shape of a unit, the parity comparison's input, and which matrices the
//! parse admits as samples.

use std::fs;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Numeric, Value};
use the_adapter::{Adapter, IngestError, Job, Lowering, Native};
use the_data::zuco::L2File;
use the_data::zuco::layout::sentence;
use the_data::zuco1::ZUCO1;
use the_store::Cancel;

use crate::synthetic::{self, corpus_value, double, single, structure, text, write_corpus_file};
use crate::{parsed, unit, word_sentence};

#[test]
fn discovery_reads_the_matlab_files_folder_when_there_is_one_and_skips_everything_else() {
  let work = tempfile::tempdir().unwrap();
  let flat = work.path().join("flat");
  fs::create_dir_all(flat.join("resultsZZZ_NR.mat")).unwrap();
  fs::write(flat.join("resultsZAB_NR.mat"), b"12345").unwrap();
  fs::write(flat.join("notes.txt"), b"").unwrap();

  let units = ZUCO1.discover(&flat).unwrap();

  assert_eq!(units.len(), 1, "a folder named like a results file is not one");

  assert_eq!(
    (units[0].files.as_slice(), units[0].bytes),
    (&["resultsZAB_NR.mat".to_owned()][..], 5)
  );

  assert_eq!(
    (units[0].subject.as_str(), units[0].task.as_deref()),
    ("ZAB", Some("NR"))
  );

  let nested = work.path().join("nested");
  fs::create_dir_all(nested.join(the_data::zuco::MATLAB_FILES)).unwrap();
  fs::write(nested.join("Matlab files/resultsZJS_TSR.mat"), b"1").unwrap();
  fs::write(nested.join("resultsZAB_SR.mat"), b"ignored: the nested folder wins").unwrap();

  let units = ZUCO1.discover(&nested).unwrap();

  let files: Vec<&str> = units.iter().flat_map(|u| u.files.iter().map(String::as_str)).collect();
  assert_eq!(files, ["Matlab files/resultsZJS_TSR.mat"]);

  assert!(matches!(
    ZUCO1.discover(&work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));
}

#[test]
fn the_adapter_refuses_a_unit_it_cannot_parse_or_lower() {
  let work = tempfile::tempdir().unwrap();
  let cancel = Cancel::new();
  let progress = |_: u64| {};
  let job = Job::new(&cancel, &progress);

  let error = Native::parse(&ZUCO1, &unit(), &mut [], work.path(), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("has 0 source files")),
    "{error}"
  );

  let store = the_store::Store::open(work.path().join("store")).unwrap();
  let value = corpus_value();

  for name in ["resultsZAA_NR.mat", "resultsZAB_NR.mat"] {
    write_corpus_file(work.path(), name, &value);
  }

  let mut two = ["resultsZAA_NR.mat", "resultsZAB_NR.mat"]
    .map(|name| the_adapter::Source::open(&store, work.path(), name, true).unwrap());

  let error = Native::parse(&ZUCO1, &unit(), &mut two, &work.path().join("l2"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("has 2 source files")),
    "{error}"
  );

  let input = Lowering {
    unit: &unit(),
    native: None,
  };

  let error = ZUCO1.lower(&input, &mut [], work.path(), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("L2 artifact")),
    "{error}"
  );

  let empty = write_mat(&[], WriteOptions::default()).unwrap();

  let source = std::io::Cursor::new(empty);
  let error = the_data::zuco1::write_l2(source, "x.mat".as_ref(), work.path(), &cancel, &mut |_| {}).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("no variable")),
    "{error}"
  );
}

#[test]
fn parsing_a_file_by_path_uses_the_corpus_own_reader_and_names_what_it_cannot_read() {
  let work = tempfile::tempdir().unwrap();
  let value = corpus_value();

  for corpus in crate::CORPORA {
    let dir = work.path().join(corpus.dataset.as_str());
    fs::create_dir_all(&dir).unwrap();

    let source = synthetic::write_file_of(corpus, &dir, "resultsZAA_NR.mat", &value);
    let report = corpus.parse_file(&source, &dir.join("l2")).unwrap();

    assert_eq!(
      (report.sentences, report.sentences_with_raw),
      (5, 4),
      "{}",
      corpus.dataset
    );

    assert_eq!(
      L2File::open(dir.join("l2")).unwrap().precision(),
      corpus.precision,
      "{}",
      corpus.dataset
    );

    // The summary the source index keeps is the report's own counts, read without its per-field census.
    let summary: the_data::zuco::Summary =
      serde_json::from_slice(&fs::read(dir.join("l2").join(the_data::zuco::layout::REPORT)).unwrap()).unwrap();

    assert_eq!(
      (
        summary.sentences,
        summary.words,
        summary.values,
        summary.samples,
        &summary.segments
      ),
      (
        report.sentences,
        report.words,
        report.values,
        report.samples,
        &report.segments
      ),
      "{}",
      corpus.dataset
    );

    assert!(matches!(
      corpus.parse_file(&dir.join("absent.mat"), &dir.join("none")),
      Err(IngestError::Io { .. })
    ));
  }

  // Each reader refuses the other corpus's format.
  let v5 = work.path().join("zuco1").join("resultsZAA_NR.mat");
  let v73 = work.path().join("zuco2").join("resultsZAA_NR.mat");

  assert!(matches!(
    the_data::zuco2::ZUCO2.parse_file(&v5, &work.path().join("x")),
    Err(IngestError::Mat73(_))
  ));

  assert!(matches!(
    ZUCO1.parse_file(&v73, &work.path().join("y")),
    Err(IngestError::Mat(_))
  ));
}

#[test]
fn the_parity_comparison_reports_both_sides_and_refuses_what_is_not_a_digest() {
  let parity = Native::parity(&ZUCO1).unwrap();
  let (zero, one) = ("0".repeat(64), "1".repeat(64));
  let ours = format!(r#"{{"a": {{"blake3": "{zero}", "count": 1}}, "b": {{"blake3": "{one}", "count": 2}}}}"#);
  let theirs = format!(r#"{{"a": {{"blake3": "{zero}", "count": 1}}, "b": {{"blake3": "{one}", "count": 3}}}}"#);
  let (ours, theirs) = (ours.as_bytes(), theirs.as_bytes());

  let same = parity.compare(ours, ours).unwrap();
  let differs = parity.compare(ours, theirs).unwrap();

  assert!(same.pass && same.mismatched == 0 && same.matched == 2);
  assert!(!differs.pass && differs.matched == 1 && differs.mismatched == 1);

  let report: the_adapter::parity::ParityReport = serde_json::from_slice(&differs.report).unwrap();
  assert_eq!(report.patterns["b"].agreement, the_adapter::parity::Agreement::Differs);
  assert_eq!(differs.report.last(), Some(&b'\n'));

  let nothing = parity.compare(b"{}", b"{}").unwrap();

  assert!(
    !nothing.pass && nothing.matched == 0 && nothing.mismatched == 0,
    "comparing two empty digests proves nothing, so it is no pass"
  );

  for (a, b) in [(&b"not json"[..], ours), (ours, &b"[1]"[..])] {
    assert!(matches!(parity.compare(a, b), Err(IngestError::Json { .. })));
  }
}

#[test]
fn a_numeric_value_never_lands_in_a_sample_file_unless_its_pattern_and_shape_say_so() {
  let work = tempfile::tempdir().unwrap();

  // A `rawData` of doubles and one of the wrong channel count: both stay generic values, and the sentence has no EEG.
  let sentences = vec![
    word_sentence("a", double([105, 2], vec![0.5; 210]), &["content"], vec![text("w")]),
    word_sentence("b", single(104, vec![0.5; 208]), &["content"], vec![text("w")]),
    word_sentence(
      "c",
      Value::Numeric(Numeric::new([105, 1], the_adapter::mat::Data::F32(vec![1.0; 105]))),
      &["content"],
      vec![text("w")],
    ),
  ];

  let dir = parsed(work.path(), &structure(&synthetic::SENTENCE, sentences));

  let l2 = L2File::open(&dir).unwrap();
  let has_raw: Vec<u64> = l2.sentences().iter().map(|r| r[sentence::HAS_RAW]).collect();

  assert_eq!(has_raw, [0, 0, 1]);
  assert_eq!(L2File::report(&dir).unwrap().samples.eeg_rows, 1);
}
