//! What one parse records and refuses: field counts, field sets, identical bytes on a second run, the probe's patterns,
//! a file holding other variables, and that a file is opened and read once.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use the_adapter::mat::ArrayClass;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_data::zuco::layout;
use the_ingest::{IngestError, probe};
use the_store::Cancel;

use crate::synthetic::{WORD, corpus_value, double, write_corpus_file};
use crate::{parse_to, single_sentence, write_l2};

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
    (variable.name.as_str(), variable.class, variable.dims.as_str()),
    ("sentenceData", Some(ArrayClass::Struct), "1x5")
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

  let cancel = Cancel::new();
  let job = the_adapter::Job::new(&cancel, &|_| {});
  let error = write_l2(&path, &work.path().join("l2"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("extra")),
    "{error}"
  );
}

#[test]
fn a_file_holding_sentence_data_twice_or_not_at_all_is_refused_with_what_it_holds() {
  let work = tempfile::tempdir().unwrap();
  let path = work.path().join("resultsZAA_NR.mat");
  let cancel = Cancel::new();
  let job = the_adapter::Job::new(&cancel, &|_| {});
  let sentence = single_sentence();

  // Twice under the one name L2 keeps: neither copy can be chosen for the caller.
  let twice = [("sentenceData", &sentence), ("sentenceData", &sentence)];
  fs::write(&path, write_mat(&twice, WriteOptions::default()).unwrap()).unwrap();

  let error = write_l2(&path, &work.path().join("twice"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("2 variables named")),
    "{error}"
  );

  // Another variable first: named, although the file's first variable is not the one wanted.
  let other_first = [("extra", &sentence), ("sentenceData", &sentence)];
  fs::write(&path, write_mat(&other_first, WriteOptions::default()).unwrap()).unwrap();

  let error = write_l2(&path, &work.path().join("other-first"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("extra")),
    "{error}"
  );

  // No variable at all.
  fs::write(&path, write_mat(&[], WriteOptions::default()).unwrap()).unwrap();

  let error = write_l2(&path, &work.path().join("none"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("no variable")),
    "{error}"
  );
}

/// A file that counts the bytes read from it, across seeks.
struct Counted<'a> {
  /// The file.
  file: fs::File,
  /// Every byte handed to a reader so far.
  taken: &'a AtomicU64,
}

impl Read for Counted<'_> {
  fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
    let read = self.file.read(buffer)?;
    self.taken.fetch_add(read as u64, Ordering::Relaxed);

    Ok(read)
  }
}

impl Seek for Counted<'_> {
  fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
    self.file.seek(to)
  }
}

#[test]
fn a_results_file_is_read_once_from_its_first_byte_to_its_last() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let len = fs::metadata(&source).unwrap().len();

  let cancel = Cancel::new();
  let job = the_adapter::Job::new(&cancel, &|_| {});

  for threads in [1, 4] {
    let taken = AtomicU64::new(0);

    let mut counted = Counted {
      file: fs::File::open(&source).unwrap(),
      taken: &taken,
    };

    let out = work.path().join(format!("l2-{threads}"));

    let written = crate::synthetic::on_pool(threads, || {
      (the_data::zuco1::ZUCO1.read)(&mut counted, the_data::zuco::ReadOrder::FileOrder, &source, &out, &job)
    })
    .unwrap();

    assert_eq!(written.report.sentences, 5);

    // Listing the file's variables first and then finding `sentenceData` would read its headers a second time.
    assert_eq!(
      taken.load(Ordering::Relaxed),
      len,
      "{threads} threads: every byte of the file was read exactly once"
    );
  }
}
