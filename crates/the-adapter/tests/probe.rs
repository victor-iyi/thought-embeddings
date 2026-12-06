//! A probe records, for every path pattern of every variable, what a survey of the file needs to know.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use common::{double, layouts, text};
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ArrayClass, Cell, Data, Dims, NumericClass, PathStats, Struct, Value};
use the_adapter::{IngestError, Probe, VariableProbe, probe, probe_with};
use the_store::Cancel;

/// Two sentences: the second's words lack `rawEEG`, and one sample is NaN.
fn corpus() -> Value {
  let first_words = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["content".into(), "rawEEG".into()],
    values: vec![
      text("caf\u{e9}"),
      Value::Cell(Cell {
        dims: Dims::row(1),
        items: vec![double([2, 2], &[1.0, f64::NAN, 3.0, 4.0])],
      }),
      text("ok"),
      Value::Empty,
    ],
  });

  let second_words = Value::Struct(Struct {
    dims: Dims::row(1),
    fields: vec!["content".into()],
    values: vec![text("only")],
  });

  Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["content".into(), "word".into()],
    values: vec![text("first"), first_words, text("second"), second_words],
  })
}

/// Writes `variables` in layout `options` to `name` in `dir`; returns the file's path.
fn write(
  dir: &tempfile::TempDir,
  name: &str,
  variables: &[(&str, &Value)],
  options: WriteOptions,
) -> std::path::PathBuf {
  let path = dir.path().join(name);
  std::fs::write(&path, write_mat(variables, options).unwrap()).unwrap();

  path
}

/// The statistics of `pattern` in `variable`.
fn stats<'a>(variable: &'a VariableProbe, pattern: &str) -> &'a PathStats {
  variable
    .paths
    .iter()
    .find(|p| p.pattern == pattern)
    .unwrap_or_else(|| panic!("no pattern {pattern}"))
}

#[test]
fn a_probe_records_every_pattern_with_its_counts_in_every_layout() {
  let dir = tempfile::tempdir().unwrap();
  let scalar = double([1, 1], &[7.0]);

  for (i, options) in layouts().into_iter().enumerate() {
    let path = write(
      &dir,
      &format!("{i}.mat"),
      &[("sentenceData", &corpus()), ("version", &scalar)],
      options,
    );

    let Probe {
      header,
      bytes,
      variables,
    } = probe(&path).unwrap();

    assert!(header.starts_with("MATLAB 5.0 MAT-file"));
    assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
    assert_eq!(variables.len(), 2);

    let sentences = &variables[0];

    assert_eq!(
      (sentences.name.as_str(), sentences.class),
      ("sentenceData", Some(ArrayClass::Struct))
    );

    assert_eq!(sentences.dims, "1x2");
    assert_eq!(sentences.compressed, options.compress);

    let patterns: Vec<&str> = sentences.paths.iter().map(|p| p.pattern.as_str()).collect();

    assert_eq!(
      patterns,
      [
        "sentenceData",
        "sentenceData.content",
        "sentenceData.word",
        "sentenceData.word.content",
        "sentenceData.word.rawEEG",
        "sentenceData.word.rawEEG{}",
      ],
      "patterns are listed in first-seen order"
    );

    assert_eq!(
      sentences.field_sets,
      [vec!["content", "word"], vec!["content", "rawEEG"], vec!["content"]]
    );

    let content = stats(sentences, "sentenceData.word.content");
    assert_eq!((content.present, content.non_ascii), (3, 1));

    let raw = stats(sentences, "sentenceData.word.rawEEG");
    assert_eq!((raw.present, raw.empty, raw.missing), (1, 1, 1), "{options:?}");

    let samples = stats(sentences, "sentenceData.word.rawEEG{}");
    assert_eq!((samples.nan, samples.with_nan), (1, 1));
    assert_eq!(samples.dims[&2].min, [2, 2]);

    let version = &variables[1];

    assert_eq!(
      (version.name.as_str(), version.class, version.dims.as_str()),
      ("version", Some(ArrayClass::Numeric(NumericClass::Double)), "1x1")
    );

    assert_eq!(version.paths.len(), 1);
    assert_eq!(version.field_sets, Vec::<Vec<String>>::new());
  }
}

#[test]
fn a_probe_records_stored_bytes_that_tile_the_file() {
  let dir = tempfile::tempdir().unwrap();

  let options = WriteOptions {
    compress: false,
    ..WriteOptions::default()
  };

  let path = write(&dir, "plain.mat", &[("a", &corpus()), ("b", &text("bee"))], options);

  let probed = probe(&path).unwrap();

  // Each plain element is an 8-byte tag and its (8-byte aligned) stored bytes, after the 128-byte header.
  let total: u64 = probed
    .variables
    .iter()
    .map(|v| 8 + v.stored_bytes.next_multiple_of(8))
    .sum();

  assert_eq!(128 + total, probed.bytes);
}

#[test]
fn a_zero_byte_top_level_variable_is_probed_as_empty() {
  let dir = tempfile::tempdir().unwrap();

  let path = write(
    &dir,
    "empty.mat",
    &[("nothing", &Value::Empty)],
    WriteOptions::default(),
  );

  let variable = &probe(&path).unwrap().variables[0];

  assert_eq!(
    (variable.name.as_str(), variable.class, variable.dims.as_str()),
    ("", None, "0x0")
  );
  assert_eq!(
    serde_json::to_value(variable).unwrap()["class"],
    "empty",
    "JSON names a zero-byte `[]` `empty`"
  );

  assert_eq!(variable.paths[0].empty, 1);
}

#[test]
fn a_cancelled_probe_stops_with_a_cancellation() {
  let dir = tempfile::tempdir().unwrap();
  let path = write(&dir, "c.mat", &[("sentenceData", &corpus())], WriteOptions::default());
  let cancel = Cancel::new();
  cancel.cancel();

  let error = probe_with(&path, &cancel).unwrap_err();

  assert!(error.is_cancelled(), "{error}");
}

#[test]
fn a_cancelled_probe_stops_before_reading_variables_that_are_not_struct_arrays() {
  let dir = tempfile::tempdir().unwrap();

  let cell = Value::Cell(Cell {
    dims: Dims::row(1),
    items: vec![double([1, 2], &[1.0, 2.0])],
  });

  let path = write(
    &dir,
    "plain.mat",
    &[("samples", &double([2, 2], &[1.0, 2.0, 3.0, 4.0])), ("items", &cell)],
    WriteOptions::default(),
  );

  let cancel = Cancel::new();

  assert!(
    probe_with(&path, &cancel).is_ok(),
    "the same file probes when not cancelled"
  );

  cancel.cancel();

  let error = probe_with(&path, &cancel).unwrap_err();

  assert!(error.is_cancelled(), "{error}");
}

#[test]
fn a_cancelled_probe_reports_the_cancellation_before_any_error_in_the_data() {
  // The only element of the struct array is malformed; a probe that read it before polling would report that.
  let dir = tempfile::tempdir().unwrap();

  let bad = Value::Struct(Struct {
    dims: Dims::row(1),
    fields: vec!["x".into()],
    values: vec![Value::Numeric(the_adapter::mat::Numeric {
      dims: Dims::row(3),
      storage: the_adapter::mat::DataType::Double,
      real: Data::F64(vec![1.0]),
      imag: None,
    })],
  });

  let path = write(&dir, "bad.mat", &[("s", &bad)], WriteOptions::default());

  assert!(
    matches!(probe(&path), Err(IngestError::Mat(_))),
    "the element is malformed"
  );

  let cancel = Cancel::new();
  cancel.cancel();

  let error = probe_with(&path, &cancel).unwrap_err();

  assert!(error.is_cancelled(), "{error}");
}

#[test]
fn probing_a_file_that_is_not_mat_v5_is_a_mat_error() {
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("text.mat");
  std::fs::write(&path, "not a mat file").unwrap();

  assert!(matches!(
    probe(&path),
    Err(IngestError::Mat(the_adapter::mat::MatError::NotMat(_)))
  ));

  assert!(matches!(
    probe(dir.path().join("absent.mat")),
    Err(IngestError::Mat(the_adapter::mat::MatError::Open { .. }))
  ));
}

#[test]
fn a_probe_serialises_to_json_with_its_patterns() {
  let dir = tempfile::tempdir().unwrap();
  let path = write(&dir, "j.mat", &[("sentenceData", &corpus())], WriteOptions::default());

  let json = serde_json::to_value(probe(&path).unwrap()).unwrap();

  assert_eq!(json["variables"][0]["paths"][4]["pattern"], "sentenceData.word.rawEEG");
  assert_eq!(json["variables"][0]["paths"][4]["missing"], 1);
  assert_eq!(json["variables"][0]["paths"][5]["classes"]["double/miDOUBLE"], 1);
}
