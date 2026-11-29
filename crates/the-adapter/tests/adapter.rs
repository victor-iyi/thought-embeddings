//! The adapter contract: what a job reports, what an adapter gets by default, and how errors classify themselves.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use the_adapter::{Adapter, IngestError, Job, Lowering, Native, Source, Unit};
use the_ir::{Access, DatasetCard, DatasetId, Modality, Paradigm};
use the_store::{Cancel, Determinism, FileEntry, Producer, Recipe, Store, StoreError, producer};

#[test]
fn a_job_passes_every_progress_report_through_in_order() {
  let cancel = Cancel::new();
  let seen = Mutex::new(Vec::new());
  let progress = |bytes| seen.lock().unwrap_or_else(PoisonError::into_inner).push(bytes);
  let job = Job::new(&cancel, &progress);

  for bytes in [0, 10, 10, 4096, u64::MAX] {
    job.progress(bytes);
  }

  assert_eq!(
    *seen.lock().unwrap_or_else(PoisonError::into_inner),
    [0, 10, 10, 4096, u64::MAX]
  );
}

#[test]
fn a_job_fails_its_check_once_any_clone_of_its_flag_is_cancelled() {
  let cancel = Cancel::new();
  let elsewhere = cancel.clone();
  let progress = |_| {};
  let job = Job::new(&cancel, &progress);

  assert!(job.check().is_ok());
  assert!(!job.cancel().is_cancelled());

  elsewhere.cancel();

  let error = job.check().unwrap_err();
  assert!(matches!(error, IngestError::Cancelled), "{error}");
  assert!(error.is_cancelled());

  assert!(
    job.cancel().is_cancelled(),
    "the accessor hands back the run's own flag"
  );

  // The flag stays set: every later check fails too.
  assert!(job.check().is_err());
}

#[test]
fn a_store_cancellation_wrapped_in_an_ingest_error_still_counts_as_cancelled() {
  let cancel = Cancel::new();
  cancel.cancel();

  let wrapped: IngestError = cancel.check().unwrap_err().into();

  assert!(matches!(wrapped, IngestError::Store(StoreError::Cancelled)));
  assert!(wrapped.is_cancelled());

  for other in [
    IngestError::NotBuilt("x".into()),
    IngestError::io("p", std::io::ErrorKind::Interrupted.into()),
    IngestError::Files {
      total: 1,
      failures: vec![("u".into(), "cancelled".into())],
    },
  ] {
    assert!(!other.is_cancelled(), "{other}");
  }
}

#[test]
fn an_io_error_keeps_its_path_and_its_cause() {
  let error = IngestError::io(Path::new("dir").join("file.mat"), std::io::ErrorKind::NotFound.into());

  let IngestError::Io { path, source } = &error else {
    panic!("not an Io error: {error}");
  };

  assert_eq!(path, &PathBuf::from("dir").join("file.mat"));
  assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
  assert!(error.to_string().contains("file.mat"), "{error}");
}

#[test]
fn composite_errors_name_every_part_a_reader_needs() {
  let files = IngestError::Files {
    total: 3,
    failures: vec![("a.mat".into(), "truncated".into()), ("b.mat".into(), "corrupt".into())],
  };

  assert_eq!(
    files.to_string(),
    "2 of 3 units failed, and the others were published: a.mat: truncated; b.mat: corrupt"
  );

  let unchecked_only = IngestError::Unverified {
    unchecked: vec!["a".into(), "b".into()],
    failed: vec![],
  };

  assert_eq!(
    unchecked_only.to_string(),
    "the source is not verified: 2 unchecked, 0 failed parity; run `the ingest verify` first"
  );

  let with_failures = IngestError::Unverified {
    unchecked: vec![],
    failed: vec!["c".into(), "d".into()],
  };

  assert!(
    with_failures.to_string().contains("2 failed parity (c, d)"),
    "{with_failures}"
  );

  let incomplete = |missing: &[&str], failed: &[&str]| IngestError::ParityIncomplete {
    total: 5,
    missing: missing.iter().map(|&unit| unit.to_owned()).collect(),
    failed: failed.iter().map(|&unit| unit.to_owned()).collect(),
  };

  assert_eq!(
    incomplete(&["a", "b"], &[]).to_string(),
    "2 of 5 units have no reference digest: a, b"
  );

  assert_eq!(incomplete(&[], &["c"]).to_string(), "parity failed for c");

  assert_eq!(
    incomplete(&["a"], &["c", "d"]).to_string(),
    "1 of 5 units have no reference digest: a; parity failed for c, d",
    "both reasons in one message, so neither hides the other"
  );

  let no_workspace = IngestError::NoDefault {
    what: "data",
    var: "THE_DATA",
    tried: None,
  };

  assert!(
    no_workspace
      .to_string()
      .ends_with("res/ in a thought-embeddings workspace"),
    "{no_workspace}"
  );

  let workspace = IngestError::NoDefault {
    what: "data",
    var: "THE_DATA",
    tried: Some(PathBuf::from("res").join("data")),
  };

  assert!(
    workspace
      .to_string()
      .contains(&PathBuf::from("res").join("data").display().to_string())
  );

  let unknown = IngestError::UnknownDataset {
    dataset: "nope".into(),
    implemented: &["zuco1", "alice-eeg"],
  };

  assert_eq!(
    unknown.to_string(),
    "no adapter reads dataset \"nope\"; implemented: zuco1, alice-eeg"
  );
}

/// An adapter that implements only what the contract requires.
struct Minimal;

/// A native parse that implements only what the contract requires.
struct MinimalNative;

/// A dataset card holding only what the type requires.
fn card() -> DatasetCard {
  DatasetCard {
    id: DatasetId::from_static("minimal"),
    name: "Minimal".into(),
    version: "1".into(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".into()],
    citation: "none".into(),
    doi: None,
    license: "CC0".into(),
    access: Access::Open,
    url: "https://example.org".into(),
    preprocessing: vec![],
    adapter: "tests::Minimal".into(),
    adapter_version: 1,
  }
}

impl Native for MinimalNative {
  fn kind(&self) -> &'static str {
    "minimal.raw"
  }

  fn producer(&self) -> Producer {
    producer!("tests/minimal-native", 1)
  }

  fn parse(&self, _: &Unit, _: &mut [Source], _: &Path, job: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    job.check()?;
    Ok(Vec::new())
  }
}

impl Adapter for Minimal {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static("minimal") }
  }

  fn card(&self) -> DatasetCard {
    card()
  }

  fn expected(&self) -> &'static str {
    "*.raw"
  }

  fn discover(&self, _: &Path) -> Result<Vec<Unit>, IngestError> {
    Ok(Vec::new())
  }

  fn lowering(&self) -> Producer {
    producer!("tests/minimal", 1)
  }

  fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, job: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    job.check()?;
    Ok(Vec::new())
  }
}

#[test]
fn an_adapter_that_implements_only_the_required_methods_downloads_nothing_and_parses_nothing() {
  let adapter = Minimal;

  assert_eq!(adapter.remote(), None);

  assert_eq!(
    adapter.place("/task1/results.mat"),
    None,
    "no remote file is wanted by default"
  );

  assert!(adapter.descend("/any folder/"), "every folder is listed by default");
  assert!(adapter.native().is_none());
  assert_eq!(adapter.lowering_params(), serde_json::Value::Null);
  assert_eq!(adapter.card().adapter_version, 1);
}

#[test]
fn a_native_parse_that_implements_only_the_required_methods_has_no_params_groups_or_parity() {
  let native = MinimalNative;

  assert_eq!(native.params(), serde_json::Value::Null);
  assert!(native.groups().is_empty(), "the whole artifact is the lowering's input");
  assert!(native.parity().is_none());
}

/// A unit with no files, for driving the contract's required methods.
fn unit() -> Unit {
  Unit {
    name: "u".into(),
    subject: "s".into(),
    session: None,
    task: None,
    files: vec![],
    bytes: 0,
  }
}

#[test]
fn an_adapter_runs_through_trait_objects_and_a_cancelled_job_stops_its_parse_and_lowering() {
  let adapter: &dyn Adapter = &Minimal;
  let native: &dyn Native = &MinimalNative;
  let dir = tempfile::tempdir().unwrap();
  let unit = unit();

  let lowering = Lowering {
    unit: &unit,
    native: None,
  };

  let live = Cancel::new();
  let cancelled = Cancel::new();
  cancelled.cancel();

  let progress = |_| {};

  assert_eq!(adapter.discover(dir.path()).unwrap(), Vec::<Unit>::new());

  let job = Job::new(&live, &progress);

  assert_eq!(
    native.parse(&unit, &mut [], dir.path(), &job).unwrap(),
    Vec::<FileEntry>::new()
  );

  assert_eq!(
    adapter.lower(&lowering, &mut [], dir.path(), &job).unwrap(),
    Vec::<FileEntry>::new()
  );

  let job = Job::new(&cancelled, &progress);
  let parse = native.parse(&unit, &mut [], dir.path(), &job).unwrap_err();
  let lower = adapter.lower(&lowering, &mut [], dir.path(), &job).unwrap_err();

  for error in [parse, lower] {
    assert!(matches!(error, IngestError::Cancelled), "{error}");
    assert!(error.is_cancelled());
  }
}

#[test]
fn a_native_parse_summarises_any_artifact_as_null_by_default() {
  let root = tempfile::tempdir().unwrap();
  let store = Store::open(root.path()).unwrap();
  let recipe = Recipe::new("minimal.raw", MinimalNative.producer());

  let (artifact, _) = store
    .get_or_create(&recipe, Determinism::Exact, |dir| {
      std::fs::write(dir.join("unit.raw"), b"bytes")?;
      Ok(())
    })
    .unwrap();

  assert_eq!(MinimalNative.summary(&artifact).unwrap(), serde_json::Value::Null);
}
