//! A corpus builds (parse and lowering) under a limit of 256 open files: each job holds a handful, never one per field or per sentence.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]
#![cfg(unix)]

use std::fs::{self, File};
use std::process::Command;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Cell, Char, Data, Dims, Numeric, Struct, Value};
use the_data::zuco1::ZUCO1;
use the_ingest::Options;
use the_store::{Cancel, Store};

const CHILD: &str = "THE_NOFILE_CHILD";
const LIMIT: usize = 256;
const FILES: usize = 16;
const NAME: &str = "a_corpus_parses_with_at_most_256_open_files";

fn sentences(seed: u32) -> Value {
  let fields: Vec<String> = ["content", "rawData", "word"].map(String::from).to_vec();
  let mut values = Vec::new();

  for s in 0..3_u32 {
    let offset = f32::from(u16::try_from(seed + s).unwrap());
    let raw: Vec<f32> = (0..105 * 6_u16).map(|i| f32::from(i) + offset / 2.0).collect();
    values.push(Value::Char(Char::from_text("a sentence")));
    values.push(Value::Numeric(Numeric::new([105, 6], Data::F32(raw.clone()))));

    values.push(Value::Struct(Struct {
      dims: Dims::row(1),
      fields: vec!["rawEEG".into()],
      values: vec![Value::Cell(Cell {
        dims: Dims::row(1),
        items: vec![Value::Numeric(Numeric::new([105, 2], Data::F32(raw[..210].to_vec())))],
      })],
    }));
  }

  Value::Struct(Struct {
    dims: Dims::row(3),
    fields,
    values,
  })
}

#[test]
fn a_corpus_parses_with_at_most_256_open_files() {
  if std::env::var_os(CHILD).is_none() {
    // Rerun this one test in a child whose descriptor limit is lowered by the shell, so no unsafe code is needed.
    let status = Command::new("sh")
      .arg("-c")
      .arg(format!("ulimit -n {LIMIT} && exec \"$0\" \"$@\""))
      .arg(std::env::current_exe().unwrap())
      .args(["--exact", NAME, "--test-threads", "1"])
      .env(CHILD, "1")
      .status()
      .unwrap();

    assert!(status.success(), "the child failed under the {LIMIT}-file limit");

    return;
  }

  // The limit is really in force: opening more files than it allows fails.
  let probe: Vec<std::io::Result<File>> = (0..=LIMIT).map(|_| File::open("/dev/null")).collect();
  assert!(probe.iter().any(Result::is_err), "the descriptor limit is not in force");

  drop(probe);

  let work = tempfile::tempdir().unwrap();

  for i in 0..FILES {
    let bytes = write_mat(
      &[("sentenceData", &sentences(u32::try_from(i).unwrap()))],
      WriteOptions::default(),
    )
    .unwrap();

    fs::write(work.path().join(format!("resultsZ{i:02}_NR.mat")), bytes).unwrap();
  }

  let store = Store::open(work.path().join("store")).unwrap();

  let options = Options {
    jobs: FILES,
    cancel: Cancel::new(),
  };

  let summary = the_ingest::build(&store, &ZUCO1, work.path(), &options).unwrap();

  assert_eq!((summary.parsed(), summary.lowered()), (FILES, FILES));
}
