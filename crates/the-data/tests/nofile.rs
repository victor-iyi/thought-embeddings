//! A corpus builds (parse and lowering) under a limit of 256 open files: each job holds a handful, never one per field
//! or per sentence.

#![cfg(unix)]
#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::fs::{self, File};
use std::process::Command;

use the_adapter::mat::Value;
use the_data::zuco::testing::{cell, results_file, single, structure, text};
use the_data::zuco1::ZUCO1;
use the_ingest::Options;
use the_store::Store;

/// The environment variable that marks the child process, which runs under the limit.
const CHILD: &str = "THE_NOFILE_CHILD";

/// The open-file limit the child runs under.
const LIMIT: usize = 256;

/// Results files in the corpus, and jobs the build runs side by side.
const FILES: usize = 16;

/// The test's own name: the child runs this one test, by exact name.
const NAME: &str = "a_corpus_parses_with_at_most_256_open_files";

/// Three sentences, each with a six-row EEG buffer and one word whose fixation is the buffer's first two rows.
fn sentences(seed: u32) -> Value {
  let elements = (0..3_u32)
    .map(|s| {
      let offset = f32::from(u16::try_from(seed + s).unwrap());
      let raw: Vec<f32> = (0..105 * 6_u16).map(|i| f32::from(i) + offset / 2.0).collect();
      let fixation = single(105, raw[..210].to_vec());
      let word = structure(&["rawEEG"], vec![vec![cell(vec![fixation])]]);

      vec![text("a sentence"), single(105, raw), word]
    })
    .collect();

  structure(&["content", "rawData", "word"], elements)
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
    let bytes = results_file(&ZUCO1, &sentences(u32::try_from(i).unwrap())).unwrap();
    fs::write(work.path().join(format!("resultsZ{i:02}_NR.mat")), bytes).unwrap();
  }

  let store = Store::open(work.path().join("store")).unwrap();

  let options = Options::default().with_jobs(Some(FILES));

  let summary = the_ingest::build(&store, &ZUCO1, work.path(), &options).unwrap();

  assert_eq!((summary.parsed(), summary.lowered()), (FILES, FILES));
}
