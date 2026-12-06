//! Unit tests of the loop that drives the writer, of the job a caller's cancel flag and progress callback become,
//! and of what a finished parse hands back.

use std::sync::Arc;

use the_adapter::IngestError;
use the_adapter::mat::{Char, StructElement, Value};
use the_adapter::samples::Precision;
use the_store::{Cancel, Key};

use super::{L2Writer, with_job};
use crate::support::TestResult;
use crate::zuco::layout::{self, VARIABLE};

#[test]
fn a_callers_exclusive_callback_gets_every_report_of_the_job_in_order_and_the_job_polls_its_flag() {
  let cancel = Cancel::new();
  let mut seen = Vec::new();

  // Reports made from other threads, one at a time, as a parse that writes on a pool makes them.
  let polled = with_job(&cancel, &mut |bytes| seen.push(bytes), |job| {
    for bytes in [10, 20, 30] {
      std::thread::scope(|scope| {
        scope.spawn(|| job.progress(bytes));
      });
    }

    let before = job.check().is_ok();
    cancel.cancel();

    (before, job.check())
  });

  assert_eq!(seen, [10, 20, 30]);
  assert!(polled.0, "an unfired flag lets the parse go on");
  assert!(matches!(polled.1, Err(IngestError::Cancelled)), "{:?}", polled.1);
}

#[test]
fn a_finished_parse_returns_an_entry_for_every_file_it_wrote_hashed_as_the_file_is() -> TestResult {
  let work = tempfile::tempdir()?;
  let writer = L2Writer::create(work.path(), VARIABLE, &[1, 0].into(), &[], Precision::Single)?;
  let written = writer.finish()?;

  let mut on_disk: Vec<the_store::FileEntry> = Vec::new();

  for group in ["", "samples", "index", "fields"] {
    for entry in std::fs::read_dir(work.path().join(group))? {
      let path = entry?.path();

      if path.is_file() {
        let bytes = std::fs::read(&path)?;
        let relative = path.strip_prefix(work.path())?.to_string_lossy().replace('\\', "/");

        on_disk.push(the_store::FileEntry {
          path: relative,
          bytes: bytes.len() as u64,
          blake3: Key::from(blake3::hash(&bytes)),
        });
      }
    }
  }

  let sorted = |mut entries: Vec<the_store::FileEntry>| {
    entries.sort_by(|a, b| a.path.cmp(&b.path));

    entries
  };

  assert_eq!(
    sorted(written.entries.clone()),
    sorted(on_disk),
    "the store has no file left to hash"
  );

  for json in [layout::SCHEMA, layout::REPORT] {
    assert!(
      written.entries.iter().any(|entry| entry.path == json),
      "{json} has an entry"
    );
  }

  Ok(())
}

#[test]
fn an_element_with_more_or_fewer_values_than_fields_is_refused_before_anything_is_written() -> TestResult {
  let work = tempfile::tempdir()?;
  let fields = vec!["content".to_owned()];
  let mut writer = L2Writer::create(work.path(), VARIABLE, &[1, 1].into(), &fields, Precision::Single)?;

  let names: Arc<[String]> = Arc::from(fields);
  let text = || Value::Char(Char::from_text("hi"));

  // A value no field names would be emitted under a path no pattern has.
  let too_many = StructElement::new(0, Arc::clone(&names), vec![text(), text()]);
  let Err(error @ IngestError::Layout { .. }) = writer.push(too_many) else {
    panic!("an element with a value no field names is accepted");
  };

  assert!(error.to_string().contains("sentence 0 has 2 values"), "{error}");

  let too_few = StructElement::new(0, Arc::clone(&names), vec![]);
  assert!(matches!(writer.push(too_few), Err(IngestError::Layout { .. })));

  assert_eq!(writer.sentences(), 0, "nothing was pushed");

  writer.push(StructElement::new(0, names, vec![text()]))?;
  assert_eq!(writer.sentences(), 1, "an element that fits is still accepted");

  Ok(())
}
