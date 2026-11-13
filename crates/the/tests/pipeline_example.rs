//! The `pipeline` example's adapter keeps the contract a new adapter is copied from.
//!
//! The example's `dataset.rs` is compiled here as it stands, so what it teaches is tested as it is written.

#[path = "../examples/pipeline/dataset.rs"]
mod dataset;

use std::sync::Mutex;

use the::ingest::{Adapter as _, Job, Source};
use the::store::{Cancel, Store};

use crate::dataset::{CHANNELS, DATASET, Demo};

#[test]
fn the_examples_parse_reports_progress_as_a_running_total_that_ends_at_the_sources_size()
-> Result<(), Box<dyn std::error::Error>> {
  let work = tempfile::tempdir()?;
  let (root, out) = (work.path().join(DATASET), work.path().join("out"));
  std::fs::create_dir_all(&root)?;
  std::fs::create_dir_all(&out)?;

  // Three sentences of different lengths, the longest first: a parse that reported each line's length instead of
  // the total so far would report a smaller number after the first line.
  let text = "A long first sentence, read slowly.\t1 2 3 4 5 6\nShort.\t7 8\nMiddling one.\t9 10 11 12\n";
  assert_eq!(CHANNELS.len(), 2, "each time step above is two samples");

  std::fs::write(root.join("S01.tsv"), text)?;

  let store = Store::open(work.path().join("store"))?;
  let units = Demo.discover(&root)?;
  let unit = units.first().ok_or("the adapter discovers the file")?;
  let mut sources = [Source::open(&store, &root, &unit.files[0], false)?];

  let (cancel, reported) = (Cancel::new(), Mutex::new(Vec::new()));
  let progress = |bytes: u64| reported.lock().expect("no panic holds the lock").push(bytes);

  Demo
    .native()
    .ok_or("the example parses natively")?
    .parse(unit, &mut sources, &out, &Job::new(&cancel, &progress))?;

  let reported = reported.into_inner()?;
  let after_each_line: Vec<u64> = text.split_inclusive('\n').map(|line| line.len() as u64).collect();

  let totals: Vec<u64> = after_each_line
    .iter()
    .scan(0, |total, bytes| {
      *total += bytes;
      Some(*total)
    })
    .collect();

  assert_eq!(reported, totals, "one report per line: the bytes read so far");
  assert_eq!(reported.last(), Some(&unit.bytes), "the last report is the unit's size");

  Ok(())
}
