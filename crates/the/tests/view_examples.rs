//! The start-up the view examples (`epochs`, `masks`, `splits`, `sentence_eeg`) share: with no `--dataset`, a small
//! synthetic dataset in a scratch store under the workspace's `res/tmp`, removed when the example ends.
//!
//! The examples' `common/mod.rs` is compiled here as it stands, so what every example starts from is tested as it is
//! written. So is `masks.rs`, for the way it finds each recording's units.

// `masks.rs` declares the shared module itself, as it must to build alone, so the file is loaded twice here.
#![expect(
  clippy::duplicate_mod,
  reason = "the example brings its own copy of the shared flags, and the tests below use them too"
)]

#[expect(
  dead_code,
  reason = "the examples also install telemetry from these flags; a test does not install a subscriber"
)]
#[path = "../examples/common/mod.rs"]
mod common;

#[expect(
  dead_code,
  reason = "a test calls the example's look-ups, not its `main` or its flags"
)]
#[path = "../examples/masks.rs"]
mod masks;

use clap::Parser;
use the::ir::{IrError, StreamKind};
use the::store::{Key, Store};
use the::view::{Epoch, View, testing, unit};

use crate::common::Common;

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// An example's command line, reduced to the flags every view example shares.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset and the log level.
  #[command(flatten)]
  common: Common,
}

/// Builds a synthetic dataset into a store and pins it under an id: one of `the::view::testing`'s.
type Synthetic = fn(&Store, &str) -> Result<Key, IrError>;

/// The synthetic datasets the examples build, with the id each is pinned under.
const SYNTHETIC: [(&str, Synthetic); 2] = [("reading", testing::reading), ("readers", testing::readers)];

#[test]
fn with_no_arguments_an_example_reads_a_synthetic_dataset_in_a_scratch_store_removed_at_its_end() -> TestResult {
  let args = Arguments::try_parse_from(["example"])?;

  let tmp = the::store::workspace_res()?
    .ok_or("the tests run inside the workspace")?
    .join("tmp");

  for (id, synthetic) in SYNTHETIC {
    let opened = args.common.open(id, synthetic)?;
    let root = opened.store.root().to_path_buf();

    assert_eq!(opened.dataset, id);
    assert!(root.starts_with(&tmp), "{} is under res/tmp", root.display());

    assert!(
      View::open(&opened.store, &opened.dataset)?.recordings().count() > 0,
      "{id} is pinned there, with recordings to read"
    );

    drop(opened);

    assert!(!root.exists(), "the scratch store goes when the example ends");
  }

  Ok(())
}

#[test]
fn a_dataset_with_no_adapter_is_refused_by_the_parser() {
  let error = Arguments::try_parse_from(["example", "--dataset", "not-a-dataset"]).err();

  assert_eq!(error.map(|e| e.kind()), Some(clap::error::ErrorKind::InvalidValue));
}

#[test]
fn the_masks_example_finds_each_recordings_units_and_report_on_a_view_narrowed_to_one_task() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::dropouts(&store, "dropouts")?;

  // The one recording of task `move` is the third of the dataset: its place among the selected ones is 0, its
  // position in the index is 2.
  let view = View::open(&store, "dropouts")?.tasks(&["move"])?;
  let (anchor, unit_kind) = masks::kinds(view.dataset().index());
  let epochs = view.epochs(&Epoch::new(anchor, view.stream(StreamKind::Neural)?))?;
  let built = view.masks(&epochs, unit_kind)?;

  let recordings = epochs.recordings();
  assert_eq!(recordings.len(), 1);
  assert_eq!(recordings[0].position(), 2);

  let (units, report) = masks::own(&built, &recordings[0])?;

  assert!(!units.is_empty(), "the recording has units");
  assert!(
    units.iter().all(|row| row[unit::RECORDING] == 2),
    "and they are its own"
  );
  assert_eq!(u64::try_from(units.len())?, report.units);
  assert!(
    report.nan > 0,
    "the report is the third recording's: only it and the second hold NaN"
  );

  Ok(())
}
