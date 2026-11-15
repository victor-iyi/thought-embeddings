//! NaN runs over the synthetic datasets: the runs themselves, one scan per large recording shared by every dataset
//! that lists it, small recordings scanned straight into the dataset's table, and reuse.
//!
//! A recording's runs are an artifact of their own from 64 MiB of samples on, which no fixture has. The tests of
//! those artifacts therefore ask for them at any size ([`OWN`]), through `testing::nan_with_own_scans`.
//!
//! The pinned tables are derived by hand from the fixtures' definitions in `the_view::testing`; a change to what the
//! producers write fails them and must bump `NAN_VERSION` or `NAN_RECORDING_VERSION`.

pub mod common;

use common::{Output, TestResult, on_threads, scratch, view_outputs};
use the_ir::EventKind;
use the_store::Outcome;
use the_view::{Epoch, NanReport, View, ViewError, testing};

/// The size from which a recording's runs are an artifact of their own in the tests of those artifacts: any size.
const OWN: u64 = 0;

/// How many of `outputs` (the artifacts the views made in a store) are of `kind`.
fn count(outputs: &[Output], kind: &str) -> usize {
  outputs.iter().filter(|(found, _, _)| found == kind).count()
}

#[test]
fn runs_are_listed_per_recording_and_part_in_elements() -> TestResult {
  let (_root, store) = scratch(&[("blocks", testing::blocks), ("dropouts", testing::dropouts)])?;

  // `blocks`: four channels; NaN at rows 150..160 and 600..700 on every channel, and at row 520, channel 2.
  let blocks = View::open(&store, "blocks")?.nan("eeg")?;

  assert_eq!(blocks.runs(), [[0, 0, 600, 40], [0, 0, 2082, 1], [0, 0, 2400, 400]]);

  assert_eq!(
    blocks.reports(),
    [NanReport {
      has_stream: true,
      elements: 3200,
      nan: 441,
      runs: 3,
    }]
  );

  // `dropouts`: two channels; no NaN in the first recording, row 25 in the second, and row 5 (channel 1) and rows
  // 40..60 in the third.
  let dropouts = View::open(&store, "dropouts")?.nan("eeg")?;

  assert_eq!(dropouts.runs(), [[1, 0, 50, 2], [2, 0, 11, 1], [2, 0, 80, 40]]);

  assert_eq!(
    dropouts.reports().iter().map(|report| report.nan).collect::<Vec<_>>(),
    [0, 2, 41]
  );

  assert!(
    dropouts
      .reports()
      .iter()
      .all(|report| report.has_stream && report.elements == 120)
  );

  // A recording's own runs, and those of its part that overlap a range of elements.
  assert!(dropouts.runs_of(0).is_empty(), "the first recording has no NaN");
  assert_eq!(dropouts.runs_of(2), [[2, 0, 11, 1], [2, 0, 80, 40]]);
  assert!(dropouts.runs_of(3).is_empty(), "no such recording");

  assert_eq!(dropouts.overlapping(2, 0, 0, 12), [[2, 0, 11, 1]]);
  assert_eq!(dropouts.overlapping(2, 0, 12, 81), [[2, 0, 80, 40]]);
  assert!(dropouts.overlapping(2, 0, 12, 80).is_empty(), "between the two runs");
  assert!(dropouts.overlapping(2, 1, 0, 120).is_empty(), "no such part");

  assert!(
    dropouts.overlapping(0, 0, 0, 120).is_empty(),
    "the first recording has no NaN"
  );

  // A stream no recording has: no run, and every report says so.
  let none = View::open(&store, "dropouts")?.nan("gaze")?;
  assert!(none.runs().is_empty() && none.reports().iter().all(|report| !report.has_stream));

  Ok(())
}

#[test]
fn a_recording_is_scanned_once_whatever_dataset_lists_it() -> TestResult {
  let (_root, store) = scratch(&[("readers", testing::readers), ("partial", testing::partial_readers)])?;

  // Thirteen recordings, each with samples of its own: thirteen scans, each published on its own.
  let readers = testing::nan_with_own_scans(&View::open(&store, "readers")?, "eeg", OWN)?;

  assert_eq!(readers.outcome(), Outcome::Created);
  assert_eq!(readers.reports().len(), 13);

  let held = view_outputs(&store)?;

  assert_eq!((count(&held, "view.nan_recording"), count(&held, "view.nan")), (13, 1));

  // `partial` lists twelve recordings whose samples are, byte for byte, twelve of those: its own dataset-wide table
  // is new, and it is laid out from the scans already published, with no sample read again.
  let before = store.keys()?.len();
  let partial = testing::nan_with_own_scans(&View::open(&store, "partial")?, "eeg", OWN)?;

  assert_eq!(partial.outcome(), Outcome::Created);
  assert_ne!(partial.key(), readers.key());
  assert_eq!(partial.reports().len(), 12);

  let held = view_outputs(&store)?;

  assert_eq!((count(&held, "view.nan_recording"), count(&held, "view.nan")), (13, 2));
  assert_eq!(store.keys()?.len(), before + 1, "one artifact: the dataset's table");

  Ok(())
}

#[test]
fn asking_a_view_again_returns_the_runs_it_already_opened() -> TestResult {
  let (_root, store) = scratch(&[("blocks", testing::blocks)])?;
  let view = View::open(&store, "blocks")?;
  let first = view.nan("eeg")?;
  let again = view.nan("eeg")?;

  assert_eq!((first.outcome(), again.outcome()), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.key(), again.key());
  assert!(std::ptr::eq(first.runs(), again.runs()), "the same mapped table");

  // Another `View` finds the artifact in the store and maps it for itself.
  let apart = View::open(&store, "blocks")?.nan("eeg")?;

  assert_eq!((apart.outcome(), apart.key()), (Outcome::Hit, first.key()));
  assert!(!std::ptr::eq(first.runs(), apart.runs()));
  assert_eq!(first.runs(), apart.runs());

  Ok(())
}

#[test]
fn the_runs_are_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  let asked = [
    ("blocks", "eeg"),
    ("dropouts", "eeg"),
    ("reading", "eeg"),
    ("reading", "gaze"),
    ("readers", "eeg"),
  ];

  // Every NaN artifact's content hash after each of `asked` is built in a fresh store on a pool of `threads`, with
  // a recording's runs an artifact of their own from `own` bytes on.
  let build = |threads: usize, own: u64| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = scratch(&[
      ("blocks", testing::blocks),
      ("dropouts", testing::dropouts),
      ("reading", testing::reading),
      ("readers", testing::readers),
    ])?;

    on_threads(threads, || -> Result<(), ViewError> {
      for (dataset, stream) in asked {
        let nan = testing::nan_with_own_scans(&View::open(&store, dataset)?, stream, own)?;
        assert_eq!(nan.outcome(), Outcome::Created);
      }

      Ok(())
    })??;

    view_outputs(&store)
  };

  // Every recording on its own: the thirteen recordings of `readers` are scanned and published side by side.
  let alone = build(1, OWN)?;

  // One recording in `blocks`, three in `dropouts`, two in `reading` with two streams each, thirteen in `readers`.
  assert_eq!(
    (count(&alone, "view.nan"), count(&alone, "view.nan_recording")),
    (5, 1 + 3 + 2 * 2 + 13)
  );

  assert_eq!(alone, build(8, OWN)?);

  // Every recording scanned straight into its dataset's table, their ranges side by side.
  let together = build(1, u64::MAX)?;

  assert_eq!(
    (count(&together, "view.nan"), count(&together, "view.nan_recording")),
    (5, 0)
  );

  assert_eq!(together, build(8, u64::MAX)?);

  Ok(())
}

/// The bytes of the part files of stream `stream` of each recording of `dataset`, in index order.
fn stream_bytes(store: &the_store::Store, dataset: &str, stream: &str) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
  let view = View::open(store, dataset)?;
  let prefix = format!("streams/{stream}/part-");

  view
    .dataset()
    .index()
    .recordings
    .iter()
    .map(|entry| {
      let manifest = store.manifest(&entry.key)?.ok_or("the recording is published")?;

      Ok(
        manifest
          .files
          .iter()
          .filter(|file| file.path.starts_with(&prefix))
          .map(|file| file.bytes)
          .sum(),
      )
    })
    .collect()
}

#[test]
fn the_table_is_the_same_bytes_whichever_recordings_have_runs_of_their_own() -> TestResult {
  // `dropouts` has NaN in two of its three recordings; `readers` has thirteen recordings of several sizes.
  let fixtures: [(&str, common::Fixture); 2] = [("dropouts", testing::dropouts), ("readers", testing::readers)];

  // The dataset's table (key and content hash) and how many recordings got an artifact of their own.
  let build = |dataset: &str, own: u64| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = scratch(&fixtures)?;
    let nan = testing::nan_with_own_scans(&View::open(&store, dataset)?, "eeg", own)?;
    let held = view_outputs(&store)?;

    let table = held
      .iter()
      .find(|(kind, key, _)| kind == "view.nan" && *key == nan.key())
      .cloned()
      .ok_or("the table is published")?;

    Ok((
      table,
      nan.runs().to_vec(),
      nan.reports().to_vec(),
      count(&held, "view.nan_recording"),
    ))
  };

  for (dataset, _) in fixtures {
    let (_root, store) = scratch(&fixtures)?;
    let mut sizes = stream_bytes(&store, dataset, "eeg")?;
    let recordings = sizes.len();

    sizes.sort_unstable();
    sizes.dedup();

    let all = build(dataset, 0)?;
    assert_eq!(all.3, recordings, "{dataset}: every recording has its own");

    let none = build(dataset, u64::MAX)?;
    assert_eq!(none.3, 0, "{dataset}: no recording has its own");
    assert_eq!((&none.0, &none.1, &none.2), (&all.0, &all.1, &all.2), "{dataset}");

    // The size of the largest recording: only the largest have their own, and they lie between the others. The
    // recordings of `dropouts` are all of one size, so only `readers` has such a size.
    assert_eq!(sizes.len() > 1, dataset == "readers", "{dataset}: sizes {sizes:?}");

    if let [_, .., largest] = sizes[..] {
      let some = build(dataset, largest)?;

      assert!(
        some.3 > 0 && some.3 < recordings,
        "{dataset}: {} of {recordings}",
        some.3
      );
      assert_eq!((&some.0, &some.1, &some.2), (&all.0, &all.1, &all.2), "{dataset}");
    }
  }

  Ok(())
}

#[test]
fn a_small_recording_is_scanned_into_the_table_and_publishes_nothing_of_its_own() -> TestResult {
  let (_root, store) = scratch(&[("readers", testing::readers)])?;

  // Thirteen recordings, each far smaller than the size that earns an artifact: one publication for them all.
  let before = store.keys()?.len();
  let readers = View::open(&store, "readers")?.nan("eeg")?;

  assert_eq!(readers.outcome(), Outcome::Created);
  assert_eq!(readers.reports().len(), 13);
  assert_eq!(store.keys()?.len(), before + 1, "one artifact: the dataset's table");

  let held = view_outputs(&store)?;

  assert_eq!((count(&held, "view.nan_recording"), count(&held, "view.nan")), (0, 1));

  Ok(())
}

#[test]
fn runs_asked_for_from_work_that_is_already_apart_are_the_same_bytes_as_from_a_callers_pool() -> TestResult {
  let fixtures: [(&str, common::Fixture); 2] = [("readers", testing::readers), ("dropouts", testing::dropouts)];

  // From a caller's own pool: the recordings are scanned side by side, each on a pool lent to it.
  let (_outside_root, outside) = scratch(&fixtures)?;

  on_threads(4, || -> Result<(), ViewError> {
    assert!(!the_store::is_apart());

    for (dataset, _) in fixtures {
      let nan = testing::nan_with_own_scans(&View::open(&outside, dataset)?, "eeg", OWN)?;
      assert_eq!(nan.outcome(), Outcome::Created);
    }

    Ok(())
  })??;

  // From work that is already apart, as a store producer asking for the view is: every build stays on that one
  // pool, so the recordings are scanned one at a time. Bounded, so a lock held the wrong way fails instead of hangs.
  let (inside_root, inside) = scratch(&fixtures)?;
  let store = inside.clone();

  common::within(std::time::Duration::from_secs(120), move || {
    on_threads(4, || {
      the_store::apart(|| -> Result<(), ViewError> {
        assert!(the_store::is_apart());

        for (dataset, _) in fixtures {
          let nan = testing::nan_with_own_scans(&View::open(&store, dataset)?, "eeg", OWN)?;
          assert_eq!(nan.outcome(), Outcome::Created);
        }

        Ok(())
      })
    })
    .map_err(|error| error.to_string())?
    .map_err(|error| error.to_string())?
    .map_err(|error| error.to_string())
  })?;

  let built = view_outputs(&inside)?;

  // Thirteen recordings in `readers` and three in `dropouts`, and one table per dataset.
  assert_eq!(
    (count(&built, "view.nan"), count(&built, "view.nan_recording")),
    (2, 13 + 3)
  );

  assert_eq!(built, view_outputs(&outside)?);

  drop(inside_root);

  Ok(())
}

#[test]
fn finding_the_runs_reads_the_recordings_manifests_not_their_files() -> TestResult {
  let (_root, store) = scratch(&[("blocks", testing::blocks)])?;
  let built = View::open(&store, "blocks")?.nan("eeg")?;
  assert_eq!(built.outcome(), Outcome::Created);

  // The recording's samples change on disk after the scan. Verifying the recording would now fail and move it to
  // quarantine; the runs are keyed on the hashes its manifest lists, so finding them never looks at the file.
  let view = View::open(&store, "blocks")?;
  let recording = view.dataset().index().recordings[0].key;

  let part = store
    .get(&recording)?
    .ok_or("published")?
    .dir
    .join("streams/eeg/part-0.npy");

  let mut bytes = std::fs::read(&part)?;
  bytes.push(0);

  let mut writable = std::fs::metadata(&part)?.permissions();

  #[expect(
    clippy::permissions_set_readonly_false,
    reason = "a scratch store's own file, about to be overwritten"
  )]
  writable.set_readonly(false);

  std::fs::set_permissions(&part, writable)?;
  std::fs::write(&part, bytes)?;

  let found = view.nan("eeg")?;

  assert_eq!((found.outcome(), found.key()), (Outcome::Hit, built.key()));
  assert_eq!(found.runs(), built.runs());

  assert!(
    store.contains(&recording),
    "the recording was not verified, so not quarantined"
  );

  Ok(())
}

#[test]
fn a_part_changed_after_the_view_opened_its_recording_is_refused_not_scanned() -> TestResult {
  let (_root, store) = scratch(&[("blocks", testing::blocks)])?;
  let view = View::open(&store, "blocks")?;

  // Building the epochs opens the recording, and the view keeps it open.
  view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  let recording = view.dataset().index().recordings[0].key;

  let part = store
    .get(&recording)?
    .ok_or("published")?
    .dir
    .join("streams/eeg/part-0.npy");

  // One sample becomes another number: the file keeps its size and no longer has the bytes its manifest lists.
  let mut bytes = std::fs::read(&part)?;
  let last = bytes.len() - 1;
  bytes[last] ^= 0x40;

  let mut writable = std::fs::metadata(&part)?.permissions();

  #[expect(
    clippy::permissions_set_readonly_false,
    reason = "a scratch store's own file, about to be overwritten"
  )]
  writable.set_readonly(false);

  std::fs::set_permissions(&part, writable)?;
  std::fs::write(&part, bytes)?;

  // The scan asks the store for the recording, which sees the change: nothing is published from the changed file.
  let scanned = view.nan("eeg");

  assert!(
    scanned.is_err(),
    "the changed part was scanned: {:?}",
    scanned.map(|runs| runs.key())
  );
  assert!(!store.contains(&recording), "the recording failed verification");

  Ok(())
}
