//! Tests of a frame's resampling pipeline and of [`Frame::folds`].

use std::sync::atomic::Ordering;

use the_ir::EventKind;
use the_store::{Key, Store};

use super::pipeline::one_by_one;
use super::*;
use crate::error::ViewError;
use crate::testing;
use crate::{Epoch, Fit, Masks, Per, Protocol, Reference, Split, Splits, View};

/// Any error, sendable between threads.
type Failure = Box<dyn std::error::Error + Send + Sync>;

/// What a test returns: any error fails it.
type TestResult = Result<(), Failure>;

/// Runs `work` inside a pool of one thread and inside the default pool, and returns both results.
fn in_both_pools<R: Send>(work: impl Fn() -> R + Sync) -> Result<[R; 2], rayon::ThreadPoolBuildError> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  Ok([one.install(&work), work()])
}

/// Five subjects' trials at 1 kHz, read at 250 Hz against the average: every recording is resampled.
fn resampling() -> Signal {
  Signal::default().reference(Reference::Average).rate(250.0)
}

/// The trial epochs.
fn trials() -> Epoch {
  Epoch::new(EventKind::Trial, "eeg")
}

/// A fresh store holding the trial cohort, a view of it and its trial epochs.
fn cohort() -> Result<(tempfile::TempDir, Store, View, Epochs), Failure> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::trial_cohort(&store, "trials")?;

  let view = View::open(&store, "trials")?;
  let epochs = view.epochs(&trials())?;

  Ok((root, store, view, epochs))
}

/// The keys a frame reads, by role.
fn reads(frame: &Frame) -> Vec<(ReadRole, Key)> {
  frame.reads().into_iter().map(|read| (read.role, read.key)).collect()
}

/// Each resampled artifact `frame` reads, with the content hash its manifest records.
fn resampled(store: &Store, frame: &Frame) -> Result<Vec<(Key, Key)>, Failure> {
  frame
    .reads()
    .into_iter()
    .filter(|read| read.role == ReadRole::Resampled)
    .map(|read| {
      let manifest = store.manifest(&read.key)?.ok_or("published")?;

      Ok((read.key, manifest.output))
    })
    .collect()
}

#[test]
fn resampled_frames_are_equal_with_and_without_the_pipeline() -> TestResult {
  for compared in in_both_pools(|| -> TestResult {
    let (_root, store, view, epochs) = cohort()?;
    let piped = view.frame(&epochs, &resampling())?;

    let (_twin_root, twin, twin_view, twin_epochs) = cohort()?;
    let serial = twin_view.frame_by(&twin_epochs, &resampling(), one_by_one)?;

    assert_eq!(piped.id(), serial.id());
    assert_eq!(reads(&piped), reads(&serial));

    let artifacts = resampled(&store, &piped)?;

    assert_eq!(artifacts.len(), 5, "every recording resampled");
    assert_eq!(artifacts, resampled(&twin, &serial)?);

    Ok(())
  })? {
    compared?;
  }

  Ok(())
}

#[test]
fn one_recording_computes_and_two_are_in_flight_at_most() -> TestResult {
  let (_root, _store, view, epochs) = cohort()?;
  view.frame(&epochs, &resampling())?;

  let flights = &view.flights;

  assert_eq!(flights.most_computing.load(Ordering::SeqCst), 1, "one at a time");
  assert!((1..=2).contains(&flights.most_in_flight.load(Ordering::SeqCst)));

  Ok(())
}

#[test]
fn a_resampled_frame_builds_at_one_thread() -> TestResult {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let at_one = one.install(|| -> Result<Key, Failure> {
    let (_root, _store, view, epochs) = cohort()?;

    Ok(view.frame(&epochs, &resampling())?.id())
  })?;

  let (_root, _store, view, epochs) = cohort()?;

  assert_eq!(at_one, view.frame(&epochs, &resampling())?.id());

  Ok(())
}

#[test]
fn a_failing_recording_reports_the_lowest_index() -> TestResult {
  for refused in in_both_pools(|| -> TestResult {
    let (_root, store, view, epochs) = cohort()?;
    let recordings: Vec<Key> = view.recordings().map(|entry| entry.key).collect();

    // Recordings 1 and 3 leave the store; a view that has not opened them fails on both.
    for position in [1, 3] {
      let artifact = store.get(&recordings[position])?.ok_or("in the store")?;
      std::fs::remove_dir_all(&artifact.dir)?;
    }

    let refused = View::open(&store, "trials")?.frame(&epochs, &resampling());
    let named = |position: usize| format!("{refused:?}").contains(&recordings[position].to_string());

    assert!(named(1) && !named(3), "{refused:?}");

    Ok(())
  })? {
    refused?;
  }

  Ok(())
}

/// The trial cohort's masks and leave-one-subject-out split, and its frame at its own rate.
fn folded() -> Result<(tempfile::TempDir, Frame, Masks, Splits), Failure> {
  let (root, _store, view, epochs) = cohort()?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  Ok((root, frame, masks, splits))
}

#[test]
fn folds_equal_fold_then_fit_one_by_one() -> TestResult {
  let fit = Fit::zscore().per_of(Per::Subject);
  let (_root, frame, masks, splits) = folded()?;
  let every: Vec<usize> = (0..splits.folds().len()).collect();

  let together = frame.folds(&masks, &splits, &every, Some(&fit))?;

  // A second store, so the one-by-one fits are built, not found.
  let (_twin_root, twin, twin_masks, twin_splits) = folded()?;

  for (fold, made) in every.into_iter().zip(&together) {
    let alone = twin.clone().fold(&twin_masks, &twin_splits, fold)?;
    let fitted = alone.fit(&fit)?;
    let made_fit = made.fitted.as_ref().ok_or("a fit was asked for")?;

    assert_eq!((made.fold, made.frame.id()), (fold, alone.id()));
    assert_eq!(made_fit.key(), fitted.key());

    let output = |store: &Store, key: &Key| store.manifest(key).map(|manifest| manifest.map(|m| m.output));

    assert_eq!(
      output(&made.frame.store, &made_fit.key())?,
      output(&alone.store, &fitted.key())?
    );
  }

  Ok(())
}

#[test]
fn folds_report_the_lowest_failing_fold() -> TestResult {
  let (_root, frame, masks, splits) = folded()?;

  let refused = frame.folds(&masks, &splits, &[0, 98, 1, 99], None);

  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("not fold 98")),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn folds_keep_the_order_given() -> TestResult {
  let (_root, frame, masks, splits) = folded()?;

  let made = frame.folds(&masks, &splits, &[3, 0, 2], None)?;

  assert_eq!(made.iter().map(|made| made.fold).collect::<Vec<_>>(), [3, 0, 2]);
  assert!(made.iter().all(|made| made.fitted.is_none()));

  for made in &made {
    assert_eq!(made.frame.id(), frame.clone().fold(&masks, &splits, made.fold)?.id());
  }

  Ok(())
}

#[test]
fn a_read_names_its_role_as_the_inputs_bill_stores_it() {
  assert_eq!(
    ReadRole::ALL.map(|role| role.to_string()),
    ["epochs", "samples", "spans", "resampled", "masks", "splits"]
  );
}
