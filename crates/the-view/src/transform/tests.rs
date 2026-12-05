//! Tests of fitted transforms: a group without rows, and per-subject fits built from stored partials.

use std::collections::BTreeSet;
use std::error::Error;

use rayon::prelude::*;
use the_ir::{EventKind, IrError};
use the_store::{Cancel, Key, NpyWriter, Outcome, Recipe, Store, producer};

use super::build::{digest, merges_partials, rows_of};
use super::moments::{Partial, fold_into, parameters, prepared, sum_groups};
use super::partial::{Moments, PARTIAL_COUNT, PARTIAL_MEAN, PARTIAL_REPORT, PARTIAL_SECOND, read_log, read_partial};
use super::*;
use crate::testing::{self, CohortSize};
use crate::{Epoch, Frame, Masks, Protocol, Signal, Split, Splits, UNSET, View, ViewError};

/// Any error, sendable between threads.
type Failure = Box<dyn Error + Send + Sync>;

/// What a test returns: any error fails it.
type TestResult = Result<(), Failure>;

/// An artifact's files, sorted by name, with their bytes.
type Files = Vec<(String, Vec<u8>)>;

/// A fixture's builder.
type Build = fn(&Store, &str) -> Result<Key, IrError>;

/// A fixture, the events its epochs are anchored on, and the unit its splits place.
#[derive(Clone, Copy)]
struct Shape {
  /// The dataset id it is written under.
  name: &'static str,
  /// Writes it.
  build: Build,
  /// The epochs' anchor.
  anchor: EventKind,
  /// The split's unit.
  unit: EventKind,
}

/// The reading cohort of twelve subjects: twelve leave-one-subject-out folds.
fn twelve(store: &Store, id: &str) -> Result<Key, IrError> {
  testing::cohort(
    store,
    id,
    CohortSize {
      subjects: 12,
      ..CohortSize::SMALL
    },
  )
}

/// Trials of five subjects (KaraOne-shaped).
const TRIALS: Shape = Shape {
  name: "trials",
  build: testing::trial_cohort,
  anchor: EventKind::Trial,
  unit: EventKind::Trial,
};

/// Fixations of four readers (ZuCo-shaped).
const READING: Shape = Shape {
  name: "reading",
  build: testing::reading_cohort,
  anchor: EventKind::Fixation,
  unit: EventKind::Sentence,
};

/// Fixations of twelve readers (ZuCo-shaped).
const TWELVE: Shape = Shape {
  name: "twelve",
  build: twelve,
  anchor: EventKind::Fixation,
  unit: EventKind::Sentence,
};

/// A frame of a fixture and a split of it, in a store of their own.
struct Sweep {
  /// The scratch folder, removed when dropped.
  _root: Option<tempfile::TempDir>,
  /// The store.
  store: Store,
  /// The frame outside any fold.
  frame: Frame,
  /// The masks the folds are cut with.
  masks: Masks,
  /// The split.
  splits: Splits,
}

impl Sweep {
  /// `shape` written into a fresh store, split by `protocol`.
  fn new(shape: Shape, protocol: Protocol) -> Result<Self, Failure> {
    let root = testing::tempdir()?;
    let store = Store::open(root.path())?;
    (shape.build)(&store, shape.name)?;

    Ok(Self {
      _root: Some(root),
      ..Self::open(&store, shape, protocol)?
    })
  }

  /// Fresh frames of `shape`, already in `store`, split by `protocol`.
  fn open(store: &Store, shape: Shape, protocol: Protocol) -> Result<Self, Failure> {
    let view = View::open(store, shape.name)?;
    let epochs = view.epochs(&Epoch::new(shape.anchor, "eeg"))?;
    let masks = view.masks(&epochs, shape.unit)?;
    let splits = view.splits(&Split::new(protocol, shape.unit))?;
    let frame = view.frame(&epochs, &Signal::default())?;

    Ok(Self {
      _root: None,
      store: store.clone(),
      frame,
      masks,
      splits,
    })
  }

  /// How many folds the split has.
  fn folds(&self) -> usize {
    self.splits.folds().len()
  }

  /// The frame inside fold `fold`.
  fn fold(&self, fold: usize) -> Result<Frame, ViewError> {
    self.frame.clone().fold(&self.masks, &self.splits, fold)
  }

  /// Epochs prepared so far by fits in this store.
  fn prepared(&self) -> u64 {
    prepared::count(self.store.root())
  }

  /// Every partial in the store: its key, kind, subject and row digest.
  fn partials(&self) -> Result<Vec<(Key, String, u64, String)>, Failure> {
    artifacts(&self.store, "view.fit_partial")?
      .into_iter()
      .map(|(key, params)| {
        let kind = params[0].as_str().ok_or("a moment kind")?.to_owned();
        let subject = params[1].as_u64().ok_or("a subject")?;
        let digest = params[2].as_str().ok_or("a digest")?.to_owned();

        Ok((key, kind, subject, digest))
      })
      .collect()
  }
}

/// Each published artifact of `kind` in `store`: its key and its recipe's parameters.
fn artifacts(store: &Store, kind: &str) -> Result<Vec<(Key, serde_json::Value)>, Failure> {
  Ok(
    store
      .list()?
      .into_iter()
      .filter(|manifest| manifest.recipe.kind == kind)
      .map(|manifest| (manifest.key, manifest.recipe.params))
      .collect(),
  )
}

/// A per-subject fit of `transform` on the training and validation epochs.
fn train_split(transform: Transform) -> Fit {
  Fit::new(transform, &[Role::Train, Role::Validation], Per::Subject)
}

/// The per-subject fits every fold is checked with.
fn per_subject_fits() -> [Fit; 4] {
  [
    Fit::zscore().per_of(Per::Subject),
    train_split(Transform::Euclidean { shrinkage: 0.0 }),
    train_split(Transform::Euclidean { shrinkage: 0.1 }),
    Fit::euclidean(0.0),
  ]
}

/// Every file of an artifact folder, sorted by name, with its bytes.
fn files_in(dir: &std::path::Path) -> Result<Files, Failure> {
  let mut files = std::fs::read_dir(dir)?
    .map(|entry| {
      let entry = entry?;

      Ok((
        entry.file_name().to_string_lossy().into_owned(),
        std::fs::read(entry.path())?,
      ))
    })
    .collect::<Result<Vec<_>, Failure>>()?;

  files.retain(|(name, _)| name != "manifest.json");
  files.sort();

  Ok(files)
}

/// The files a fit's artifact publishes.
fn published(store: &Store, fitted: &Fitted) -> Result<Files, Failure> {
  let artifact = store.get(&fitted.key())?.ok_or("the fit is published")?;

  files_in(&artifact.dir)
}

/// What `fit` writes in `frame` when every group is summed from the samples in one pass, and the key its recipe has.
fn from_samples(frame: &Frame, fit: &Fit) -> Result<(Key, Files), Failure> {
  let (rows, basis) = frame.fitted_rows(fit);
  let groups = frame.groups(&rows, fit.per());
  let digests: Vec<(u32, String)> = groups.iter().map(|(subject, rows)| (*subject, digest(rows))).collect();

  let key = Recipe::new("view.fit", producer!("the-view/fit", fit.version()))
    .input(frame.base_id())
    .input(frame.epochs().key())
    .params(&(fit, basis, digests))?
    .key();

  let scratch = testing::tempdir()?;
  let totals = match fit.per() {
    Per::Pool if merges_partials(fit.transform()) => vec![pooled_from_samples(frame, fit.transform(), &rows)?],
    Per::Pool | Per::Subject => sum_groups(frame, fit.transform(), &rows_of(&groups))?,
  };
  frame.write_parameters(fit, basis, &groups, &totals, scratch.path())?;

  Ok((key, files_in(scratch.path())?))
}

/// A pool's sums over `rows`, each subject summed from its samples and merged in subject order, then the rows no
/// subject holds: what a pooled fit merges from its subjects' stored partials.
fn pooled_from_samples(frame: &Frame, transform: Transform, rows: &[u32]) -> Result<Partial, Failure> {
  let mut groups = frame.groups(rows, Per::Subject);
  let orphans: Vec<u32> = rows
    .iter()
    .copied()
    .filter(|&row| frame.subject(row).is_none())
    .collect();

  if !orphans.is_empty() {
    groups.push((UNSET, orphans));
  }

  let mut total = None;

  for partial in sum_groups(frame, transform, &rows_of(&groups))? {
    fold_into(&mut total, partial, transform);
  }

  Ok(total.ok_or("the pool sees an epoch")?)
}

/// The subjects of `frame`'s test epochs: the fold's held-out subject.
fn held_out(frame: &Frame) -> BTreeSet<u32> {
  frame
    .role(Role::Test)
    .iter()
    .filter_map(|&row| frame.subject(row))
    .collect()
}

/// The distinct epochs, with a subject, that `fit` sees over every fold of `sweep`, and the sum over folds of each
/// fold's count.
fn seen(sweep: &Sweep, fit: &Fit) -> Result<(u64, u64), Failure> {
  let (mut union, mut total) = (BTreeSet::new(), 0_u64);

  for fold in 0..sweep.folds() {
    let frame = sweep.fold(fold)?;
    let (rows, _) = frame.fitted_rows(fit);
    let rows: Vec<u32> = rows.into_iter().filter(|&row| frame.subject(row).is_some()).collect();

    total += rows.len() as u64;
    union.extend(rows);
  }

  Ok((union.len() as u64, total))
}

/// Runs `work` inside a pool of one thread and inside the default pool, and returns both results.
fn in_both_pools<R: Send>(work: impl Fn() -> R + Sync) -> Result<[R; 2], rayon::ThreadPoolBuildError> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  Ok([one.install(&work), work()])
}

#[test]
fn a_fit_report_stores_its_frame_as_lowercase_hex() -> TestResult {
  let report = FitReport {
    fit: Fit::zscore().per_of(Per::Subject),
    basis: Basis::TrainSplit,
    frame: Key::from_bytes([0xab; 32]),
    channels: vec!["a".into()],
    rate_hz: 1.0,
    groups: Vec::new(),
  };

  let json = serde_json::to_value(&report)?;

  assert_eq!(json["frame"], "ab".repeat(32));
  assert_eq!(serde_json::from_value::<FitReport>(json)?, report);

  Ok(())
}

#[test]
fn a_group_that_saw_no_valid_row_has_no_parameters_to_pack_with_and_a_clamp_holds_every_value_within_it() -> TestResult
{
  let group = |subject: &str, rows| GroupReport {
    subject: Some(subject.into()),
    epochs: 1,
    rows,
    skipped: 0,
  };

  let fitted = Fitted {
    key: Key::from_bytes([0; 32]),
    outcome: Outcome::Created,
    frame: Key::from_bytes([0; 32]),
    report: FitReport {
      fit: Fit::zscore().per_of(Per::Subject),
      basis: Basis::TrainSplit,
      frame: Key::from_bytes([0; 32]),
      channels: vec!["a".into()],
      rate_hz: 1.0,
      groups: vec![group("S1", 10), group("S2", 0)],
    },
    groups: vec![0, 1],
    channels: 1,
    shift: vec![0.0; 2],
    matrix: vec![1.0, 0.0],
    clamp: None,
  };

  assert_eq!(fitted.group_of(0), Some(0));
  assert_eq!(fitted.group_of(1), None, "every row of S2 was a gap");
  assert_eq!(fitted.group_of(2), None, "not fitted");

  // A clamp holds the transformed values, and only them, within its bound.
  let clamped = fitted.with_clamp(crate::Z_CLAMP)?;
  let mut row = [9.0_f32];
  clamped.apply(0, &mut row, &mut [0.0]);

  assert_eq!(row, [5.0], "9 deviations out is held at 5");
  assert!(clamped.clone().with_clamp(f32::NAN).is_err());

  Ok(())
}

#[test]
fn per_subject_fits_are_bit_equal_to_fits_summed_from_samples() -> TestResult {
  for shape in [TRIALS, READING, TWELVE] {
    let sweep = Sweep::new(shape, Protocol::Loso)?;

    for fold in 0..sweep.folds() {
      let frame = sweep.fold(fold)?;

      for fit in per_subject_fits() {
        let fitted = frame.fit(&fit)?;
        let (key, expected) = from_samples(&frame, &fit)?;

        assert_eq!(fitted.key(), key, "{} fold {fold} {fit:?}: the key", shape.name);
        assert_eq!(
          published(&sweep.store, &fitted)?,
          expected,
          "{} fold {fold} {fit:?}: the bytes",
          shape.name
        );
      }
    }
  }

  Ok(())
}

#[test]
fn a_loso_sweep_sums_each_subjects_epochs_once() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let fit = Fit::zscore().per_of(Per::Subject);

  assert_eq!(sweep.folds(), 12);

  for fold in 0..sweep.folds() {
    assert_eq!(sweep.fold(fold)?.fit(&fit)?.outcome(), Outcome::Created);
  }

  // Each training epoch summed once, where one pass per fold would sum it once for every fold that trains on it.
  let (distinct, per_fold) = seen(&sweep, &fit)?;

  assert_eq!(sweep.prepared(), distinct);
  assert_eq!(
    (distinct, per_fold),
    (576, 5184),
    "576 epochs, each training in 9 of the 12 folds on average"
  );
  assert!(per_fold > distinct);

  // Fresh frames over the same store: every fit is found and nothing is summed.
  let again = Sweep::open(&sweep.store, TWELVE, Protocol::Loso)?;

  for fold in 0..again.folds() {
    assert_eq!(again.fold(fold)?.fit(&fit)?.outcome(), Outcome::Hit);
  }

  assert_eq!(sweep.prepared(), distinct);

  // Another fit over the same subjects' epochs: new fits, every subject's partial already stored.
  let wider = Fit::new(Transform::ZScore, &[Role::Train, Role::Validation], Per::Subject);
  let partials = again.partials()?.len();

  for fold in 0..again.folds() {
    let fitted = again.fold(fold)?.fit(&wider)?;

    assert_eq!(fitted.outcome(), Outcome::Created);
  }

  assert_eq!(sweep.prepared(), distinct);
  assert_eq!(again.partials()?.len(), partials);

  Ok(())
}

#[test]
fn folds_built_side_by_side_sum_each_partial_once() -> TestResult {
  let fit = Fit::zscore().per_of(Per::Subject);
  let every: Vec<usize> = (0..12).collect();

  let counts = in_both_pools(|| -> Result<[u64; 2], Failure> {
    let side_by_side = Sweep::new(TWELVE, Protocol::Loso)?;

    let fitted = (0..side_by_side.folds())
      .into_par_iter()
      .map(|fold| -> Result<Fitted, ViewError> { side_by_side.fold(fold)?.fit(&fit) })
      .collect::<Result<Vec<_>, _>>()?;

    assert_eq!(fitted.len(), 12);

    let in_order = Sweep::new(TWELVE, Protocol::Loso)?;
    let folded = in_order
      .frame
      .folds(&in_order.masks, &in_order.splits, &every, Some(&fit))?;

    assert_eq!(folded.len(), 12);

    Ok([side_by_side.prepared(), in_order.prepared()])
  })?;

  for count in counts {
    assert_eq!(count?, [576, 576], "every epoch summed once, at one thread and at many");
  }

  Ok(())
}

#[test]
fn a_train_split_fit_never_reads_the_held_out_subjects_partial() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;

  for fold in 0..sweep.folds() {
    let frame = sweep.fold(fold)?;
    let held = held_out(&frame);

    assert_eq!(held.len(), 1);

    for fit in [
      Fit::zscore().per_of(Per::Subject),
      train_split(Transform::Euclidean { shrinkage: 0.0 }),
    ] {
      let before = read_log::read(sweep.store.root()).len();
      let fitted = frame.fit(&fit)?;
      assert_eq!(fitted.basis(), Basis::TrainSplit);

      let read: Vec<u32> = read_log::read(sweep.store.root())[before..]
        .iter()
        .map(|&(id, subject)| {
          assert_eq!(id, frame.id());
          subject
        })
        .collect();

      assert!(
        read.iter().all(|subject| !held.contains(subject)),
        "fold {fold}: {read:?}"
      );
      assert_eq!(read, fitted.groups(), "fold {fold}: the fit's groups, in subject order");
    }
  }

  Ok(())
}

#[test]
fn an_enrollment_fit_reads_the_held_out_subjects_own_partial_as_it_reads_its_epochs_today() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let frame = sweep.fold(0)?;
  let held = held_out(&frame);
  let fit = Fit::euclidean(0.0);

  let before = read_log::read(sweep.store.root()).len();
  let fitted = frame.fit(&fit)?;
  let read: Vec<u32> = read_log::read(sweep.store.root())[before..]
    .iter()
    .map(|&(_, subject)| subject)
    .collect();

  assert_eq!(fitted.basis(), Basis::Enrollment);
  assert!(held.iter().all(|subject| fitted.groups().contains(subject)));
  assert!(held.iter().all(|subject| read.contains(subject)));
  assert_eq!(read, fitted.groups());

  let (key, expected) = from_samples(&frame, &fit)?;

  assert_eq!(fitted.key(), key);
  assert_eq!(published(&sweep.store, &fitted)?, expected);

  Ok(())
}

#[test]
fn two_shrinkages_and_a_pooled_alignment_share_the_per_subject_partials() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let frame = sweep.fold(0)?;

  frame.fit(&train_split(Transform::Euclidean { shrinkage: 0.0 }))?;
  let partials = sweep.partials()?;

  assert_eq!(partials.len(), 11, "one per training subject");
  assert!(partials.iter().all(|(_, kind, _, _)| kind == "covariance"));

  let shrunk = frame.fit(&train_split(Transform::Euclidean { shrinkage: 0.1 }))?;

  assert_eq!(shrunk.outcome(), Outcome::Created);
  assert_eq!(sweep.partials()?, partials);

  // A pooled alignment over the same roles merges those partials and sums nothing.
  let summed = sweep.prepared();
  let aligned = Fit::new(
    Transform::Euclidean { shrinkage: 0.1 },
    &[Role::Train, Role::Validation],
    Per::Pool,
  );
  let pooled = frame.fit(&aligned)?;

  assert_eq!(pooled.outcome(), Outcome::Created);
  assert_eq!((&sweep.partials()?, sweep.prepared()), (&partials, summed));

  // A pooled z-score sums its pool in one pass and stores no partial.
  let zscore = frame.fit(&Fit::zscore())?;

  assert_eq!(sweep.partials()?, partials);

  for (fitted, fit) in [(&pooled, &aligned), (&zscore, &Fit::zscore())] {
    let (key, expected) = from_samples(&frame, fit)?;

    assert_eq!(fitted.key(), key, "{fit:?}");
    assert_eq!(published(&sweep.store, fitted)?, expected, "{fit:?}");
  }

  Ok(())
}

#[test]
fn a_partial_is_keyed_on_its_subjects_rows_not_on_the_fold() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let fit = Fit::zscore().per_of(Per::Subject);
  let (first, second) = (sweep.fold(0)?, sweep.fold(1)?);

  // A subject that trains in both folds.
  let subject = (0..12_u32)
    .find(|&subject| {
      [&first, &second].iter().all(|frame| {
        frame
          .role(Role::Train)
          .iter()
          .any(|&row| frame.subject(row) == Some(subject))
      })
    })
    .ok_or("a subject training in both folds")?;

  let rows_of = |frame: &Frame| -> Vec<u32> {
    frame
      .role(Role::Train)
      .iter()
      .copied()
      .filter(|&row| frame.subject(row) == Some(subject))
      .collect()
  };

  first.fit(&fit)?;
  second.fit(&fit)?;

  let of_subject = |sweep: &Sweep| -> Result<usize, Failure> {
    Ok(
      sweep
        .partials()?
        .iter()
        .filter(|(_, _, found, _)| *found == u64::from(subject))
        .count(),
    )
  };

  assert_eq!(rows_of(&first), rows_of(&second));
  assert_eq!(of_subject(&sweep)?, 1, "one partial for the two folds");

  // A fold that holds out some stimuli trains on fewer of the subject's epochs: another partial.
  let dropped = Sweep::open(&sweep.store, TWELVE, Protocol::LosoStimulus { percent: 50 })?;
  let other = (0..dropped.folds())
    .map(|fold| dropped.fold(fold))
    .collect::<Result<Vec<_>, _>>()?
    .into_iter()
    .find(|frame| !rows_of(frame).is_empty())
    .ok_or("a fold training on the subject")?;

  assert_ne!(rows_of(&other), rows_of(&first), "the row sets differ");

  other.fit(&fit)?;

  assert_eq!(of_subject(&sweep)?, 2);

  Ok(())
}

#[test]
fn a_cancelled_per_subject_fit_publishes_no_fit_and_the_rerun_keeps_finished_partials() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let fit = Fit::zscore().per_of(Per::Subject);
  let cancel = Cancel::new();
  let frame = sweep.fold(0)?.with_cancel(cancel.clone());

  read_log::fire_after_next(sweep.store.root(), cancel);

  assert!(matches!(frame.fit(&fit), Err(ViewError::Cancelled)));
  assert!(artifacts(&sweep.store, "view.fit")?.is_empty(), "no fit published");
  assert_eq!(sweep.partials()?.len(), 1, "the first subject's partial stays");

  let first = sweep.prepared();
  let rerun = frame.with_cancel(Cancel::new());
  let (rows, _) = rerun.fitted_rows(&fit);
  let groups = rerun.groups(&rows, Per::Subject);

  assert_eq!(first, groups[0].1.len() as u64);

  let fitted = rerun.fit(&fit)?;

  assert_eq!(fitted.outcome(), Outcome::Created);
  assert_eq!(
    sweep.prepared(),
    rows.len() as u64,
    "the rerun sums only the subjects not finished"
  );
  assert_eq!(sweep.partials()?.len(), groups.len());

  Ok(())
}

#[test]
fn fits_and_partials_are_the_same_bytes_on_one_thread_as_on_many() -> TestResult {
  let fits = [
    Fit::zscore().per_of(Per::Subject),
    train_split(Transform::Euclidean { shrinkage: 0.0 }),
    train_split(Transform::Euclidean { shrinkage: 0.1 }),
    Fit::euclidean(0.0),
    Fit::zscore(),
    Fit::new(Transform::Euclidean { shrinkage: 0.1 }, &[Role::Train], Per::Pool),
  ];

  let [one, many] = in_both_pools(|| -> Result<Vec<(Key, Key)>, Failure> {
    let mut outputs = Vec::new();

    for shape in [TRIALS, READING, TWELVE] {
      let sweep = Sweep::new(shape, Protocol::Loso)?;

      for fold in 0..sweep.folds() {
        let frame = sweep.fold(fold)?;

        for fit in &fits {
          frame.fit(fit)?;
        }
      }

      for kind in ["view.fit", "view.fit_partial"] {
        for (key, _) in artifacts(&sweep.store, kind)? {
          let manifest = sweep.store.manifest(&key)?.ok_or("published")?;

          outputs.push((key, manifest.output));
        }
      }
    }

    outputs.sort();

    Ok(outputs)
  })?;

  let (one, many) = (one?, many?);

  assert_ne!(one.len(), 0);
  assert_eq!(one, many);

  Ok(())
}

#[test]
fn a_pooled_alignment_sweep_sums_each_subjects_epochs_once() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let fit = Fit::new(Transform::Euclidean { shrinkage: 0.1 }, &[Role::Train], Per::Pool);

  for fold in 0..sweep.folds() {
    assert_eq!(sweep.fold(fold)?.fit(&fit)?.outcome(), Outcome::Created);
  }

  // Each training epoch summed once, where a pass over the pool in every fold would sum it in each fold it trains in.
  let (distinct, per_fold) = seen(&sweep, &fit)?;

  assert_eq!((distinct, per_fold), (576, 5184));
  assert_eq!(sweep.prepared(), distinct);

  // The per-subject alignment over the same roles finds every subject's sums stored.
  let partials = sweep.partials()?.len();

  for fold in 0..sweep.folds() {
    sweep.fold(fold)?.fit(&fit.clone().per_of(Per::Subject))?;
  }

  assert_eq!((sweep.prepared(), sweep.partials()?.len()), (distinct, partials));

  Ok(())
}

#[test]
fn a_pooled_zscore_is_one_pass_over_the_pool_and_stores_no_partial() -> TestResult {
  let sweep = Sweep::new(TWELVE, Protocol::Loso)?;
  let fit = Fit::zscore();
  let mut summed = 0;

  for fold in 0..sweep.folds() {
    let frame = sweep.fold(fold)?;

    let before = sweep.prepared();
    let fitted = frame.fit(&fit)?;
    summed += sweep.prepared() - before;

    // The reference sums the pool again, so it is left out of the count.
    let (key, expected) = from_samples(&frame, &fit)?;

    assert_eq!(fitted.key(), key, "fold {fold}");
    assert_eq!(published(&sweep.store, &fitted)?, expected, "fold {fold}");
  }

  // Every fold sums its own pool: each epoch once for every fold it trains in.
  let (_, per_fold) = seen(&sweep, &fit)?;

  assert_eq!(summed, per_fold);
  assert_eq!(sweep.partials()?, []);

  Ok(())
}

// A pooled alignment's sums are merged from its subjects' partials, so their bits differ from one pass over its epochs in
// chunk order; this bounds by how much, relative to the largest magnitude of each set of sums or parameters.
/// How far a pooled fit merged from its subjects' partials may be from one pass over its epochs.
const POOLED_TOLERANCE: f64 = 1e-12;

/// Twelve readers of 24 channels: wide enough that an alignment's covariance mixes many sums.
fn wide(store: &Store, id: &str) -> Result<Key, IrError> {
  testing::cohort(
    store,
    id,
    CohortSize {
      subjects: 12,
      channels: 24,
      ..CohortSize::SMALL
    },
  )
}

/// Fixations of twelve readers on 24 channels.
const WIDE: Shape = Shape {
  name: "wide",
  build: wide,
  anchor: EventKind::Fixation,
  unit: EventKind::Sentence,
};

/// The largest difference between `found` and `expected`, relative to the largest magnitude in `expected`.
fn relative(found: &[f64], expected: &[f64]) -> f64 {
  let scale = expected.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
  let worst = found
    .iter()
    .zip(expected)
    .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));

  if scale == 0.0 { worst } else { worst / scale }
}

#[test]
fn a_pooled_fit_merged_from_its_subjects_is_within_the_tolerance_of_one_pass() -> TestResult {
  let fits = [
    Fit::new(Transform::Euclidean { shrinkage: 0.3 }, &Role::ALL, Per::Pool),
    Fit::new(
      Transform::Euclidean { shrinkage: 0.0 },
      &[Role::Train, Role::Validation],
      Per::Pool,
    ),
    Fit::new(Transform::Euclidean { shrinkage: 0.1 }, &[Role::Train], Per::Pool),
  ];

  let mut worst = 0.0_f64;

  for shape in [TRIALS, TWELVE, WIDE] {
    let sweep = Sweep::new(shape, Protocol::Loso)?;

    for fold in 0..sweep.folds() {
      let frame = sweep.fold(fold)?;

      for fit in &fits {
        let (rows, _) = frame.fitted_rows(fit);
        let width = frame.channels().len();
        let one_pass = sum_groups(&frame, fit.transform(), &[rows.as_slice()])?;
        let merged = pooled_from_samples(&frame, fit.transform(), &rows)?;

        let (mean, matrix) = parameters(&one_pass[0], fit.transform(), width);
        let (found_mean, found_matrix) = parameters(&merged, fit.transform(), width);

        // What the pool counted is exact either way: only the order of the additions moved.
        assert_eq!(
          (merged.epochs, merged.rows, merged.skipped, &merged.count),
          (
            one_pass[0].epochs,
            one_pass[0].rows,
            one_pass[0].skipped,
            &one_pass[0].count
          ),
          "{} fold {fold} {fit:?}",
          shape.name
        );

        // The sums, for every fit.
        for (found, expected) in [(&merged.mean, &one_pass[0].mean), (&merged.second, &one_pass[0].second)] {
          let off = relative(found, expected);

          assert!(
            off <= POOLED_TOLERANCE,
            "{} fold {fold} {fit:?}: sums off by {off:e}",
            shape.name
          );
          worst = worst.max(off);
        }

        // The parameters, wherever they are well conditioned. An alignment without shrinkage inverts the trials'
        // covariance, whose channels agree to seven digits, so its inverse root amplifies a last-bit difference of
        // the sums above about 1e11: that is the fixture's conditioning, not the merge.
        if fit.transform() == (Transform::Euclidean { shrinkage: 0.0 }) {
          continue;
        }

        for (found, expected) in [(&found_mean, &mean), (&found_matrix, &matrix)] {
          let off = relative(found, expected);

          assert!(
            off <= POOLED_TOLERANCE,
            "{} fold {fold} {fit:?}: parameters off by {off:e}",
            shape.name
          );
          worst = worst.max(off);
        }
      }
    }
  }

  assert!(
    worst > 0.0,
    "the bits did move: the tolerance is what keeps the change honest"
  );

  Ok(())
}

#[test]
fn a_corrupt_partial_is_refused() -> TestResult {
  let scratch = testing::tempdir()?;
  let dir = scratch.path();

  let report = serde_json::json!({
    "subject": "S1",
    "moments": "channel",
    "channels": 2,
    "epochs": 1,
    "rows": 3,
    "skipped": 0,
  });

  std::fs::write(dir.join(PARTIAL_REPORT), serde_json::to_vec(&report)?)?;
  NpyWriter::write_vec(dir, PARTIAL_COUNT, &[3_u64, 3])?;
  NpyWriter::write_vec(dir, PARTIAL_MEAN, &[1.0_f64, 2.0])?;
  NpyWriter::write_vec(dir, PARTIAL_SECOND, &[0.5_f64, 0.25])?;

  let whole = read_partial(dir, Moments::Channel, 2)?;

  assert_eq!(
    (whole.epochs, whole.rows, whole.count, whole.mean),
    (1, 3, vec![3, 3], vec![1.0, 2.0])
  );

  // Another kind or another channel count is refused, as is a file short of values.
  assert!(matches!(
    read_partial(dir, Moments::Covariance, 2),
    Err(ViewError::Ir(_))
  ));
  assert!(matches!(read_partial(dir, Moments::Channel, 3), Err(ViewError::Ir(_))));

  NpyWriter::write_vec(dir, PARTIAL_MEAN, &[1.0_f64])?;

  assert!(matches!(read_partial(dir, Moments::Channel, 2), Err(ViewError::Ir(_))));

  Ok(())
}

#[test]
fn the_names_of_policy_containment_per_and_measure_are_their_stored_spellings() -> TestResult {
  use crate::{Containment, Measure, Policy};

  assert_eq!(
    serde_json::to_string(&Policy::ALL)?,
    r#"["all","first","largest","concat"]"#
  );
  assert_eq!(Policy::NAMES, ["all", "first", "largest", "concat"]);
  assert_eq!(serde_json::to_string(&Containment::ALL)?, r#"["exclude","keep"]"#);
  assert_eq!(Containment::NAMES, ["exclude", "keep"]);
  assert_eq!(serde_json::to_string(&Per::ALL)?, r#"["pool","subject"]"#);
  assert_eq!(Per::NAMES, ["pool", "subject"]);
  assert_eq!(serde_json::to_string(&Measure::ALL)?, r#"["amplitude","power"]"#);
  assert_eq!(Measure::NAMES, ["amplitude", "power"]);

  Ok(())
}

/// A digest of an artifact's files: each name, length and bytes, in name order.
fn files_digest(files: &Files) -> String {
  let mut hasher = blake3::Hasher::new();

  for (name, bytes) in files {
    hasher.update(name.as_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
  }

  hasher.finalize().to_hex().to_string()
}

// Written on this fixture (the trial cohort, LOSO by trial, fold 0) by the code that last bumped `FIT_VERSION` to 3,
// the first two pinned again under the current lock: the fixture is keyed by the whole lock (`Producer::built_in`),
// so these move with any change of `Cargo.lock`. A fit whose bytes have not moved since must keep both.
/// Each fit's key and files digest as that code stored them.
const STORED: [(&str, &str, &str); 3] = [
  (
    "zscore",
    "2816e1ffc5b44dc83a4c3acd8a02b661634eb5e8c53ff11b4e4e2a0bb6a16256",
    "6801a42690b7d1bb2de55d28e0f012a3a16871e5fd0af08f32fff0ab15d9e10f",
  ),
  (
    "per-subject alignment",
    "4bcc4d06847d068ada036d271feb101c64732a26592d03d42a8498e109716a02",
    "52d925e94756dc32b728b8cb8b9e63bef6a13712d36d192a5487eac43d7a34cf",
  ),
  (
    "pooled alignment",
    "c6f48814100eab878ee59abf611465f858a4f9a2dd73a250ec2df9a05b6f1fff",
    "314f6cfd85b63cd6f7108a1b7f1e421211b561cc8419fd6f93b37bb233af09b7",
  ),
];

#[test]
fn only_a_pooled_alignment_is_re_keyed_and_every_other_fit_keeps_its_stored_key_and_bytes() -> TestResult {
  let sweep = Sweep::new(TRIALS, Protocol::Loso)?;
  let frame = sweep.fold(0)?;
  let pooled = Fit::new(Transform::Euclidean { shrinkage: 0.1 }, &[Role::Train], Per::Pool);

  let fits = [Fit::zscore(), Fit::euclidean(0.1), pooled];
  let mut found = Vec::with_capacity(fits.len());

  for fit in &fits {
    let fitted = frame.fit(fit)?;

    found.push((
      fit.version(),
      fitted.key().to_string(),
      files_digest(&published(&sweep.store, &fitted)?),
    ));
  }

  for ((name, key, bytes), (version, found_key, found_bytes)) in STORED.iter().zip(&found).take(2) {
    assert_eq!(*version, FIT_VERSION, "{name}");
    assert_eq!(
      (found_key.as_str(), found_bytes.as_str()),
      (*key, *bytes),
      "{name} keeps its key and bytes"
    );
  }

  let (name, key, _) = STORED[2];
  let (version, found_key, _) = &found[2];

  assert_eq!(*version, POOLED_ALIGNMENT_VERSION, "{name}");
  assert_ne!(
    found_key, key,
    "a {name} merges partials, so it never serves the old one-pass bytes"
  );

  Ok(())
}
