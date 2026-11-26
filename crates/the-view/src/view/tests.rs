//! Tests of a `View`: its kept tables, its recording opens and its prefetch.

use std::collections::BTreeMap;
use std::path::Path;

use the_ir::EventKind;
use the_store::{Claim, Claimed, DirTier, Manifest, Outcome, StoreError, Tier};

use super::*;
use crate::testing::{self, CohortSize};
use crate::{Basis, Epoch, Fit, Frame, Per, Protocol, Reference, Role, Signal, Split, Transform};

/// What a test returns: any error fails it.
type TestResult = Result<(), Failure>;

/// Any error, sendable between threads.
type Failure = Box<dyn std::error::Error + Send + Sync>;

/// Runs `work` inside a pool of one thread and inside the default pool, and returns both results.
fn in_both_pools<R: Send>(work: impl Fn() -> R + Sync) -> Result<[R; 2], rayon::ThreadPoolBuildError> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  Ok([one.install(&work), work()])
}

/// The calls a [`Counted`] tier was asked, by method, each with the key it named when it named one.
type Calls = Arc<Mutex<Vec<(&'static str, Option<Key>)>>>;

/// A tier over a folder that forwards every call to it and records each one, by method and key.
#[derive(Debug, Clone)]
struct Counted {
  /// The tier asked.
  inner: Arc<DirTier>,
  /// Every call so far.
  calls: Calls,
}

impl Counted {
  /// A counting tier over the folder `drive`.
  fn over(drive: &Path) -> Result<Self, StoreError> {
    Ok(Self {
      inner: Arc::new(DirTier::open(drive)?),
      calls: Arc::default(),
    })
  }

  /// Records one call.
  fn note(&self, method: &'static str, key: Option<Key>) {
    self
      .calls
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .push((method, key));
  }

  /// Every call so far, sorted, so calls made side by side compare by what was asked.
  fn sorted(&self) -> Vec<(&'static str, Option<Key>)> {
    let mut calls = self.calls.lock().unwrap_or_else(PoisonError::into_inner).clone();
    calls.sort_unstable_by_key(|(method, key)| (*method, key.map(|key| key.to_string())));

    calls
  }

  /// Forgets every call so far.
  fn clear(&self) {
    self.calls.lock().unwrap_or_else(PoisonError::into_inner).clear();
  }

  /// The calls of `methods` that named one of `keys`.
  fn on(&self, methods: &[&str], keys: &[Key]) -> usize {
    self
      .calls
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .iter()
      .filter(|(method, key)| methods.contains(method) && key.is_some_and(|key| keys.contains(&key)))
      .count()
  }
}

impl Tier for Counted {
  fn describe(&self) -> String {
    self.inner.describe()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.note("has", Some(*key));
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.note("manifest", Some(*key));
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.note("fetch", Some(*key));
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.note("publish", Some(manifest.key));
    self.inner.publish(manifest, dir)
  }

  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.note("replace", Some(manifest.key));
    self.inner.replace(manifest, dir)
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.note("manifest_bytes", Some(*key));
    self.inner.manifest_bytes(key)
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    for key in keys {
      self.note("manifests", Some(*key));
    }

    self.inner.manifests(keys)
  }

  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    self.note("fetch_hashed", Some(*key));
    self.inner.fetch_hashed(key, manifest, dest, cancel)
  }

  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.note("publish_absent", Some(manifest.key));
    self.inner.publish_absent(manifest, dir)
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.note("claim", None);
    self.inner.claim(name, claim)
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    self.note("renew", None);
    self.inner.renew(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    self.note("release", None);
    self.inner.release(name, owner)
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.note("claims", None);
    self.inner.claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.note("request", None);
    self.inner.request(name, request)
  }
}

/// The fetch calls a tier answers with a recording's files.
const FETCHES: [&str; 2] = ["fetch", "fetch_hashed"];

/// A `cohort` dataset of the smallest size written on a machine whose tier is a folder, so the tier holds every
/// recording and the index.
struct Seeded {
  /// The writing machine's store, the tier's folder, and the readers' stores.
  folders: Vec<tempfile::TempDir>,
  /// The tier's folder.
  drive: std::path::PathBuf,
  /// The dataset index artifact's key.
  index: Key,
  /// Each recording's key, in index order.
  recordings: Vec<Key>,
}

impl Seeded {
  /// Writes the dataset.
  fn new() -> Result<Self, Failure> {
    let (writer, drive) = (testing::tempdir()?, testing::tempdir()?);
    let seeding = Store::open(writer.path())?.with_remote(DirTier::open(drive.path())?);
    let index = testing::cohort(&seeding, "cohort", CohortSize::SMALL)?;

    let recordings = View::of_index(&seeding, index)?
      .dataset()
      .index()
      .recordings
      .iter()
      .map(|entry| entry.key)
      .collect();

    Ok(Self {
      drive: drive.path().to_owned(),
      folders: vec![writer, drive],
      index,
      recordings,
    })
  }

  /// A fresh machine's store over the tier, holding the index and the recordings at `local`, and its counting tier
  /// with no call counted yet.
  fn reader(&mut self, local: &[usize]) -> Result<(Store, Counted), Failure> {
    let folder = testing::tempdir()?;
    let tier = Counted::over(&self.drive)?;
    let store = Store::open(folder.path())?.with_remote(tier.clone());
    self.folders.push(folder);

    View::of_index(&store, self.index)?;

    for &position in local {
      store.get(&self.recordings[position])?.ok_or("on the tier")?;
    }

    tier.clear();

    Ok((store, tier))
  }
}

#[test]
fn opened_tables_are_kept_up_to_a_bound_and_the_least_recently_used_goes_first() -> Result<(), ViewError> {
  let kept: Opened<usize, usize> = Opened::new();
  let opens = std::cell::Cell::new(0);

  let open = |key: usize| {
    kept.get_or_open(&key, || {
      opens.set(opens.get() + 1);

      Ok(key * 10)
    })
  };

  for key in 0..Opened::<usize, usize>::KEPT {
    assert_eq!(*open(key)?, key * 10);
  }

  assert!(
    Arc::ptr_eq(&open(0)?, &open(0)?),
    "asked again: the same tables, not opened again"
  );

  assert_eq!(opens.get(), Opened::<usize, usize>::KEPT);

  // One more than the bound: key 1 is now the least recently used (key 0 was just asked for) and is dropped.
  open(1000)?;

  assert_eq!(
    kept.held.lock().unwrap_or_else(PoisonError::into_inner).len(),
    Opened::<usize, usize>::KEPT
  );

  open(0)?;
  assert_eq!(opens.get(), Opened::<usize, usize>::KEPT + 1, "key 0 was kept");

  open(1)?;

  assert_eq!(
    opens.get(),
    Opened::<usize, usize>::KEPT + 2,
    "key 1 was dropped and is opened again"
  );

  let failed = kept.get_or_open(&77, || Err(ViewError::Request("no".into())));

  assert!(
    failed.is_err() && kept.find(&77).is_none(),
    "a failed open keeps nothing"
  );

  Ok(())
}

#[test]
fn a_narrowed_view_opens_each_recording_once() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cohort(&store, "cohort", CohortSize::SMALL)?;

  let view = View::open(&store, "cohort")?.tasks(&["read"])?;
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;
  view.masks(&epochs, EventKind::Sentence)?;
  view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  println!("recording opens: {}", view.recording_opens());
  assert_eq!(
    view.recording_opens(),
    CohortSize::SMALL.recordings(),
    "each of the 8 recordings opened once"
  );

  let (first, again) = (view.every_recording()?, view.every_recording()?);

  assert_eq!(first.len(), CohortSize::SMALL.recordings());
  assert!(
    first.iter().zip(&again).all(|(a, b)| Arc::ptr_eq(a, b)),
    "kept in their slots"
  );
  assert_eq!(
    view.recording_opens(),
    CohortSize::SMALL.recordings(),
    "and not opened again"
  );

  Ok(())
}

#[test]
fn prefetch_fetches_only_what_the_local_store_lacks_in_index_order() -> TestResult {
  let mut seeded = Seeded::new()?;
  let local = [1, 4];

  let (store, tier) = seeded.reader(&local)?;
  let rows = View::of_index(&store, seeded.index)?.prefetch(&Cancel::new())?;

  assert_eq!(rows, vec![true; CohortSize::SMALL.recordings()]);
  assert_eq!(
    tier.on(&FETCHES, &local.map(|at| seeded.recordings[at])),
    0,
    "a local recording asks nothing"
  );

  // A twin machine asks the store for the absent recordings itself: the same rows, the same calls.
  let (twin, twin_tier) = seeded.reader(&local)?;
  let absent: Vec<usize> = (0..seeded.recordings.len()).filter(|at| !local.contains(at)).collect();
  let keys: Vec<Key> = absent.iter().map(|&at| seeded.recordings[at]).collect();
  let twin_rows = twin.prefetch(&keys, &Cancel::new())?;

  assert_eq!(absent.iter().map(|&at| rows[at]).collect::<Vec<_>>(), twin_rows);
  assert_eq!(tier.sorted(), twin_tier.sorted());
  assert!(tier.on(&FETCHES, &keys) >= keys.len(), "each absent recording fetched");

  Ok(())
}

#[test]
fn after_a_prefetch_a_cold_build_makes_no_fetch_call() -> TestResult {
  let mut seeded = Seeded::new()?;

  let builds = |view: &View| -> Result<(), ViewError> {
    let epochs = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;
    view.masks(&epochs, EventKind::Sentence)?;
    view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
    view.frame(&epochs, &Signal::default().rate(250.0))?;

    Ok(())
  };

  let (store, tier) = seeded.reader(&[])?;
  let view = View::of_index(&store, seeded.index)?.tasks(&["read"])?;

  view.prefetch(&Cancel::new())?;
  tier.clear();
  builds(&view)?;

  assert_eq!(tier.on(&FETCHES, &seeded.recordings), 0, "every recording was local");

  // Without the prefetch, the same builds fetch recordings themselves.
  let (store, tier) = seeded.reader(&[])?;
  builds(&View::of_index(&store, seeded.index)?.tasks(&["read"])?)?;

  assert!(
    tier.on(&FETCHES, &seeded.recordings) >= 1,
    "a build fetched a recording"
  );

  Ok(())
}

#[test]
fn a_second_prefetch_makes_no_tier_call() -> TestResult {
  let mut seeded = Seeded::new()?;
  let (store, tier) = seeded.reader(&[0])?;
  let view = View::of_index(&store, seeded.index)?;

  view.prefetch(&Cancel::new())?;
  tier.clear();

  assert_eq!(
    view.prefetch(&Cancel::new())?,
    vec![true; CohortSize::SMALL.recordings()]
  );
  assert_eq!(tier.sorted(), []);

  Ok(())
}

#[test]
fn prefetch_without_a_tier_makes_no_tier_call_and_reports_presence() -> TestResult {
  let mut seeded = Seeded::new()?;
  let (store, tier) = seeded.reader(&[0, 2])?;
  let view = View::of_index(&store.without_tier(), seeded.index)?;

  let rows = view.prefetch(&Cancel::new())?;
  let expected: Vec<bool> = (0..CohortSize::SMALL.recordings())
    .map(|at| at == 0 || at == 2)
    .collect();

  assert_eq!(rows, expected);
  assert_eq!(tier.sorted(), []);

  Ok(())
}

#[test]
fn a_cancelled_prefetch_returns_cancelled() -> TestResult {
  let mut seeded = Seeded::new()?;
  let (store, tier) = seeded.reader(&[])?;
  let view = View::of_index(&store, seeded.index)?;

  let fired = Cancel::new();
  fired.cancel();

  assert!(matches!(view.prefetch(&fired), Err(ViewError::Cancelled)));
  assert_eq!(tier.on(&FETCHES, &seeded.recordings), 0, "nothing fetched");

  Ok(())
}

/// One fold's legs asked one after another, as a caller without [`View::prepare`] asks them.
fn serial(view: &View, legs: &Legs, fold: Option<usize>, fit: Option<&Fit>) -> Result<Prepared, ViewError> {
  let epochs = view.epochs(&legs.epoch)?;
  let nan = view.nan(&legs.epoch.stream)?;
  let masks = view.masks(&epochs, legs.unit)?;
  let splits = view.splits(&legs.split)?;
  let frame = view.frame(&epochs, &legs.signal)?;

  let frame = match fold {
    Some(fold) => frame.fold(&masks, &splits, fold)?,
    None => frame,
  };

  let fitted = fit.map(|fit| frame.fit(fit)).transpose()?;

  Ok(Prepared {
    epochs,
    nan,
    masks,
    splits,
    frame,
    fitted,
  })
}

/// A dataset to build and the legs asked of it.
struct Legs {
  /// Builds the dataset into a store, pinned as `data`.
  build: fn(&Store, &str) -> Result<Key, the_ir::IrError>,
  /// The epochs.
  epoch: Epoch,
  /// The masks' unit kind, the split's too.
  unit: EventKind,
  /// The split.
  split: Split,
  /// How the frame reads the epochs.
  signal: Signal,
}

/// Cued trials at 1 kHz read at 250 Hz against the average, so every recording is resampled; and the smallest
/// reading cohort at its own rate.
fn both_datasets() -> [Legs; 2] {
  [
    Legs {
      build: testing::trial_cohort,
      epoch: Epoch::new(EventKind::Trial, "eeg"),
      unit: EventKind::Trial,
      split: Split::new(Protocol::Loso, EventKind::Trial),
      signal: Signal::default().reference(Reference::Average).rate(250.0),
    },
    Legs {
      build: |store, id| testing::cohort(store, id, CohortSize::SMALL),
      epoch: Epoch::new(EventKind::Sentence, CohortSize::STREAM),
      unit: EventKind::Sentence,
      split: Split::new(Protocol::Loso, EventKind::Sentence),
      signal: Signal::default(),
    },
  ]
}

/// A fresh store holding `legs`' dataset, and a view of it.
fn fresh(legs: &Legs) -> Result<(tempfile::TempDir, Store, View), Failure> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  (legs.build)(&store, "data")?;
  let view = View::open(&store, "data")?;

  Ok((root, store, view))
}

/// Every artifact of `store` by key, with the content hash its manifest records.
fn outputs(store: &Store) -> Result<BTreeMap<String, Key>, Failure> {
  store
    .keys()?
    .into_iter()
    .map(|key| {
      let manifest = store.manifest(&key)?.ok_or("listed, so published")?;

      Ok((key.to_string(), manifest.output))
    })
    .collect()
}

/// The keys a frame reads, by role.
fn reads(frame: &Frame) -> Vec<(crate::ReadRole, Key)> {
  frame.reads().into_iter().map(|read| (read.role, read.key)).collect()
}

#[test]
fn prepare_equals_serial_legs_by_content_hash() -> TestResult {
  let fits = [
    Fit::zscore(),
    Fit::new(Transform::ZScore, &[Role::Train, Role::Validation], Per::Subject),
  ];

  for legs in both_datasets() {
    for fit in &fits {
      for compared in in_both_pools(|| -> TestResult {
        let (_root, store, view) = fresh(&legs)?;
        let prepared = view.prepare(&legs.epoch, legs.unit, &legs.split, &legs.signal, Some(0), Some(fit))?;

        let (_twin_root, twin, twin_view) = fresh(&legs)?;
        let one_by_one = serial(&twin_view, &legs, Some(0), Some(fit))?;

        assert_eq!(prepared.epochs.key(), one_by_one.epochs.key());
        assert_eq!(prepared.nan.key(), one_by_one.nan.key());
        assert_eq!(prepared.masks.key(), one_by_one.masks.key());
        assert_eq!(prepared.splits.key(), one_by_one.splits.key());
        assert_eq!(prepared.frame.id(), one_by_one.frame.id());
        assert_eq!(reads(&prepared.frame), reads(&one_by_one.frame));

        let (fitted, twin_fitted) = (
          prepared.fitted.ok_or("a fit was asked for")?,
          one_by_one.fitted.ok_or("a fit was asked for")?,
        );

        assert_eq!(fitted.key(), twin_fitted.key());

        // Every artifact, the split units and each resampled recording among them, by key and content.
        assert_eq!(outputs(&store)?, outputs(&twin)?);

        Ok(())
      })? {
        compared?;
      }
    }
  }

  Ok(())
}

#[test]
fn prepare_reports_the_first_failing_leg_in_leg_order() -> TestResult {
  let [legs, _] = both_datasets();
  let (_root, _store, view) = fresh(&legs)?;
  let no_share = Split::new(Protocol::LosoStimulus { percent: 0 }, EventKind::Trial);
  let bad_fit = Fit::euclidean(2.0);
  let unreachable = Signal::default().rate(333.333);

  // The epochs before the split: a stream the dataset lacks.
  let refused = view.prepare(
    &Epoch::new(EventKind::Trial, "nope"),
    legs.unit,
    &no_share,
    &legs.signal,
    None,
    None,
  );
  assert!(matches!(refused, Err(ViewError::NoStream { .. })), "{refused:?}");

  // The split before the fit.
  let refused = view.prepare(&legs.epoch, legs.unit, &no_share, &legs.signal, Some(0), Some(&bad_fit));
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("0%")),
    "{refused:?}"
  );

  // The frame before the fold.
  let refused = view.prepare(&legs.epoch, legs.unit, &legs.split, &unreachable, Some(99), None);
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if !why.contains("fold")),
    "{refused:?}"
  );

  // The fold before the fit.
  let refused = view.prepare(
    &legs.epoch,
    legs.unit,
    &legs.split,
    &legs.signal,
    Some(99),
    Some(&bad_fit),
  );
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("not fold 99")),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn prepare_refuses_a_unit_other_than_the_splits_before_any_work() -> TestResult {
  let [_, legs] = both_datasets();
  let (_root, store, view) = fresh(&legs)?;
  let before = store.keys()?;

  let refused = view.prepare(&legs.epoch, EventKind::Word, &legs.split, &legs.signal, Some(0), None);

  assert!(matches!(refused, Err(ViewError::Request(_))), "{refused:?}");
  assert_eq!(store.keys()?, before, "nothing built");
  assert_eq!(view.recording_opens(), 0, "nothing opened");

  Ok(())
}

#[test]
fn a_warm_prepare_builds_nothing() -> TestResult {
  for legs in both_datasets() {
    let (_root, store, view) = fresh(&legs)?;
    let fit = Fit::zscore();

    view.prepare(&legs.epoch, legs.unit, &legs.split, &legs.signal, Some(0), Some(&fit))?;
    let built = store.keys()?;

    let again =
      View::open(&store, "data")?.prepare(&legs.epoch, legs.unit, &legs.split, &legs.signal, Some(0), Some(&fit))?;

    let outcomes = [
      again.epochs.outcome(),
      again.nan.outcome(),
      again.masks.outcome(),
      again.splits.outcome(),
      again.fitted.ok_or("a fit was asked for")?.outcome(),
    ];

    assert_eq!(outcomes, [Outcome::Hit; 5]);
    assert_eq!(store.keys()?, built, "nothing new in the store");
  }

  Ok(())
}

#[test]
fn no_train_validation_or_fit_leg_of_a_fold_reads_its_held_out_subject() -> TestResult {
  let seen = Fit::new(Transform::ZScore, &[Role::Train, Role::Validation], Per::Subject);

  for (dataset, legs) in both_datasets().into_iter().enumerate() {
    let (_root, _store, view) = fresh(&legs)?;
    let first = view.prepare(&legs.epoch, legs.unit, &legs.split, &legs.signal, Some(0), Some(&seen))?;
    let folds: Vec<usize> = (0..first.splits.folds().len()).collect();
    let whole = view.frame(&first.epochs, &legs.signal)?;

    let through_folds = whole.folds(&first.masks, &first.splits, &folds, Some(&seen))?;

    for fold in folds {
      let prepared = view.prepare(
        &legs.epoch,
        legs.unit,
        &legs.split,
        &legs.signal,
        Some(fold),
        Some(&seen),
      )?;
      let held_out = &prepared.splits.folds()[fold].held_out;
      let folded = &through_folds[fold];

      for (frame, fitted) in [
        (&prepared.frame, prepared.fitted.as_ref()),
        (&folded.frame, folded.fitted.as_ref()),
      ] {
        let fitted = fitted.ok_or("a fit was asked for")?;
        let rows: Vec<u32> = [Role::Train, Role::Validation]
          .iter()
          .flat_map(|&role| frame.role(role).iter().copied())
          .collect();

        assert_ne!(rows, Vec::<u32>::new(), "fold {fold} trains");

        for &row in &rows {
          let subject = frame.subject(row).ok_or("a subject")?;
          assert_ne!(&frame.subjects()[subject as usize], held_out, "fold {fold}, row {row}");
        }

        let groups = &fitted.report().groups;

        assert_eq!(fitted.basis(), Basis::TrainSplit);
        assert!(
          groups.iter().all(|group| group.subject.as_ref() != Some(held_out)),
          "fold {fold}"
        );

        // A fit that read a held-out epoch would count one more than its roles hold.
        if dataset == 0 {
          assert_eq!(
            groups.iter().map(|group| group.epochs).sum::<u64>(),
            rows.len() as u64,
            "fold {fold}"
          );
        }

        assert_eq!(frame.fit(&Fit::zscore())?.basis(), Basis::TrainSplit);

        // Alignment on the held-out subject's own epochs is the enrollment basis, and stays allowed.
        assert_eq!(frame.fit(&Fit::euclidean(0.1))?.basis(), Basis::Enrollment);
      }
    }
  }

  Ok(())
}
