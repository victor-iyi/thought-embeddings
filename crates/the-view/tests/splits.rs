//! Splits over the synthetic `readers` dataset: every protocol's promises, asserted from the tables and the texts, not
//! from the folds' own counts.
//!
//! `readers`: subjects S1 to S6, each in `read` (stimuli 0..4) and `listen` (2..6), one sentence per stimulus with
//! EEG; an aggregate `read` recording; S1's `read` recording has one more sentence, without text; S2's `listen` one
//! more, of stimulus 5, without samples. Stimuli 0 and 1 are near-duplicates.

use std::collections::{BTreeMap, BTreeSet};

use the_ir::layout::event_text;
use the_ir::{ContentId, EventKind, Level};
use the_store::{Outcome, Store};
use the_view::{Fold, Protocol, Role, Skipped, Split, Splits, View, ViewError, testing};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A store in a fresh directory, with `readers`, `trials` and `reading` built and pinned.
fn store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::readers(&store, "readers")?;
  testing::trials(&store, "trials")?;
  testing::reading(&store, "reading")?;

  Ok((root, store))
}

/// What a fold's roles hold, read from the tables and the recordings.
#[derive(Debug, Default)]
struct Seen {
  /// Subjects per role.
  subjects: BTreeMap<Role, BTreeSet<String>>,
  /// Content ids per role (no text left out).
  stimuli: BTreeMap<Role, BTreeSet<u64>>,
  /// Tasks per role.
  tasks: BTreeMap<Role, BTreeSet<String>>,
  /// Units per role.
  units: BTreeMap<Role, usize>,
}

/// What fold `fold` of `splits` holds, per role.
fn seen(view: &View<'_>, splits: &Splits, fold: usize) -> Result<Seen, Box<dyn std::error::Error>> {
  let index = view.dataset().index();
  let mut seen = Seen::default();

  for role in Role::ALL {
    for (position, event) in splits.units(fold, role) {
      let entry = &index.recordings[position];
      let recording = view.dataset().recording(view.store(), entry)?;
      let text = recording.event_texts()?[usize::try_from(event)?][event_text::TEXT];
      seen.subjects.entry(role).or_default().insert(entry.id.subject.clone());
      seen.tasks.entry(role).or_default().insert(entry.id.task.clone());

      if text != 0 {
        seen.stimuli.entry(role).or_default().insert(text);
      }

      *seen.units.entry(role).or_default() += 1;
    }
  }

  Ok(seen)
}

/// The fold's subjects in `role`.
fn subjects(seen: &Seen, role: Role) -> BTreeSet<String> {
  seen.subjects.get(&role).cloned().unwrap_or_default()
}

/// The fold's stimuli in `role`.
fn stimuli(seen: &Seen, role: Role) -> BTreeSet<u64> {
  seen.stimuli.get(&role).cloned().unwrap_or_default()
}

/// The subjects S1 to S6 without `held_out` and `validation`.
fn trainers(fold: &Fold) -> BTreeSet<String> {
  (1..=6)
    .map(|n| format!("S{n}"))
    .filter(|s| *s != fold.held_out && !fold.validation.contains(s))
    .collect()
}

/// Stimulus `s`'s content id.
fn id(s: usize) -> u64 {
  ContentId::of(Level::Sentence, testing::STIMULI[s]).0
}

#[test]
fn loso_holds_each_subject_out_and_two_named_others_validate() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "readers")?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  assert_eq!(splits.folds().len(), 6);

  for (f, fold) in splits.folds().iter().enumerate() {
    assert_eq!(fold.held_out, format!("S{}", f + 1), "folds in subject order");
    assert_eq!(fold.validation.len(), 2);
    assert!(!fold.validation.contains(&fold.held_out));

    let seen = seen(&view, &splits, f)?;
    assert_eq!(subjects(&seen, Role::Test), BTreeSet::from([fold.held_out.clone()]));

    assert_eq!(
      subjects(&seen, Role::Validation),
      fold.validation.iter().cloned().collect()
    );

    assert_eq!(subjects(&seen, Role::Train), trainers(fold));

    // Each subject has 8 sentences with EEG (4 per task), S1 one more; the aggregate recording's 4 and S2's sentence
    // without samples are in no role.
    let extra = usize::from(fold.held_out == "S1");
    assert_eq!(seen.units.get(&Role::Test).copied(), Some(8 + extra));
    assert_eq!(splits.members(f).role(Role::Test).len(), 8 + extra);
    assert_eq!(fold.excluded.get("aggregate recording: no subject"), Some(&4));
    assert_eq!(fold.excluded.get("no neural samples"), Some(&1));
    assert_eq!(fold.units.iter().sum::<u64>(), 49, "6 subjects x 8 + 1");
  }

  // The seed alone decides; the same seed decides the same.
  let again = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  assert_eq!((again.outcome(), again.folds()), (Outcome::Hit, splits.folds()));

  let reseeded = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence).seed(1))?;

  assert_ne!(
    reseeded.folds().iter().map(|f| &f.validation).collect::<Vec<_>>(),
    splits.folds().iter().map(|f| &f.validation).collect::<Vec<_>>(),
    "another seed names other validation subjects"
  );

  Ok(())
}

#[test]
fn loso_stimulus_never_trains_on_a_held_out_stimulus_and_counts_near_duplicates() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "readers")?;
  let splits = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence))?;

  for (f, fold) in splits.folds().iter().enumerate() {
    let seen = seen(&view, &splits, f)?;
    let test = stimuli(&seen, Role::Test);

    // Each subject has 6 distinct stimuli with text and samples: half held out.
    assert_eq!(test.len(), 3, "fold {f}");

    let training: BTreeSet<u64> = stimuli(&seen, Role::Train)
      .union(&stimuli(&seen, Role::Validation))
      .copied()
      .collect();

    assert!(test.is_disjoint(&training), "fold {f}: a test stimulus in training");
    assert_eq!(subjects(&seen, Role::Test), BTreeSet::from([fold.held_out.clone()]));

    assert_eq!(
      fold.excluded.get("no text to place by stimulus"),
      Some(&1),
      "S1's sentence without text"
    );

    // Stimuli 0 and 1 are near-duplicates: with one held out, the other is left out of training too, and counted.
    let pair = u64::from(test.contains(&id(0)) != test.contains(&id(1)));
    assert_eq!(fold.near_duplicates, pair, "fold {f}");

    let near_test = test.contains(&id(0)) || test.contains(&id(1));

    assert!(
      !near_test || !(training.contains(&id(0)) || training.contains(&id(1))),
      "fold {f}: a near-duplicate of a test stimulus in training"
    );
  }

  Ok(())
}

#[test]
fn transfer_task_trains_on_one_task_and_scores_every_task_reporting_overlap() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "readers")?;
  let splits = view.splits(&Split::new(Protocol::TransferTask, EventKind::Sentence))?;

  assert_eq!(splits.folds().len(), 12, "6 subjects x 2 tasks");

  for (f, fold) in splits.folds().iter().enumerate() {
    let task = fold.task.clone().ok_or("a transfer fold names its task")?;
    let seen = seen(&view, &splits, f)?;

    assert_eq!(seen.tasks.get(&Role::Train), Some(&BTreeSet::from([task.clone()])));

    assert_eq!(
      seen.tasks.get(&Role::Validation),
      Some(&BTreeSet::from([task.clone()])),
      "validators too"
    );

    assert_eq!(
      seen.tasks.get(&Role::Test),
      Some(&BTreeSet::from(["listen".to_owned(), "read".to_owned()]))
    );

    assert_eq!(
      subjects(&seen, Role::Validation),
      fold.validation.iter().cloned().collect(),
      "both named validators validate"
    );

    // read presents stimuli 0..4 and listen 2..6: two shared each way, and a task overlaps itself fully.
    let other = if task == "read" { "listen" } else { "read" };
    let (cross, own) = (&fold.overlap[other], &fold.overlap[&task]);

    assert_eq!(
      (cross.exact, cross.normalized, cross.near, cross.novel),
      (2, 2, 0, false),
      "fold {f}"
    );

    assert_eq!((own.exact, own.normalized, own.novel), (4, 4, false), "fold {f}");
  }

  Ok(())
}

#[test]
fn transfer_validators_did_the_training_task_when_a_subject_skipped_one() -> TestResult {
  let (_root, store) = store()?;
  testing::partial_readers(&store, "partial")?;

  let view = View::open(&store, "partial")?;
  let splits = view.splits(&Split::new(Protocol::TransferTask, EventKind::Sentence))?;

  assert_eq!(splits.folds().len(), 12, "6 subjects x 2 tasks, none skipped");
  assert_eq!(splits.skipped(), []);

  for (f, fold) in splits.folds().iter().enumerate() {
    let seen = seen(&view, &splits, f)?;

    assert_eq!(
      subjects(&seen, Role::Validation),
      fold.validation.iter().cloned().collect(),
      "fold {f}"
    );

    if fold.task.as_deref() == Some("listen") {
      assert!(
        !fold.validation.contains(&"S6".to_owned()),
        "fold {f}: S6 never listened"
      );
    }

    if fold.held_out == "S6" {
      assert_eq!(seen.tasks.get(&Role::Test), Some(&BTreeSet::from(["read".to_owned()])));
    }
  }

  Ok(())
}

#[test]
fn a_relowering_that_changes_no_unit_leaves_the_split_a_hit() -> TestResult {
  let (_root, store) = store()?;
  testing::shifted_readers(&store, "shifted")?;

  let spec = Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence);
  let plain = View::open(&store, "readers")?.splits(&spec)?;
  let before = store.keys()?.len();
  let shifted = View::open(&store, "shifted")?.splits(&spec)?;

  assert_eq!(
    store.keys()?.len(),
    before + 1,
    "the units were built again, the split was not"
  );

  assert_eq!(
    (shifted.outcome(), shifted.key()),
    (Outcome::Hit, plain.key()),
    "other extents, the same units"
  );

  Ok(())
}

#[test]
fn enrollment_calibrates_on_stimuli_it_never_scores() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "readers")?;
  let splits = view.splits(&Split::new(Protocol::Enrollment { percent: 50 }, EventKind::Sentence))?;

  for (f, fold) in splits.folds().iter().enumerate() {
    let seen = seen(&view, &splits, f)?;
    let (calibration, test) = (stimuli(&seen, Role::Calibration), stimuli(&seen, Role::Test));

    assert_eq!(calibration.len(), 3, "fold {f}");
    assert!(calibration.is_disjoint(&test));

    assert_eq!(
      subjects(&seen, Role::Calibration),
      BTreeSet::from([fold.held_out.clone()])
    );

    assert_eq!(subjects(&seen, Role::Train), trainers(fold));

    // Stimuli 0 and 1 are near-duplicates: with one calibrating, the other is not scored, and counted.
    let pair = u64::from(calibration.contains(&id(0)) != calibration.contains(&id(1)));
    assert_eq!(fold.near_duplicates, pair, "fold {f}");
    assert_eq!(test.len() as u64, 3 - pair, "fold {f}");

    let near_calibration = calibration.contains(&id(0)) || calibration.contains(&id(1));

    assert!(
      !near_calibration || !(test.contains(&id(0)) || test.contains(&id(1))),
      "fold {f}"
    );
  }

  Ok(())
}

#[test]
fn a_split_is_the_same_on_one_thread_as_on_every_core() -> TestResult {
  let build = |threads: usize| -> Result<(Vec<Fold>, Vec<u32>), Box<dyn std::error::Error>> {
    let (_root, store) = store()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

    let built: Result<(Vec<Fold>, Vec<u32>), ViewError> = pool.install(|| {
      let view = View::open(&store, "readers")?;
      let splits = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence).seed(3))?;

      let members = (0..splits.folds().len())
        .flat_map(|f| {
          let members = splits.members(f);
          Role::ALL.map(|role| members.role(role).to_vec())
        })
        .flatten()
        .collect();

      Ok((splits.folds().to_vec(), members))
    });

    Ok(built?)
  };

  assert_eq!(build(1)?, build(8)?);

  Ok(())
}

#[test]
fn too_few_subjects_a_missing_capability_or_unit_or_a_bad_share_are_refused_before_any_work() -> TestResult {
  let (_root, store) = store()?;
  let before = store.keys()?.len();
  let trials = View::open(&store, "trials")?;

  assert!(matches!(
    trials.splits(&Split::new(Protocol::Loso, EventKind::Trial)),
    Err(ViewError::Request(_))
  ));

  let reading = View::open(&store, "reading")?;

  assert!(matches!(
    reading.splits(&Split::new(Protocol::TransferTask, EventKind::Sentence)),
    Err(ViewError::Unmet { .. })
  ));

  let readers = View::open(&store, "readers")?;

  assert!(matches!(
    readers.splits(&Split::new(Protocol::Loso, EventKind::Trial)),
    Err(ViewError::Request(_))
  ));

  for percent in [0, 100] {
    let refused = readers.splits(&Split::new(Protocol::LosoStimulus { percent }, EventKind::Sentence));
    assert!(matches!(refused, Err(ViewError::Request(_))), "{percent}%");
  }

  assert_eq!(store.keys()?.len(), before, "nothing was published");

  Ok(())
}

#[test]
fn the_last_fold_asked_for_is_kept_and_only_it() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "readers")?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  let first = splits.members(0);

  assert!(
    std::sync::Arc::ptr_eq(&first, &splits.members(0)),
    "asked again: the same members"
  );

  let second = splits.members(1);

  assert!(
    !std::sync::Arc::ptr_eq(&first, &splits.members(0)),
    "another fold replaced it"
  );

  assert_eq!(*first, *splits.members(0), "derived again, the same");
  assert_ne!(first.role(Role::Test), second.role(Role::Test));
  assert!(splits.members(99).role(Role::Train).is_empty(), "no such fold");

  Ok(())
}

#[test]
fn a_subject_without_samples_is_skipped_per_cell_and_text_twins_are_held_out_together() -> TestResult {
  let (_root, store) = store()?;
  testing::odd_readers(&store, "odd")?;

  let view = View::open(&store, "odd")?;
  let loso = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  assert_eq!(loso.folds().len(), 6);

  assert_eq!(
    loso.skipped(),
    [Skipped {
      held_out: "S7".into(),
      task: None,
      reason: "no sentence units with neural samples".into(),
    }]
  );

  let transfer = view.splits(&Split::new(Protocol::TransferTask, EventKind::Sentence))?;

  let cells: Vec<(&str, Option<&str>)> = transfer
    .skipped()
    .iter()
    .map(|s| (s.held_out.as_str(), s.task.as_deref()))
    .collect();

  assert_eq!(cells, [("S7", Some("listen")), ("S7", Some("read"))], "one per cell");

  let twin = |i: usize| ContentId::of(Level::Sentence, testing::TWINS[i]).0;
  let mut exercised = 0;

  for seed in 0..4 {
    let splits = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence).seed(seed))?;

    for (f, fold) in splits.folds().iter().enumerate() {
      let seen = seen(&view, &splits, f)?;
      let test = stimuli(&seen, Role::Test);

      let training: BTreeSet<u64> = stimuli(&seen, Role::Train)
        .union(&stimuli(&seen, Role::Validation))
        .copied()
        .collect();

      for (held, other) in [(0, 1), (1, 0)] {
        if test.contains(&twin(held)) {
          exercised += 1;

          assert!(
            !training.contains(&twin(other)),
            "seed {seed} fold {f}: a text twin trains"
          );

          // Stimuli 0 and 1 count once when one of them is held out; the text twin counts once more.
          let pair = u64::from(test.contains(&id(0)) != test.contains(&id(1)));

          assert_eq!(
            fold.near_duplicates,
            pair + 1,
            "seed {seed} fold {f}: the twin is counted"
          );
        }
      }
    }
  }

  assert!(exercised > 0, "some fold held a twin out");

  Ok(())
}

#[test]
fn splits_and_members_asked_for_from_parallel_loops_finish() -> TestResult {
  use rayon::prelude::*;

  // Each round builds into a fresh store, so the builds themselves run inside the loop; a lock held across parallel
  // work would hang a round, and the timeout turns that into a failure.
  let (sender, receiver) = std::sync::mpsc::channel();

  std::thread::spawn(move || {
    let run = || -> Result<(), String> {
      let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .map_err(|e| e.to_string())?;

      for _ in 0..6 {
        let (_root, store) = store().map_err(|e| e.to_string())?;

        pool.install(|| -> Result<(), String> {
          let view = View::open(&store, "readers").map_err(|e| e.to_string())?;

          let protocols = [
            Protocol::Loso,
            Protocol::LosoStimulus { percent: 50 },
            Protocol::TransferTask,
            Protocol::Enrollment { percent: 50 },
          ];

          let all: Vec<Splits> = protocols
            .par_iter()
            .map(|&p| {
              view
                .splits(&Split::new(p, EventKind::Sentence))
                .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;

          for splits in &all {
            let counted: Vec<u64> = (0..splits.folds().len())
              .into_par_iter()
              .map(|f| splits.members(f).role(Role::Test).len() as u64)
              .collect();

            let expected: Vec<u64> = splits.folds().iter().map(|f| f.units[Role::Test.index()]).collect();

            if counted != expected {
              return Err(format!("members {counted:?}, counts {expected:?}"));
            }
          }

          Ok(())
        })?;
      }

      Ok(())
    };

    let _ = sender.send(run());
  });

  let outcome = receiver
    .recv_timeout(std::time::Duration::from_secs(120))
    .map_err(|_| "hung: a lock held across parallel work")?;

  Ok(outcome?)
}
