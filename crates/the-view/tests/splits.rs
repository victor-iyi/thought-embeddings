//! Splits over the synthetic `readers` dataset: every protocol's promises, asserted from the tables and the texts, not
//! from the folds' own counts.
//!
//! `readers`: subjects S1 to S6, each in `read` (stimuli 0..4) and `listen` (2..6), one sentence per stimulus with
//! EEG; an aggregate `read` recording; S1's `read` recording has one more sentence, without text; S2's `listen` one
//! more, of stimulus 5, without samples. Stimuli 0 and 1 are near-duplicates.

pub mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use common::{Fixture, Scratch, TestResult, on_threads, scratch, view_outputs, within};
use the_ir::layout::event_text;
use the_ir::{ContentId, EventKind, Level};
use the_store::Outcome;
use the_view::{Fold, Protocol, Role, Skipped, Split, Splits, View, ViewError, testing};

/// The synthetic datasets the splits are tested on, by the id each is pinned under.
const DATASETS: [(&str, Fixture); 3] = [
  ("readers", testing::readers),
  ("trials", testing::trials),
  ("reading", testing::reading),
];

/// A store of [`DATASETS`] in a fresh directory, for a test that counts artifacts or builds more datasets.
fn store() -> Result<Scratch, Box<dyn std::error::Error>> {
  scratch(&DATASETS)
}

/// The store of [`DATASETS`] shared by the tests that only read what views hold.
fn shared() -> Result<Arc<Scratch>, Box<dyn std::error::Error>> {
  common::shared(&DATASETS)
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
fn seen(view: &View, splits: &Splits, fold: usize) -> Result<Seen, Box<dyn std::error::Error>> {
  let index = view.dataset().index();
  let mut seen = Seen::default();

  for role in Role::ALL {
    for (position, event) in splits.units(fold, role) {
      let entry = &index.recordings[position];
      let recording = view.dataset().recording(view.store(), entry)?;
      let text = recording.event_texts()?[usize::try_from(event)?][event_text::TEXT];

      seen
        .subjects
        .entry(role)
        .or_default()
        .insert(entry.id.subject.to_string());
      seen.tasks.entry(role).or_default().insert(entry.id.task.to_string());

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
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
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
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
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
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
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
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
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
  // The folds, every fold's members per role, and the content hash of both artifacts (the units and the split),
  // built in a fresh store on a pool of `threads`.
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = store()?;

    let (folds, members) = on_threads(threads, || -> Result<(Vec<Fold>, Vec<u32>), ViewError> {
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
    })??;

    Ok((folds, members, view_outputs(&store)?))
  };

  let alone = build(1)?;
  let kinds: Vec<&str> = alone.2.iter().map(|(kind, _, _)| kind.as_str()).collect();

  assert_eq!(kinds, ["view.split_units", "view.splits"]);
  assert_eq!(alone, build(8)?);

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
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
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
fn a_subject_left_without_units_by_a_fold_s_held_out_stimuli_does_not_validate_in_it() -> TestResult {
  let (_root, store) = scratch(&[("sparse", testing::sparse_readers)])?;
  let view = View::open(&store, "sparse")?;
  let lone = "S8".to_owned();
  let (mut left_out, mut taking_part) = (0, 0);

  for seed in 0..8 {
    let splits = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence).seed(seed))?;

    // S8 reads only stimulus 0. A fold that holds stimulus 0 out, or its near-duplicate, stimulus 1, leaves S8 no
    // unit. Were S8 named a validator there, the fold would have a validator without units and be skipped.
    assert_eq!(splits.skipped(), [], "seed {seed}");
    assert_eq!(splits.folds().len(), 7, "seed {seed}: a fold per subject");

    for (f, fold) in splits
      .folds()
      .iter()
      .enumerate()
      .filter(|(_, fold)| fold.held_out != lone)
    {
      let test = stimuli(&seen(&view, &splits, f)?, Role::Test);
      let takes_part = fold.validation.contains(&lone) || fold.train.contains(&lone);

      if test.contains(&id(0)) || test.contains(&id(1)) {
        assert!(!takes_part, "seed {seed} fold {f}: S8 has no unit left");

        left_out += 1;
      } else {
        assert!(takes_part, "seed {seed} fold {f}: S8 keeps its unit");

        taking_part += 1;
      }
    }
  }

  assert!(
    left_out > 0 && taking_part > 0,
    "both happen over the seeds: left out of {left_out} folds, in {taking_part}"
  );

  Ok(())
}

#[test]
fn class_labels_are_stimuli_so_trials_split_as_sentences_do() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;

  // Five subjects with twelve trials each, labelled in turn from four labels; the last trial has no samples.
  let loso = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;

  assert_eq!((loso.folds().len(), loso.skipped().len()), (5, 0));

  for (f, fold) in loso.folds().iter().enumerate() {
    let seen = seen(&view, &loso, f)?;

    assert_eq!(fold.held_out, format!("P0{}", f + 1), "folds in subject order");
    assert_eq!(subjects(&seen, Role::Test), BTreeSet::from([fold.held_out.clone()]));
    assert_eq!(seen.units.get(&Role::Test).copied(), Some(11), "fold {f}");
    assert_eq!(stimuli(&seen, Role::Test).len(), 4, "every label is tested");
    assert_eq!(fold.excluded.get("no neural samples"), Some(&5), "a trial per subject");
    assert_eq!(fold.units.iter().sum::<u64>(), 55, "5 subjects x 11");
  }

  // Held out by stimulus, a stimulus is a label: half of the four are tested, and no other subject trains on them.
  let by_label = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Trial))?;

  assert_eq!((by_label.folds().len(), by_label.skipped().len()), (5, 0));

  for (f, fold) in by_label.folds().iter().enumerate() {
    let seen = seen(&view, &by_label, f)?;
    let test = stimuli(&seen, Role::Test);

    let training: BTreeSet<u64> = stimuli(&seen, Role::Train)
      .union(&stimuli(&seen, Role::Validation))
      .copied()
      .collect();

    assert_eq!((test.len(), training.len()), (2, 2), "fold {f}");
    assert!(test.is_disjoint(&training), "fold {f}: a tested label trains");
    assert_eq!(fold.near_duplicates, 0, "labels of one word share none");
  }

  Ok(())
}

#[test]
fn splits_and_members_asked_for_from_parallel_loops_finish() -> TestResult {
  use rayon::prelude::*;

  // Each round builds into a fresh store, so the builds themselves run inside the loop. A lock held across parallel
  // work would hang a round, and the deadline turns that into a failure.
  within(Duration::from_secs(120), || {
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
          Protocol::HoldOutGroups { groups: 2 },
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
  })
}

/// The subjects of every group of `splits`, each as its fold names them, checked to be a partition of `everyone`.
fn partition(splits: &Splits, everyone: &BTreeSet<String>) -> Vec<BTreeSet<String>> {
  let groups: Vec<BTreeSet<String>> = splits
    .folds()
    .iter()
    .map(|fold| fold.held_out_subjects().iter().cloned().collect())
    .chain(
      splits
        .skipped()
        .iter()
        .map(|skipped| skipped.held_out.split('+').map(str::to_owned).collect()),
    )
    .collect();

  let mut union = BTreeSet::new();

  for group in &groups {
    assert!(group.is_disjoint(&union), "groups overlap: {groups:?}");
    union.extend(group.iter().cloned());
  }

  assert_eq!(&union, everyone, "every subject is in a group");

  groups
}

#[test]
fn held_out_groups_partition_the_subjects_and_no_group_trains_or_validates_its_own_model() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
  let everyone: BTreeSet<String> = (1..=6).map(|s| format!("S{s}")).collect();

  for (groups, size) in [(2_u8, 3), (3, 2)] {
    let split = Split::new(Protocol::HoldOutGroups { groups }, EventKind::Sentence).seed(5);
    let splits = view.splits(&split)?;

    assert_eq!((splits.folds().len(), splits.skipped().len()), (usize::from(groups), 0));
    partition(&splits, &everyone);

    for (f, fold) in splits.folds().iter().enumerate() {
      let group: BTreeSet<String> = fold.group.iter().cloned().collect();
      let seen = seen(&view, &splits, f)?;

      assert_eq!(group.len(), size, "sizes differ by at most one");
      assert_eq!(
        fold.held_out,
        fold.group.join(the_view::GROUP_JOIN),
        "a group is named by its subjects"
      );
      assert_eq!(subjects(&seen, Role::Test), group, "one model scores the whole group");
      assert!(
        subjects(&seen, Role::Train).is_disjoint(&group),
        "fold {f} trains on its group"
      );
      assert!(
        subjects(&seen, Role::Validation).is_disjoint(&group),
        "fold {f} selects on its group"
      );
      assert_eq!(fold.validation.len(), 2);
      assert_eq!(
        subjects(&seen, Role::Validation),
        fold.validation.iter().cloned().collect()
      );

      let outside: BTreeSet<String> = everyone
        .difference(&group)
        .filter(|s| !fold.validation.contains(s))
        .cloned()
        .collect();

      assert_eq!(subjects(&seen, Role::Train), outside, "everyone else trains");
      assert_eq!(fold.train.iter().cloned().collect::<BTreeSet<_>>(), outside);

      // Every sentence of the group's subjects with EEG is tested: 8 each, S1 one more.
      let tested = 8 * size + usize::from(group.contains("S1"));
      assert_eq!(splits.members(f).role(Role::Test).len(), tested);
    }

    // The split's seed alone decides the groups and validators.
    let again = view.splits(&split)?;
    assert_eq!((again.outcome(), again.folds()), (Outcome::Hit, splits.folds()));
  }

  let groups_of = |seed: u64| -> Result<Vec<Vec<String>>, ViewError> {
    let split = Split::new(Protocol::HoldOutGroups { groups: 2 }, EventKind::Sentence).seed(seed);

    Ok(
      view
        .splits(&split)?
        .folds()
        .iter()
        .map(|fold| fold.group.clone())
        .collect(),
    )
  };

  let first = groups_of(0)?;
  let others: Vec<_> = (1..6).map(groups_of).collect::<Result<_, _>>()?;
  assert!(
    others.iter().any(|groups| *groups != first),
    "another seed deals other groups"
  );

  Ok(())
}

#[test]
fn held_out_groups_split_class_label_trials_and_skip_a_group_with_too_few_subjects_outside() -> TestResult {
  // The KaraOne-shaped cohort: five subjects of cued trials with class labels, no gaze, 1 kHz.
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let everyone: BTreeSet<String> = (1..=5).map(|s| format!("P0{s}")).collect();

  // Groups of 3 and 2: the group of 3 leaves 2 subjects outside, too few to validate and train.
  let two = view.splits(&Split::new(Protocol::HoldOutGroups { groups: 2 }, EventKind::Trial))?;

  assert_eq!((two.folds().len(), two.skipped().len()), (1, 1));
  assert!(
    two.skipped()[0].reason.contains("at least three are needed"),
    "{:?}",
    two.skipped()
  );
  assert_eq!(two.folds()[0].group.len(), 2);
  partition(&two, &everyone);

  // Groups of 2, 2 and 1: every fold leaves at least three outside.
  let three = view.splits(&Split::new(Protocol::HoldOutGroups { groups: 3 }, EventKind::Trial))?;

  assert_eq!((three.folds().len(), three.skipped().len()), (3, 0));
  partition(&three, &everyone);

  for (f, fold) in three.folds().iter().enumerate() {
    let seen = seen(&view, &three, f)?;
    let group: BTreeSet<String> = fold.group.iter().cloned().collect();

    assert_eq!(subjects(&seen, Role::Test), group);
    assert_eq!(
      seen.units.get(&Role::Test).copied(),
      Some(11 * group.len()),
      "11 trials with samples each"
    );
    assert_eq!(stimuli(&seen, Role::Test).len(), 4, "every label is tested");
    assert!(
      subjects(&seen, Role::Train)
        .union(&subjects(&seen, Role::Validation))
        .all(|s| !group.contains(s))
    );
  }

  Ok(())
}

#[test]
fn held_out_groups_fewer_than_two_or_more_than_the_subjects_are_refused() -> TestResult {
  let (_root, store) = store()?;
  let before = store.keys()?.len();
  let readers = View::open(&store, "readers")?;

  for groups in [0, 1] {
    let refused = readers.splits(&Split::new(Protocol::HoldOutGroups { groups }, EventKind::Sentence));
    assert!(matches!(refused, Err(ViewError::Request(_))), "{groups} groups");
  }

  assert_eq!(store.keys()?.len(), before, "refused before any work");

  let many = readers.splits(&Split::new(Protocol::HoldOutGroups { groups: 7 }, EventKind::Sentence));
  assert!(
    many.is_err() && format!("{many:?}").contains("held-out groups"),
    "seven groups of six subjects: {many:?}"
  );

  Ok(())
}

/// The first split of held-out stimuli at `percent` among seeds `0..16` whose one fold was built, with its seed: a
/// small fixture's few stimuli leave a role empty under some seeds.
fn stimuli_split(view: &View, unit: EventKind, percent: u8) -> Result<(u64, Splits), Box<dyn std::error::Error>> {
  for seed in 0..16 {
    let splits = view.splits(&Split::new(Protocol::HoldOutStimuli { percent }, unit).seed(seed))?;

    if !splits.folds().is_empty() {
      return Ok((seed, splits));
    }

    assert_eq!(splits.skipped().len(), 1, "seed {seed}: one fold, built or skipped");
  }

  Err("no seed of 16 gave every role a stimulus".into())
}

/// Each content id's role in fold 0 of `splits`, asserting that no content id has two.
fn stimulus_roles(view: &View, splits: &Splits) -> Result<BTreeMap<u64, Role>, Box<dyn std::error::Error>> {
  let seen = seen(view, splits, 0)?;
  let mut roles = BTreeMap::new();

  for (&role, ids) in &seen.stimuli {
    for &id in ids {
      let before = roles.insert(id, role);

      assert!(before.is_none(), "content id {id} is in {before:?} and {role:?}");
    }
  }

  Ok(roles)
}

#[test]
fn hold_out_stimuli_gives_each_sentence_one_role_for_every_subject_and_never_trains_near_a_test_sentence() -> TestResult
{
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "readers")?;
  let (seed, splits) = stimuli_split(&view, EventKind::Sentence, 30)?;

  assert_eq!(splits.folds().len(), 1, "one fold");

  let fold = &splits.folds()[0];
  let roles = seen(&view, &splits, 0)?;
  let everyone: BTreeSet<String> = (1..=6).map(|n| format!("S{n}")).collect();

  assert!(
    fold.every_subject && fold.held_out == the_view::STIMULI_FOLD,
    "{fold:?}"
  );
  assert!(fold.validation.is_empty() && fold.held_out_subjects().is_empty());

  // Every subject reads stimuli of every role, so every subject is in every role.
  for role in [Role::Train, Role::Validation, Role::Test] {
    assert_eq!(subjects(&roles, role), everyone, "seed {seed}, {role:?}");
  }

  let roles = stimulus_roles(&view, &splits)?;

  // Stimuli 0 and 1 are near-duplicates: one tested leaves the other out of train and validation, one validating
  // leaves the other out of train.
  match (roles.get(&id(0)), roles.get(&id(1))) {
    (Some(Role::Test), other) | (other, Some(Role::Test)) => assert!(other.is_none_or(|&r| r == Role::Test)),
    (Some(Role::Validation), other) | (other, Some(Role::Validation)) => {
      assert!(other.is_none_or(|&r| r == Role::Validation));
    }
    _ => {}
  }

  assert_eq!(
    splits.members(0).gallery(),
    &[] as &[u32],
    "a tested stimulus is every reader's test"
  );

  // The role is the seed's and the content id's alone: another dataset showing a sentence gives it the same role.
  let reading = View::open(store, "reading")?;

  for percent_seed in [seed] {
    let other =
      reading.splits(&Split::new(Protocol::HoldOutStimuli { percent: 30 }, EventKind::Sentence).seed(percent_seed))?;

    if other.folds().is_empty() {
      continue;
    }

    for (content, role) in stimulus_roles(&reading, &other)? {
      if let Some(&here) = roles.get(&content) {
        assert_eq!(here, role, "content id {content}");
      }
    }
  }

  // Read back from the store, the split is the one built.
  let again = view.splits(&Split::new(Protocol::HoldOutStimuli { percent: 30 }, EventKind::Sentence).seed(seed))?;

  assert_eq!((again.outcome(), again.folds()), (Outcome::Hit, splits.folds()));
  assert_eq!(*again.members(0), *splits.members(0));

  Ok(())
}

#[test]
fn hold_out_stimuli_splits_class_label_trials_by_label_and_refuses_a_share_above_49() -> TestResult {
  let (_root, store) = scratch(&[("trial_cohort", testing::trial_cohort), ("readers", testing::readers)])?;
  let view = View::open(&store, "trial_cohort")?;
  let (_, splits) = stimuli_split(&view, EventKind::Trial, 30)?;
  let roles = stimulus_roles(&view, &splits)?;

  for role in [Role::Train, Role::Validation, Role::Test] {
    assert!(roles.values().any(|&r| r == role), "a label in {role:?}: {roles:?}");
  }

  let readers = View::open(&store, "readers")?;
  let before = store.keys()?.len();

  for percent in [0, 50] {
    let refused = readers.splits(&Split::new(Protocol::HoldOutStimuli { percent }, EventKind::Sentence));
    assert!(matches!(refused, Err(ViewError::Request(_))), "{percent}%");
  }

  assert_eq!(store.keys()?.len(), before, "refused before any work");

  Ok(())
}

#[test]
fn under_hold_out_stimuli_no_word_epoch_of_a_held_out_sentence_trains_or_validates() -> TestResult {
  let (_root, store) = scratch(&[("cohort", common::small_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let (_, splits) = stimuli_split(&view, EventKind::Sentence, 30)?;

  // One epoch per fixated word, from its first fixation's onset; each takes its sentence's role.
  let words = the_view::Epoch::new(EventKind::Fixation, testing::CohortSize::STREAM)
    .policy(the_view::Policy::First)
    .onset(0, 40_000_000);
  let epochs = view.epochs(&words)?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let frame = view
    .frame(&epochs, &the_view::Signal::default())?
    .fold(&masks, &splits, 0)?;

  let sentences = |role: Role| -> BTreeSet<u64> {
    frame
      .role(role)
      .iter()
      .filter_map(|&row| frame.unit_text(row))
      .collect()
  };
  let (train, validation, test) = (
    sentences(Role::Train),
    sentences(Role::Validation),
    sentences(Role::Test),
  );

  assert!(!train.is_empty() && !validation.is_empty() && !test.is_empty());
  assert!(test.is_disjoint(&train) && test.is_disjoint(&validation) && validation.is_disjoint(&train));

  // Every word epoch of a test sentence is a test epoch: its word, its index and its sentence are known.
  for &row in frame.role(Role::Test) {
    assert!(
      frame.text(row).is_some() && frame.word_index(row).is_some(),
      "epoch {row}"
    );
    assert!(test.contains(&frame.unit_text(row).ok_or("a sentence")?));
  }

  for &row in frame.role(Role::Train).iter().chain(frame.role(Role::Validation)) {
    assert!(
      !test.contains(&frame.unit_text(row).ok_or("a sentence")?),
      "epoch {row} trains on a test sentence"
    );
  }

  Ok(())
}
