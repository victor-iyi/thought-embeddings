//! Unit tests of the splits' private parts: the seeded stream and shares, the near-duplicate join, when a fold
//! is unusable, which subjects keep units once stimuli are held out, and tables that break what their readers
//! rely on.

use std::path::Path;

use the_ir::{EventKind, normalize};

use super::fold::{Marks, Plan, unusable};
use super::near::{canonical, canonical_normalized, near, near_graph, ranked_sets};
use super::plans::{Holdings, plans, read_plans};
use super::seeded::{Seeded, share};
use super::spec::{Protocol, Role, Split};
use super::unit_column::NONE;
use super::units::{Names, UnitTable};
use super::{
  CHOSEN, CHOSEN_OFFSETS, CLASSES, GROUP_OFFSETS, GROUPS, NAMES, NEAR, NEAR_OFFSETS, PLANS, STIMULI, UNIT_COLUMNS,
  UNIT_ROWS,
};
use crate::error::ViewError;
use crate::json::write_json;
use crate::table::at;
use crate::table::by_hand::{key, write_flat, write_rows};

#[test]
fn the_seeded_stream_is_splitmix64_and_shares_stay_proper() {
  // splitmix64's published first output for state 0.
  assert_eq!(Seeded(0).next(), 0xe220_a839_7b1d_cdaf);
  assert_eq!(Seeded::new(5, "x").shuffled(vec![1, 2, 3, 4]).len(), 4);

  let stimuli: Vec<u32> = (1..=10).collect();
  assert_eq!(share(&stimuli, 20, 0, "s/a").len(), 2);
  assert_eq!(share(&stimuli, 1, 0, "s/a").len(), 1, "at least one");
  assert_eq!(share(&stimuli, 99, 0, "s/a").len(), 9, "never all");

  assert_eq!(
    share(&stimuli, 50, 3, "s/a"),
    share(&stimuli, 50, 3, "s/a"),
    "deterministic"
  );

  assert!(share(&stimuli, 50, 3, "s/a").is_sorted());
}

#[test]
fn near_duplicates_ignore_case_compatibility_forms_and_punctuation_and_need_four_fifths_of_the_words()
-> Result<(), ViewError> {
  let texts: Vec<String> = [
    "He said, \"Jose\" was here today.",
    "he said 'Jose' was here today",
    "he said jose was there today",
    "a completely different sentence",
    "ｈｅ ｓａｉｄ jose was here today",
  ]
  .iter()
  .map(|text| canonical(text))
  .collect();

  let (offsets, near) = near_graph(&texts, &the_store::Cancel::new())?;
  let neighbours = |s: usize| near[at(offsets[s])..at(offsets[s + 1])].to_vec();

  // 0, 1 and 4 differ only by punctuation, case and full-width forms: the same six words. 2 shares 5 of 7 with them:
  // 5/7, below 4/5.
  assert_eq!(neighbours(0), vec![1, 4]);
  assert_eq!(neighbours(1), vec![0, 4]);
  assert!(neighbours(2).is_empty() && neighbours(3).is_empty());

  Ok(())
}

#[test]
fn a_fold_with_an_empty_role_or_a_silent_validator_is_unusable_and_says_why() {
  let names = Names {
    subjects: ["A", "B", "C", "D"].map(str::to_owned).to_vec(),
    tasks: vec!["t".to_owned()],
  };

  let plan = Plan {
    held_out: 0,
    group: vec![0],
    task: NONE,
    validation: [1, 2],
    validating: Vec::new(),
    chosen: Vec::new(),
  };

  let (validates, trains, tests) = (Role::Validation.bit(), Role::Train.bit(), Role::Test.bit());
  let roles = [tests, validates, validates, trains];

  assert_eq!(unusable(Protocol::Loso, &plan, &[5, 4, 3, 0], &roles, &names), None);

  assert_eq!(
    unusable(Protocol::Loso, &plan, &[0, 4, 3, 0], &roles, &names).as_deref(),
    Some("no units to train")
  );

  assert_eq!(
    unusable(
      Protocol::Enrollment { percent: 20 },
      &plan,
      &[5, 4, 3, 0],
      &roles,
      &names
    )
    .as_deref(),
    Some("no units to calibrate"),
    "enrollment needs a calibration"
  );

  let silent = [tests, validates, 0, trains];

  assert_eq!(
    unusable(Protocol::Loso, &plan, &[5, 4, 3, 0], &silent, &names).as_deref(),
    Some("validators without validation units: C")
  );
}

#[test]
fn the_join_finds_exactly_the_pairs_a_brute_force_finds() -> Result<(), ViewError> {
  // Small vocabularies and mutated copies, where prefix filtering has the least to prune.
  let mut seeded = Seeded(11);
  let vocabulary: Vec<String> = (0..40).map(|w| format!("w{w}")).collect();

  let texts: Vec<String> = (0..600)
    .map(|_| {
      let n = 3 + usize::try_from(seeded.next() % 9).unwrap_or(0);

      (0..n)
        .map(|_| vocabulary[usize::try_from(seeded.next() % 40).unwrap_or(0)].as_str())
        .collect::<Vec<_>>()
        .join(" ")
    })
    .collect();

  let (offsets, near_ids) = near_graph(&texts, &the_store::Cancel::new())?;
  let (sets, _) = ranked_sets(&texts);

  for a in 0..texts.len() {
    let brute: Vec<u32> = (0..texts.len())
      .filter(|&b| b != a && near(&sets[a], &sets[b]))
      .filter_map(|b| u32::try_from(b).ok())
      .collect();

    assert_eq!(near_ids[at(offsets[a])..at(offsets[a + 1])], brute, "text {a}");
  }

  Ok(())
}

#[test]
fn a_stored_text_has_the_canonical_form_of_the_raw_text_it_came_from() {
  // Whitespace runs, a combining accent, compatibility forms, capitals, and a capital sigma at the end of a word,
  // which lower-cases to the final form.
  for raw in [
    "  The  cat\n sat. ",
    "cafe\u{301} CAFE\u{301}",
    "\u{ff28}\u{ff45} said \u{2460}",
    "\u{39f}\u{394}\u{39f}\u{3a3} \u{39f}\u{394}\u{39f}\u{3a3}",
    "",
  ] {
    let stored = normalize(raw);
    assert_eq!(canonical_normalized(&stored), canonical(raw), "{raw:?}");

    assert_eq!(
      canonical_normalized(&stored),
      canonical(&stored),
      "normalising twice changes nothing"
    );
  }

  assert_eq!(canonical_normalized("\u{ff28}\u{ff45} Said"), "he said");
}

/// A units artifact's tables, as rows: well-formed by default, over four recordings (one per subject) and four
/// stimuli, of which 0 and 1 are near-duplicates. A reads stimuli 0 and 2, B reads 1, C reads 2 and 3, D reads 0 and 1.
#[derive(Debug, Clone)]
struct Units {
  /// Every unit's (recording, event).
  rows: Vec<[i64; 2]>,
  /// Every unit's subject, task, stimulus and neural flag.
  columns: Vec<[u32; 4]>,
  /// The stimuli's content ids.
  ids: Vec<u64>,
  /// The stimuli's canonical classes.
  classes: Vec<u32>,
  /// The near-duplicate offsets.
  offsets: Vec<i64>,
  /// The near-duplicate neighbours.
  near: Vec<u32>,
}

impl Default for Units {
  fn default() -> Self {
    Self {
      rows: vec![[0, 0], [0, 1], [1, 0], [2, 0], [2, 1], [3, 0], [3, 1]],
      columns: vec![
        [0, 0, 0, 1],
        [0, 0, 2, 1],
        [1, 0, 1, 1],
        [2, 0, 2, 1],
        [2, 0, 3, 1],
        [3, 0, 0, 1],
        [3, 0, 1, 1],
      ],
      ids: vec![10, 20, 30, 40],
      classes: vec![0, 1, 2, 3],
      offsets: vec![0, 1, 2, 2, 2],
      near: vec![1, 0],
    }
  }
}

impl Units {
  /// Writes the tables into `dir` and opens them for four recordings.
  fn open(&self, dir: &Path) -> Result<UnitTable, ViewError> {
    write_rows(dir, UNIT_ROWS, &self.rows)?;
    write_rows(dir, UNIT_COLUMNS, &self.columns)?;
    write_flat(dir, STIMULI, &self.ids)?;
    write_flat(dir, CLASSES, &self.classes)?;
    write_flat(dir, NEAR_OFFSETS, &self.offsets)?;
    write_flat(dir, NEAR, &self.near)?;

    let names = Names {
      subjects: ["A", "B", "C", "D"].map(str::to_owned).to_vec(),
      tasks: vec!["t".to_owned()],
    };

    write_json(dir, NAMES, &names)?;

    UnitTable::open(dir, key("test.units"), 4)
  }

  /// Whether the tables are refused as breaking an invariant.
  fn refused(&self) -> bool {
    crate::testing::tempdir().is_ok_and(|dir| matches!(self.open(dir.path()), Err(ViewError::Ir(_))))
  }
}

#[test]
fn units_that_break_an_invariant_the_folds_rely_on_are_refused() -> Result<(), Box<dyn std::error::Error>> {
  let sound = Units::default();
  let dir = crate::testing::tempdir()?;
  let opened = sound.open(dir.path());

  assert!(opened.is_ok(), "the well-formed tables open: {:?}", opened.err());

  let broken = |change: fn(&mut Units)| {
    let mut units = sound.clone();
    change(&mut units);

    units.refused()
  };

  assert!(broken(|u| u.rows.swap(0, 1)), "units out of order");

  assert!(
    broken(|u| u.rows[6] = [4, 0]),
    "a unit of a recording that does not exist"
  );

  assert!(broken(|u| u.columns[0][0] = 4), "a subject past the names");
  assert!(broken(|u| u.columns[0][1] = 1), "a task past the names");
  assert!(broken(|u| u.columns[0][2] = 4), "a stimulus past the stimuli");
  assert!(broken(|u| u.columns[0][3] = 2), "a neural flag that is neither 0 nor 1");
  assert!(broken(|u| u.ids.swap(0, 1)), "stimuli out of order");
  assert!(broken(|u| u.classes[3] = 4), "a class past the stimuli");
  assert!(broken(|u| u.offsets[0] = 1), "a graph that does not start at 0");
  assert!(broken(|u| u.offsets[4] = 3), "a graph that does not end at its length");
  assert!(broken(|u| u.offsets[2] = 0), "offsets that fall");
  assert!(broken(|u| u.near[0] = 4), "a neighbour past the stimuli");
  assert!(broken(|u| u.columns.truncate(6)), "fewer columns than units");
  assert!(broken(|u| u.classes.truncate(3)), "fewer classes than stimuli");
  assert!(broken(|u| u.offsets.truncate(4)), "fewer offsets than stimuli need");

  Ok(())
}

#[test]
fn a_subject_keeps_units_only_if_a_stimulus_of_its_own_is_neither_held_out_nor_a_twin_of_one()
-> Result<(), Box<dyn std::error::Error>> {
  let dir = crate::testing::tempdir()?;
  let table = Units::default().open(dir.path())?;
  let qualifying = table.qualifying(Protocol::LosoStimulus { percent: 50 });

  assert_eq!(
    qualifying.0,
    [0, 1, 2, 3, 4, 5, 6],
    "every unit has a subject, samples and a text"
  );

  let holdings = Holdings::of(&table, &qualifying.0);

  // Stimulus 0 held out: its near-duplicate, stimulus 1, is marked with it. A keeps stimulus 2 and C both of its
  // own; B reads only stimulus 1 and D only 0 and 1, so neither keeps a unit to validate or train on.
  assert_eq!(holdings.keeping(&Marks::new(&[0], &table)), [true, false, true, false]);

  // Stimulus 3 held out: it has no twin, and only C reads it, among others.
  assert_eq!(holdings.keeping(&Marks::new(&[3], &table)), [true; 4]);

  // Stimuli 2 and 3 held out: C keeps nothing, A keeps stimulus 0.
  assert_eq!(
    holdings.keeping(&Marks::new(&[2, 3], &table)),
    [true, true, false, true]
  );

  Ok(())
}

#[test]
fn a_fold_is_skipped_when_too_few_other_subjects_keep_units_once_its_stimuli_are_held_out()
-> Result<(), Box<dyn std::error::Error>> {
  let dir = crate::testing::tempdir()?;
  let table = Units::default().open(dir.path())?;

  // Nothing is held out by stimulus under `Loso`: each subject's three others validate and train, so four folds.
  let whole = Split::new(Protocol::Loso, EventKind::Sentence);
  let folds = plans(&whole, &table, &table.qualifying(whole.protocol).0)?;

  assert!(folds.len() == 4 && folds.iter().all(Result::is_ok));

  let by_stimulus = Protocol::LosoStimulus { percent: 50 };
  let qualifying = table.qualifying(by_stimulus);

  let too_few =
    |others: usize| format!("{others} other subjects keep units to validate and train: at least three are needed");

  let (mut planned, mut skipped) = (0, 0);

  for seed in 0..16 {
    let folds = plans(
      &Split::new(by_stimulus, EventKind::Sentence).seed(seed),
      &table,
      &qualifying.0,
    )?;

    assert_eq!(folds.len(), 4, "a fold or a reason per subject");

    // B reads only stimulus 1, and D only 0 and 1, which are twins. Holding either out marks both stimuli, so with B
    // held out D keeps no unit, and with D held out B keeps none: A and C are left, one too few.
    for held_out in [1, 3] {
      assert_eq!(
        folds[held_out].as_ref().map_err(|why| why.reason.clone()),
        Err(too_few(2)),
        "seed {seed}, subject {held_out}"
      );
    }

    // C's stimuli, 2 and 3, have no twin: whichever is held out, every other subject keeps a stimulus.
    let of_c = folds[2].as_ref().map_err(|why| why.reason.clone())?;

    assert!(of_c.chosen == [2] || of_c.chosen == [3], "seed {seed}: {of_c:?}");
    assert!(of_c.validation.iter().all(|validator| [0, 1, 3].contains(validator)));

    // A reads stimuli 0 and 2. Stimulus 2 held out: B, C and D each keep one. Stimulus 0 held out: its twin goes with
    // it, B and D keep nothing, and C alone is left.
    match &folds[0] {
      Ok(plan) => {
        assert_eq!(plan.chosen, [2], "seed {seed}");
        assert!(plan.validation.iter().all(|validator| [1, 2, 3].contains(validator)));
        assert_ne!(plan.validation[0], plan.validation[1]);

        planned += 1;
      }
      Err(why) => {
        assert_eq!(why.reason, too_few(1), "seed {seed}");

        skipped += 1;
      }
    }
  }

  assert!(
    planned > 0 && skipped > 0,
    "over the seeds each of A's stimuli is held out: {planned} folds, {skipped} skipped"
  );

  Ok(())
}

#[test]
fn plans_that_disagree_with_their_units_are_refused() -> Result<(), Box<dyn std::error::Error>> {
  let units = crate::testing::tempdir()?;
  let table = Units::default().open(units.path())?;

  // One fold: subject 0 held out, no training task, subjects 1 and 2 validating, stimulus 1 chosen.
  let write = |rows: &[[i64; 4]], offsets: &[i64], chosen: &[u32]| -> Result<_, Box<dyn std::error::Error>> {
    let dir = crate::testing::tempdir()?;

    write_rows(dir.path(), PLANS, rows)?;
    write_flat(dir.path(), CHOSEN_OFFSETS, offsets)?;
    write_flat(dir.path(), CHOSEN, chosen)?;

    Ok(read_plans(dir.path(), &table, 1, Protocol::Loso))
  };

  let sound = write(&[[0, -1, 1, 2]], &[0, 1], &[1])?;

  assert_eq!(
    sound.ok(),
    Some(vec![Plan {
      held_out: 0,
      group: vec![0],
      task: NONE,
      validation: [1, 2],
      validating: Vec::new(),
      chosen: vec![1],
    }])
  );

  let refused =
    |rows: &[[i64; 4]], offsets: &[i64], chosen: &[u32], why: &str| -> Result<(), Box<dyn std::error::Error>> {
      assert!(matches!(write(rows, offsets, chosen)?, Err(ViewError::Ir(_))), "{why}");

      Ok(())
    };

  refused(&[[0, -1, 1, 2], [1, -1, 2, 3]], &[0, 1], &[1], "two plans for one fold")?;
  refused(&[[0, -1, 1, 2]], &[0, 1, 1], &[1], "more offsets than folds need")?;
  refused(&[[0, -1, 1, 2]], &[1, 1], &[1], "offsets that do not start at 0")?;
  refused(&[[0, -1, 1, 2]], &[0, 2], &[1], "offsets past the chosen stimuli")?;
  refused(&[[0, -1, 1, 2]], &[0, 1], &[4], "a chosen stimulus that does not exist")?;

  refused(
    &[[4, -1, 1, 2]],
    &[0, 1],
    &[1],
    "a held-out subject that does not exist",
  )?;

  refused(&[[0, -1, 1, -2]], &[0, 1], &[1], "a validator that does not exist")?;
  refused(&[[0, 1, 1, 2]], &[0, 1], &[1], "a task that does not exist")?;
  refused(&[[0, -2, 1, 2]], &[0, 1], &[1], "a negative task that is not `none`")?;

  // The sound plan's four values as two rows of two: cut into rows of four, they would read as the sound plan.
  let dir = crate::testing::tempdir()?;

  write_rows(dir.path(), PLANS, &[[0_i64, -1], [1, 2]])?;
  write_flat(dir.path(), CHOSEN_OFFSETS, &[0_i64, 1])?;
  write_flat(dir.path(), CHOSEN, &[1_u32])?;

  assert!(
    matches!(read_plans(dir.path(), &table, 1, Protocol::Loso), Err(ViewError::Ir(_))),
    "plans of another width"
  );

  Ok(())
}

#[test]
fn held_out_groups_that_overlap_or_disagree_with_the_folds_are_refused() -> Result<(), Box<dyn std::error::Error>> {
  let units = crate::testing::tempdir()?;
  let table = Units::default().open(units.path())?;

  // Two folds: subjects 0 and 1 held out, then 2 and 3; each validated by two of the others.
  let write = |offsets: &[i64], members: &[u32]| -> Result<_, Box<dyn std::error::Error>> {
    let dir = crate::testing::tempdir()?;

    write_rows(dir.path(), PLANS, &[[0_i64, -1, 2, 3], [2, -1, 0, 1]])?;
    write_flat(dir.path(), CHOSEN_OFFSETS, &[0_i64, 0, 0])?;
    write_flat(dir.path(), CHOSEN, &[] as &[u32])?;
    write_flat(dir.path(), GROUP_OFFSETS, offsets)?;
    write_flat(dir.path(), GROUPS, members)?;

    Ok(read_plans(dir.path(), &table, 2, Protocol::HoldOutGroups { groups: 2 }))
  };

  let sound = write(&[0, 2, 4], &[0, 1, 2, 3])?.map_err(|error| error.to_string())?;
  let groups: Vec<Vec<u32>> = sound.iter().map(|plan| plan.group.clone()).collect();

  assert_eq!(groups, [vec![0, 1], vec![2, 3]]);
  assert!(sound[0].holds_out(1) && !sound[0].holds_out(2));

  for (offsets, members, why) in [
    (&[0_i64, 2, 4][..], &[0_u32, 1, 1, 3][..], "a subject in two groups"),
    (&[0, 2, 4], &[1, 0, 2, 3], "a group not rising"),
    (&[0, 2, 4], &[0, 1, 2, 4], "a subject that does not exist"),
    (&[0, 2], &[0, 1], "fewer groups than folds"),
    (&[0, 2, 2], &[0, 1], "an empty group"),
  ] {
    assert!(matches!(write(offsets, members)?, Err(ViewError::Ir(_))), "{why}");
  }

  Ok(())
}

#[test]
fn the_stored_role_and_exclusion_names_are_unchanged() -> Result<(), serde_json::Error> {
  use super::spec::Exclusion;

  assert_eq!(
    serde_json::to_string(&Role::ALL)?,
    r#"["train","validation","test","calibration"]"#
  );
  assert_eq!(Role::ALL.map(|role| role as u8), [0, 1, 2, 3]);

  assert_eq!(
    Exclusion::ALL.map(Exclusion::name),
    [
      "aggregate recording: no subject",
      "no neural samples",
      "no text to place by stimulus",
      "held-out subject, stimulus not held out",
      "held-out subject, near-duplicate or equal text of a calibration stimulus",
      "training subject, another task",
      "training subject, held-out stimulus",
      "training subject, near-duplicate or equal text of a held-out stimulus",
      "near-duplicate or equal text of a validation stimulus",
    ]
  );

  Ok(())
}
