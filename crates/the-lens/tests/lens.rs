//! The lens on synthetic spaces whose answers are known: a space that carries subject identity fails invariance, a
//! space that carries only the stimulus passes it only with power and a cleared floor, a collapsed space never
//! passes; PCA recovers a planted rotation; reports and projections are stored once and read back.

use the_lens::LensError;
use the_lens::compare::compare;
use the_lens::labels::{COLUMNS, Dicts, Labels, LabelsHead, NO_WORD, publish_labels};
use the_lens::pins::{LENS_PIN_PREFIX, pin_outputs, projection_pin, report_pin};
use the_lens::probes::{FloorFeatures, probes};
use the_lens::projection::{Method, Pca, project, projection_recipe};
use the_lens::properties::{ArmRun, Decodability, FloorLine, Status};
use the_lens::report::{Report, RunFacts, build, report, report_recipe};
use the_lens::space::Space;
use the_store::{Cancel, Key, Outcome, Store};
use the_verdict::{Interval, ProbeTarget, Stream};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Subjects in the synthetic cohort, all of them test rows.
const SUBJECTS: u32 = 6;

/// Stimuli each subject reads.
const STIMULI: u32 = 240;

/// Values per row.
const DIM: usize = 16;

/// What the rows carry.
#[derive(Clone, Copy)]
enum Carries {
  /// A direction per subject, plus noise.
  Subject,
  /// A direction per stimulus, the same for every reader, plus noise.
  Stimulus,
  /// Nothing: every row the same.
  Collapsed,
  /// Every row the same large vector with a tiny jitter: collapsed relative to the rows' norm.
  Jitter,
}

/// A space of `SUBJECTS x STIMULI` test rows (task alternating by stimulus) carrying `carries`.
fn space(carries: Carries) -> Result<Space, Box<dyn std::error::Error>> {
  let mut draw = Stream::new(7, 0);
  let direction = |draw: &mut Stream| -> Vec<f64> { (0..DIM).map(|_| draw.unit() - 0.5).collect() };
  let subjects: Vec<Vec<f64>> = (0..SUBJECTS).map(|_| direction(&mut draw)).collect();
  let stimuli: Vec<Vec<f64>> = (0..STIMULI).map(|_| direction(&mut draw)).collect();

  let mut rows = Vec::new();
  let mut vectors = Vec::new();

  for subject in 0..SUBJECTS {
    for stimulus in 0..STIMULI {
      rows.push([
        u32::try_from(rows.len()).unwrap_or(u32::MAX),
        2,
        subject,
        stimulus % 2,
        stimulus,
        NO_WORD,
      ]);

      let base = match carries {
        Carries::Subject => &subjects[subject as usize],
        Carries::Stimulus | Carries::Collapsed | Carries::Jitter => &stimuli[stimulus as usize],
      };

      for &value in base {
        let noise = match carries {
          Carries::Collapsed => 0.0,
          _ => 0.05 * (draw.unit() - 0.5),
        };
        let value = match carries {
          Carries::Collapsed => 0.25,
          Carries::Jitter => 100.0 + 1e-4 * (draw.unit() - 0.5),
          _ => value + noise,
        };

        #[expect(clippy::cast_possible_truncation, reason = "embeddings are stored in f32")]
        vectors.push(value as f32);
      }
    }
  }

  let words = ["a", "dog", "runs", "quickly", "far", "home"];
  let labels = Labels {
    head: LabelsHead {
      schema: "the.lens.labels/1".into(),
      embeddings: Key::from_bytes([1; 32]),
      readings: Key::from_bytes([2; 32]),
      dataset: vec!["synthetic".into()],
      columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
      gaze: None,
    },
    n_words: vec![1; rows.len()],
    rows: rows.into(),
    first_fixation: None,
    sentence: None,
    dicts: Dicts {
      subject: (0..SUBJECTS).map(|subject| format!("S{subject}")).collect(),
      task: vec!["NR".into(), "SR".into()],
      content: (0..STIMULI)
        .map(|stimulus| {
          (
            format!("{:016x}", u64::from(stimulus) + 1),
            words[stimulus as usize % words.len()].repeat(1 + stimulus as usize % 3),
          )
        })
        .collect(),
      role: vec!["train".into(), "validation".into(), "test".into()],
    },
  };

  Ok(Space::new(Key::from_bytes([3; 32]), labels, vectors, DIM)?)
}

/// Decodability that clears every floor, or none of them.
fn decodability(cleared: bool) -> Decodability {
  Decodability {
    scores: vec![(
      "text".into(),
      "top-10".into(),
      0.2,
      Interval {
        low: 0.15,
        high: 0.25,
        level: 0.95,
      },
      0.04,
    )],
    floors: vec![FloorLine {
      gallery: "text".into(),
      floor: "length:0".into(),
      value: 0.1,
      cleared,
    }],
    presentation: Some("stimulus and position locked".into()),
    locked: true,
  }
}

/// The facts of a `hold_out_groups` run with `decodability`.
fn facts(decodability: Decodability) -> RunFacts {
  RunFacts {
    protocol: "hold_out_groups".into(),
    montages: vec!["one cap".into()],
    decodability,
    arms: vec![
      ArmRun {
        arm: "base".into(),
        run: "00000000000000aa".into(),
      },
      ArmRun {
        arm: "fixed".into(),
        run: "00000000000000bb".into(),
      },
    ],
    ..RunFacts::default()
  }
}

/// The invariance card of a report.
fn invariance(report: &Report) -> &the_lens::properties::Property {
  &report.properties[0]
}

#[test]
fn a_space_that_carries_subject_identity_fails_invariance_with_the_probe_far_above_chance() -> TestResult {
  let found = build(
    &space(Carries::Subject)?,
    Some("test"),
    &facts(decodability(true)),
    &Cancel::new(),
  )?;
  let card = invariance(&found);
  let subject = found
    .probes
    .iter()
    .find(|probe| probe.target == ProbeTarget::Subject)
    .ok_or("subject probe")?;

  assert_eq!(card.status, Status::Fail, "{card:?}");
  assert!(subject.value.ok_or("value")? > 0.9, "{subject:?}");
  assert!((subject.chance.ok_or("chance")? - 1.0 / f64::from(SUBJECTS)).abs() < 1e-12);

  Ok(())
}

#[test]
fn a_space_that_carries_only_the_stimulus_passes_invariance_only_with_a_cleared_floor() -> TestResult {
  let stimulus = space(Carries::Stimulus)?;
  let cleared = build(&stimulus, Some("test"), &facts(decodability(true)), &Cancel::new())?;
  let card = invariance(&cleared);

  assert_eq!(card.status, Status::Pass, "{card:?}");
  assert!(card.note.contains("stimulus-and-position-locked"), "{}", card.note);
  assert!((card.value.ok_or("value")? - card.chance.ok_or("chance")?).abs() < 0.05);

  let floored = build(&stimulus, Some("test"), &facts(decodability(false)), &Cancel::new())?;
  assert_eq!(
    invariance(&floored).status,
    Status::Fail,
    "a floor not cleared never passes"
  );

  let loso = RunFacts {
    protocol: "loso".into(),
    ..facts(decodability(true))
  };
  assert_eq!(
    invariance(&build(&stimulus, Some("test"), &loso, &Cancel::new())?).status,
    Status::Needs
  );

  Ok(())
}

#[test]
fn a_collapsed_space_never_passes_invariance() -> TestResult {
  let found = build(
    &space(Carries::Collapsed)?,
    Some("test"),
    &facts(decodability(true)),
    &Cancel::new(),
  )?;

  assert_eq!(invariance(&found).status, Status::Fail, "{:?}", invariance(&found));

  Ok(())
}

#[test]
fn a_space_of_one_large_row_with_a_tiny_jitter_is_collapsed_whatever_its_scale() -> TestResult {
  let found = build(
    &space(Carries::Jitter)?,
    Some("test"),
    &facts(decodability(true)),
    &Cancel::new(),
  )?;
  let card = invariance(&found);

  assert_eq!(card.status, Status::Fail, "{card:?}");
  assert!(card.note.contains("collapsed"), "{card:?}");

  Ok(())
}

#[test]
fn the_report_cards_say_untestable_where_the_data_cannot_test_and_list_the_controls() -> TestResult {
  let found = build(
    &space(Carries::Stimulus)?,
    Some("test"),
    &facts(decodability(true)),
    &Cancel::new(),
  )?;
  let names: Vec<&str> = found.properties.iter().map(|card| card.name.as_str()).collect();

  assert_eq!(
    names,
    [
      "subject invariance",
      "compositionality",
      "device and montage agnosticism",
      "decodability",
      "falsifiability"
    ]
  );
  assert_eq!(found.properties[1].status, Status::Untestable);
  assert!(found.properties[1].value.is_none());
  assert_eq!(found.properties[2].note, "untestable: one device in the data");
  assert_eq!(found.properties[3].status, Status::Pass);
  assert!(
    found
      .falsifiability
      .run
      .contains(&"arm fixed (run 00000000000000bb)".to_owned())
  );
  assert!(found.falsifiability.not_run.contains(&"arm eog_only".to_owned()));

  // Every number carries its basis and the role; probes that cannot run here say why.
  for probe in &found.probes {
    assert!(probe.basis.contains("role test"), "{probe:?}");
    assert!(
      probe.value.is_some()
        || probe
          .note
          .as_deref()
          .is_some_and(|note| note.starts_with("not applicable"))
    );
  }

  let fixation = found
    .probes
    .iter()
    .find(|probe| probe.target == ProbeTarget::Fixation)
    .ok_or("fixation")?;
  assert!(fixation.value.is_none(), "the labels carry no gaze feature");

  Ok(())
}

#[test]
fn subject_probes_hold_out_sentences_and_a_fixation_probe_reads_the_first_fixation_with_a_brain_free_floor()
-> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut space = space(Carries::Stimulus)?;
  let rows = space.labels.len();
  // Four stimuli to a sentence; a fixation as long as its stimulus's text, and none on every seventh row.
  let sentences: Vec<u64> = (0..rows).map(|row| u64::from(space.labels.content(row) / 4)).collect();
  let fixations: Vec<f32> = (0..rows)
    .map(|row| {
      #[expect(clippy::cast_precision_loss, reason = "a short text's length")]
      let seconds = 0.05 * space.labels.text(row).len() as f32;

      if row % 7 == 0 { f32::NAN } else { seconds }
    })
    .collect();
  space.labels.sentence = Some(sentences);
  space.labels.first_fixation = Some(fixations);

  let floor = FloorFeatures::of(&store, &space.labels)?.ok_or("the rows carry text")?;
  let test = space.rows_of(Some("test"));
  let found = probes(&space, &test, Some("test"), Some(&floor), &Cancel::new())?;
  let probe = |target| found.iter().find(|probe| probe.target == target).ok_or("probed");

  assert_eq!(floor.name, "characters and position");
  assert!(
    probe(ProbeTarget::Subject)?.basis.contains("groups by sentence"),
    "{:?}",
    probe(ProbeTarget::Subject)?
  );
  assert!(probe(ProbeTarget::Characters)?.basis.contains("groups by word type"));

  let fixation = probe(ProbeTarget::Fixation)?;
  assert!(fixation.value.is_some(), "{fixation:?}");
  assert!(
    fixation.floor_value.is_some_and(|value| value > 0.9),
    "text length is the fixation: {fixation:?}"
  );
  assert!(found.iter().all(|probe| probe.p_permutation.is_none_or(f64::is_finite)));

  Ok(())
}

#[test]
fn a_report_is_the_same_on_one_and_eight_threads() -> TestResult {
  let stimulus = space(Carries::Stimulus)?;
  let run = |threads| {
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .map(|pool| pool.install(|| build(&stimulus, Some("test"), &facts(decodability(true)), &Cancel::new())))
  };

  assert_eq!(run(1)??, run(8)??);

  Ok(())
}

#[test]
fn pca_recovers_a_planted_rotation_with_its_variance_shares() -> TestResult {
  // Three orthonormal directions in four dimensions, spread 3, 2 and 1 along them.
  let half = std::f64::consts::FRAC_1_SQRT_2;
  let axes = [[half, half, 0.0, 0.0], [half, -half, 0.0, 0.0], [0.0, 0.0, 0.6, 0.8]];
  let spreads = [3.0, 2.0, 1.0];
  let mut rows = Vec::new();

  for (axis, spread) in axes.iter().zip(spreads) {
    for sign in [1.0, -1.0] {
      rows.extend(axis.iter().map(|value| sign * spread * value + 5.0));
    }
  }

  let pca = Pca::fit(&rows, 4)?;
  let total: f64 = spreads.iter().map(|spread| spread * spread).sum();

  for (component, (axis, spread)) in axes.iter().zip(spreads).enumerate() {
    let direction = &pca.directions[component * 4..(component + 1) * 4];
    let cosine: f64 = direction.iter().zip(axis).map(|(a, b)| a * b).sum();

    assert!(
      (cosine.abs() - 1.0).abs() < 1e-12,
      "component {component}: {direction:?}"
    );
    assert!((pca.explained[component] - spread * spread / total).abs() < 1e-12);

    let largest = direction.iter().copied().fold(
      0.0_f64,
      |best, value| if value.abs() > best.abs() { value } else { best },
    );
    assert!(largest > 0.0, "the largest loading is positive");
  }

  Ok(())
}

#[test]
fn reports_and_projections_are_stored_once_and_read_back() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let built = space(Carries::Stimulus)?;
  let (labels, _) = publish_labels(&store, &built.labels)?;
  let built = built.with_labels_key(labels.key());
  let facts = facts(decodability(true));

  let (first, made) = report(&store, &built, Some("test"), &facts, &Cancel::new())?;
  let (again, found) = report(&store, &built, Some("test"), &facts, &Cancel::new())?;

  assert_eq!((made, found), (Outcome::Created, Outcome::Hit));
  assert_eq!(first, again);

  let (points, made) = project(&store, &built, Method::Pca, Some("test"), &Cancel::new())?;
  let (read, found) = project(&store, &built, Method::Pca, Some("test"), &Cancel::new())?;

  assert_eq!((made, found), (Outcome::Created, Outcome::Hit));
  assert_eq!(points, read);
  assert_eq!(points.rows.len(), (SUBJECTS * STIMULI) as usize);
  assert!(points.head.caption.contains("not evidence"));

  Ok(())
}

#[test]
fn a_lens_run_twice_leaves_one_pin_each_on_its_projection_and_report() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let built = space(Carries::Stimulus)?;
  let (labels, _) = publish_labels(&store, &built.labels)?;
  let built = built.with_labels_key(labels.key());
  let facts = facts(decodability(true));
  let run = Key::from_bytes([7; 32]);

  for _ in 0..2 {
    let (points, _) = project(&store, &built, Method::Pca, Some("test"), &Cancel::new())?;
    report(&store, &built, Some("test"), &facts, &Cancel::new())?;

    let projection = projection_recipe(
      built.embeddings,
      built.labels_key,
      Method::Pca,
      Some("test"),
      &points.head.params,
    )?;
    let made = report_recipe(built.embeddings, built.labels_key, Some("test"), &facts)?;
    pin_outputs(&store, &run, Some("test"), Method::Pca, &projection.key(), &made.key())?;
  }

  let pins = store.pins_with_prefix(LENS_PIN_PREFIX)?;

  assert_eq!(pins.len(), 2);

  for (name, kind) in [
    (projection_pin(&run, Some("test"), Method::Pca), "lens.projection"),
    (report_pin(&run, Some("test")), "lens.report"),
  ] {
    let key = store.pinned(&name)?.ok_or("pin missing")?;
    let artifact = store.get(&key)?.ok_or("pinned artifact missing")?;

    assert_eq!(artifact.manifest.recipe.kind, kind);
  }

  Ok(())
}

/// `space` with its labels stored under another key, as a second run's labels would be.
fn relabelled(space: &Space, byte: u8) -> Space {
  space.clone().with_labels_key(Key::from_bytes([byte; 32]))
}

#[test]
fn two_runs_on_the_same_readings_compare_once_with_a_chance_level_below_their_cka() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let a = space(Carries::Stimulus)?;
  let twin = relabelled(&a, 5);
  let other = relabelled(&space(Carries::Subject)?, 4);

  let (first, made) = compare(&store, &a, &twin, Some("test"), &Cancel::new())?;
  let (again, found) = compare(&store, &a, &twin, Some("test"), &Cancel::new())?;

  assert_eq!((made, found), (Outcome::Created, Outcome::Hit));
  assert_eq!(first, again);
  assert!(first.value.is_some_and(|value| (value - 1.0).abs() < 1e-9), "{first:?}");
  assert!(first.chance.is_some_and(|chance| chance < 0.5), "{first:?}");
  assert_eq!(first.p_permutation, Some(1.0 / 20.0));
  assert_eq!(first.rows, (SUBJECTS * STIMULI) as usize);

  let (unrelated, _) = compare(&store, &a, &other, Some("test"), &Cancel::new())?;

  assert!(unrelated.value.is_some_and(|value| value < 0.9), "{unrelated:?}");

  Ok(())
}

#[test]
fn runs_whose_rows_index_different_readings_are_never_compared() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let a = space(Carries::Stimulus)?;
  let mut b = relabelled(&a, 6);
  b.labels.head.readings = Key::from_bytes([9; 32]);

  let refused = compare(&store, &a, &b, Some("test"), &Cancel::new());

  assert!(matches!(refused, Err(LensError::Unmatched(_))), "{refused:?}");

  Ok(())
}
