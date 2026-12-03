//! The `caton` experiment of the real catalogue: its base recipe is the brain module under D-SigLIP at the settings
//! it promises, each arm changes only what its name says, the controls move the key and the real pairing does not,
//! its first protocol holds out one tenth of the sentences for every subject at once, and one epoch of its base
//! recipe, made small, trains on synthetic fixated words, one reading per word, and writes its embeddings, their
//! labels and its held-out report; its ridge arm fits the linear baseline on the same readings and scores it alike.

use std::error::Error;

use serde_json::json;
use the_store::{Cancel, Store};
use the_train::RunSpec;
use the_train::catalog::Catalog;
use the_train::guard::{GuardError, HeldOutFrame};
use the_train::keys::{CLAMPED_FEED_VERSION, feed_version};
use the_train::lifecycle::Outcome;
use the_train::parts::{LossPart, ModelPart, Program, SamplerPart};
use the_train::recipe::{Control, Exec, Recipe};
use the_train::testing::{HashedText, scratch_spec_under, test_compute, workspace};
use the_verdict::MetricName;
use the_view::{Role, View, testing};

/// What a test returns.
type TestResult = Result<(), Box<dyn Error>>;

/// Sentences whose words recur, so a held-out sentence's words are among the training text's: what a vocabulary
/// gallery needs to score it.
const SHARED: [&str; 9] = [
  "the cat sat",
  "a dog ran far away",
  "the dog sat",
  "a cat ran",
  "the bird ran far",
  "a bird sat",
  "the cat ran away",
  "a dog sat far",
  "the bird ran",
];

/// The real catalogue.
fn catalogue() -> Result<Catalog, Box<dyn Error>> {
  Ok(Catalog::load(&workspace()?)?)
}

#[test]
fn the_base_recipe_is_the_brain_module_under_the_sigmoid_loss_at_its_settings() -> TestResult {
  let base = catalogue()?.recipe("caton", Some("base"))?;
  let keyed = base.keyed();

  assert!(matches!(base.model, ModelPart::BrainModule(_)));
  assert!(matches!(base.loss, LossPart::DSiglip(_)));
  assert!(matches!(base.sampler, SamplerPart::Uniform(_)));
  assert_eq!(base.sampler.batch(), 16, "sentences a step: about 200 words");
  assert_eq!(base.program, Program::Contrastive);
  assert_eq!(base.control, Control::None);
  assert_eq!(keyed["optim"]["lr"], json!(1e-4));
  assert_eq!((base.budget.epochs, base.budget.patience), (50, 10));
  assert_eq!(keyed["view"]["window"], json!({ "onset_ms": [0, 600] }));
  assert_eq!(keyed["view"]["rate_hz"], json!(100.0));
  assert_eq!(keyed["model"]["window"], json!(60), "0.6 s at 100 Hz");
  assert_eq!(keyed["model"]["brain"]["shift"], json!(4), "40 ms at 100 Hz");
  assert_eq!(keyed["model"]["brain"]["gain"], json!(0.1));
  assert_eq!(keyed["model"]["brain"]["spatial_dropout"], json!(0.2));
  assert_eq!(keyed["select"]["gallery"], json!({ "kind": "vocab", "top": 250 }));
  assert_eq!(keyed["fit"]["clamp"], json!(5.0));
  assert_eq!(
    keyed["fit"]["per"],
    json!("subject"),
    "each subject z-scored on its own training rows"
  );
  assert_eq!(
    base
      .fit_spec_under(&the_view::Protocol::HoldOutStimuli { percent: 10 })
      .map(|fit| fit.per()),
    Some(the_view::Per::Subject)
  );
  assert_eq!(
    base.fit_spec_under(&the_view::Protocol::Loso).map(|fit| fit.per()),
    Some(the_view::Per::Pool),
    "pooled where the held-out subject has no training rows"
  );
  assert_eq!(
    feed_version(&base),
    CLAMPED_FEED_VERSION,
    "a clamped recipe is keyed apart from every run packed before the device clamped"
  );
  assert!(
    keyed.get("control").is_none(),
    "the real pairing adds nothing to the key"
  );

  Ok(())
}

#[test]
fn each_arm_changes_only_what_its_name_says() -> TestResult {
  let catalog = catalogue()?;
  let base = catalog.recipe("caton", Some("base"))?;
  let expected: [(&str, &[&str]); 9] = [
    ("clip", &["/loss"]),
    ("no_subject_layer", &["/model/brain/subject_layer"]),
    ("no_context", &["/model/brain/context"]),
    ("window_3s", &["/model/window", "/view/window"]),
    ("noise", &["/control"]),
    ("shuffled", &["/control"]),
    ("ridge", &["/program"]),
    ("eog_only", &["/view/channels", "/model/channels"]),
    ("base", &[]),
  ];
  let arms: Vec<&str> = catalog
    .experiment("caton")?
    .arms
    .iter()
    .map(|arm| arm.name.as_str())
    .collect();

  assert_eq!(
    arms,
    [
      "base",
      "clip",
      "no_subject_layer",
      "no_context",
      "window_3s",
      "noise",
      "shuffled",
      "ridge",
      "eog_only"
    ]
  );

  for (arm, prefixes) in expected {
    let recipe = catalog.recipe("caton", Some(arm))?;
    let differences = base.diff(&recipe);

    assert_eq!(differences.is_empty(), prefixes.is_empty(), "{arm}: {differences:?}");
    assert!(
      differences
        .iter()
        .all(|difference| prefixes.iter().any(|prefix| difference.path.starts_with(prefix))),
      "{arm} changes only {prefixes:?}: {differences:?}"
    );
    assert_eq!(
      recipe.keyed() == base.keyed(),
      prefixes.is_empty(),
      "{arm}: every change is keyed"
    );
  }

  Ok(())
}

#[test]
fn a_control_reads_back_and_noise_is_refused_outside_the_windowed_layout() -> TestResult {
  let base = catalogue()?.recipe("caton", Some("base"))?;

  for control in ["noise", "shuffled", "none"] {
    let recipe = base.with("control", json!(control))?;

    assert_eq!(
      Recipe::from_value(recipe.keyed_with_exec())?,
      recipe,
      "{control} reads back"
    );
  }

  let encoder = Recipe::parse("control = \"noise\"\n[text]\nmodel = \"tiny-bert\"\n");
  let error = encoder.err().ok_or("noise under the encoder is refused")?;

  assert!(error.to_string().starts_with("`control` \"noise\" needs"), "{error}");
  assert!(
    Recipe::parse("control = \"loud\"\n").is_err(),
    "an unknown control is refused"
  );

  Ok(())
}

#[test]
fn the_first_protocol_holds_out_a_tenth_of_the_sentences_for_every_subject() -> TestResult {
  let catalog = catalogue()?;
  let entry = catalog.experiment("caton")?;

  assert_eq!(entry.protocols, ["hold_out_stimuli", "hold_out_groups", "loso"]);

  let protocol = catalog.protocol("hold_out_stimuli")?;

  assert_eq!(
    protocol.view_protocol()?,
    the_view::Protocol::HoldOutStimuli { percent: 10 }
  );
  assert_eq!(
    protocol.validation, 0,
    "a share of the sentences validates, not named subjects"
  );

  Ok(())
}

/// The base recipe made small (every stage of the brain module kept, at widths a test trains in seconds) under the
/// first protocol at a fifth of the sentences, its spec on `store`'s `reading` dataset.
fn small_spec(store: &Store) -> Result<RunSpec, Box<dyn Error>> {
  let catalog = catalogue()?;
  let base = catalog.recipe("caton", Some("base"))?;
  // Nine sentences hold none out at a tenth: a fifth are held out, the protocol otherwise the catalogue's.
  let mut protocol = catalog.protocol("hold_out_stimuli")?.clone();
  protocol.percent = Some(20);
  let view = View::open(store, "reading")?;
  let epochs = view.epochs(&base.epoch("eeg")?)?;
  let channels = view.frame(&epochs, &base.signal())?.channels().len();
  // Every stage of the brain module kept, at widths a test trains in seconds; everything else is the base recipe's.
  let recipe = base
    .with("model.channels", json!(channels))?
    .with(
      "model.brain",
      json!({ "virtual_channels": 8, "fourier": 2, "subjects": 4, "blocks": 2, "width": 8 }),
    )?
    .with("model.words", json!({ "width": 16, "heads": 4, "layers": 1 }))?
    .with("model.head", json!({ "kind": "plain", "hidden": 16 }))?
    .with("sampler.batch", json!(8))?
    .with("budget.epochs", json!(1))?
    .with("eval.resamples", json!(50))?
    .with("eval.monitor_resamples", json!(20))?;

  Ok(scratch_spec_under(
    store,
    "reading",
    &["read"],
    recipe,
    protocol,
    (0, 42),
  )?)
}

#[test]
fn every_protocol_of_the_catalogue_asks_at_least_what_its_split_asks_and_held_out_stimuli_no_more_subjects()
-> TestResult {
  let catalog = catalogue()?;

  for name in ["loso", "hold_out_groups", "hold_out_stimuli"] {
    let protocol = catalog.protocol(name)?;
    let asked: Vec<the_ir::Capability> = protocol
      .requires
      .iter()
      .flat_map(|requirement| requirement.options().to_vec())
      .collect();
    let needs = protocol.view_protocol()?.needs();

    assert!(
      needs.iter().all(|need| asked.contains(need)),
      "{name}: {asked:?} lacks some of {needs:?}"
    );
    assert_eq!(
      asked.contains(&the_ir::Capability::SubjectsMulti),
      needs.contains(&the_ir::Capability::SubjectsMulti),
      "{name}: the catalogue and the split agree on several subjects"
    );
  }

  assert_eq!(catalog.protocol("hold_out_stimuli")?.min_subjects, 1);

  Ok(())
}

#[test]
fn one_epoch_of_the_base_recipe_made_small_under_held_out_stimuli_writes_its_embeddings_labels_and_report() -> TestResult
{
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort_of(&store, "reading", 1, &SHARED)?;

  let spec = small_spec(&store)?;
  let compute = test_compute()?;
  let cancel = Cancel::new();

  let ran = the_train::run(&store, &spec, &compute, &Exec::default(), &HashedText, None, &cancel);
  let Outcome::Finished(run) = ran? else {
    return Err("the run did not finish".into());
  };
  let embedded = the_train::embed(&store, &run, &[Role::Test], &compute, &cancel)?;
  let report = the_train::evaluate(&store, &run, &compute, &cancel)?;

  println!("caton base, one epoch, small: {}", report.headline());

  let card: serde_json::Value = the_runs::artifacts::read_json(run.artifact(), the_runs::artifacts::CARD)?;
  assert_eq!(
    card["batch"],
    json!({ "size": 8, "counts": "sentences", "anchors": "batch/anchors" }),
    "a step draws sentences, and each step's word anchors are recorded"
  );
  assert_eq!(card["fit"]["fit"]["per"], json!("subject"), "the fit made, per subject");
  assert_eq!(card["fit"]["clamp"], json!(5.0));
  assert!(!embedded.units.is_empty(), "the held-out readings are embedded");
  assert_eq!(embedded.vectors.len(), embedded.units.len() * embedded.dim);
  assert!(embedded.vectors.iter().all(|value| value.is_finite()));

  let rows: Vec<&[f32]> = embedded.vectors.chunks(embedded.dim).collect();
  let differing = rows.iter().filter(|row| **row != rows[0]).count();

  assert!(
    differing > 0,
    "the held-out readings get vectors of their own, not one vector for all {}",
    rows.len()
  );

  assert_eq!(
    report.report().cards.len(),
    spec.recipe.eval.galleries.len(),
    "one card per gallery"
  );

  // Word readings: each row is a word epoch, labelled with its word index.
  let labels = the_runs::artifacts::labels::find_labels(&store, embedded.key, the_verdict::READINGS_VERSION)?
    .ok_or("the labels are written")?;
  assert!(
    (0..labels.len()).all(|row| labels.word_index(row).is_some()),
    "every word reading has its index"
  );

  // The vocabulary card reports the balanced and unbalanced top-10 beside the word floors.
  let (_, vocab) = report.report().cards.get("vocab:250").ok_or("a vocab:250 card")?;
  let top10 = vocab
    .metrics
    .iter()
    .find(|metric| metric.name == MetricName::Top(10))
    .ok_or("an unbalanced top-10")?;
  let floors: Vec<String> = top10.floors.iter().map(|outcome| outcome.floor.name()).collect();

  println!("{vocab}");
  let balanced = vocab
    .balanced
    .iter()
    .find(|metric| metric.top.k == 10)
    .ok_or("a balanced top-10")?;
  let beside: Vec<&str> = balanced.floors.iter().map(|floor| floor.floor.as_str()).collect();

  assert!(
    beside.contains(&"frequency"),
    "the frequency floor beside the balanced value: {beside:?}"
  );
  assert!(balanced.ci.low <= balanced.top.value && balanced.top.value <= balanced.ci.high);
  assert!(
    matches!(top10.basis.resampled, the_verdict::Resampled::Units { .. }),
    "held-out sentences are resampled whole"
  );
  for floor in ["frequency", "characters:0", "characters:1"] {
    assert!(floors.iter().any(|name| name == floor), "{floor} among {floors:?}");
  }

  Ok(())
}

#[test]
fn the_ridge_arm_maps_word_epochs_to_their_targets_and_scores_every_gallery() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort_of(&store, "reading", 1, &SHARED)?;

  let catalog = catalogue()?;
  let mut protocol = catalog.protocol("hold_out_stimuli")?.clone();
  protocol.percent = Some(20);
  let recipe = catalog
    .recipe("caton", Some("ridge"))?
    .with("eval.resamples", json!(50))?;
  let spec = scratch_spec_under(&store, "reading", &["read"], recipe, protocol, (0, 42))?;
  let cancel = Cancel::new();

  let (report, key) = the_train::ridge::ridge(&store, &spec, &HashedText, &cancel)?;
  println!("caton ridge: {report:?}");

  let factors = the_train::ridge::RIDGE_FACTORS;
  let rows = f64::from(u32::try_from(report.rows[0])?);

  assert_eq!(report.grid.len(), factors.len());
  assert!(
    report
      .grid
      .iter()
      .zip(factors)
      .all(|((ridge, _), factor)| ridge.to_bits() == (factor * rows).to_bits()),
    "each strength a factor of the training rows"
  );

  let chosen = report
    .grid
    .iter()
    .position(|(ridge, _)| ridge.to_bits() == report.ridge.to_bits())
    .ok_or("the strength is the grid's")?;
  assert_eq!(
    report.edge,
    the_train::ridge::GridEdge::of(chosen, factors.len()),
    "an edge is flagged"
  );
  assert!(report.grid.iter().all(|(_, cosine)| cosine.is_finite()));
  assert!(report.rows.iter().all(|&rows| rows > 0), "every role has readings");
  assert_eq!(
    report.cards.len(),
    spec.recipe.eval.galleries.len(),
    "one card per gallery"
  );
  assert!(report.cards.contains_key("vocab:250"));

  let (again, found) = the_train::ridge::ridge(&store, &spec, &HashedText, &cancel)?;
  assert_eq!((again, found), (report, key), "found, not refitted");

  Ok(())
}

#[test]
fn the_held_out_frame_of_a_held_out_stimuli_run_refuses_a_fold_of_another_split() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort_of(&store, "reading", 1, &SHARED)?;

  let spec = small_spec(&store)?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let Outcome::Finished(run) = the_train::run(&store, &spec, &compute, &Exec::default(), &HashedText, None, &cancel)?
  else {
    return Err("the run did not finish".into());
  };

  let view = View::open(&store, "reading")?.tasks(&["read"])?;
  let epochs = view.epochs(&spec.recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, spec.recipe.unit_kind())?;
  let frame_in = |split: the_view::Split| -> Result<the_view::Frame, Box<dyn Error>> {
    Ok(
      view
        .frame(&epochs, &spec.recipe.signal())?
        .fold(&masks, &view.splits(&split)?, 0)?,
    )
  };
  let own = spec.split()?;

  HeldOutFrame::new(frame_in(own)?, &run)?;

  // Another seed draws other test sentences: some of them trained the run, so the frame is refused before any is read.
  let other = own.seed(own.seed + 1);
  let refused = HeldOutFrame::new(frame_in(other)?, &run)
    .err()
    .ok_or("another seed's fold is refused")?;

  assert!(
    matches!(
      refused,
      the_train::error::TrainError::Guard(GuardError::OtherSplit { .. })
    ),
    "{refused}"
  );

  // So is another share of held-out sentences.
  let mut wider = own;
  wider.protocol = the_view::Protocol::HoldOutStimuli { percent: 30 };
  let refused = HeldOutFrame::new(frame_in(wider)?, &run)
    .err()
    .ok_or("another share's fold is refused")?;

  assert!(
    matches!(
      refused,
      the_train::error::TrainError::Guard(GuardError::OtherSplit { .. })
    ),
    "{refused}"
  );

  Ok(())
}

#[test]
fn a_model_left_at_zero_channels_is_built_for_the_frames_kept_channels() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort_of(&store, "reading", 1, &SHARED)?;

  let mut spec = small_spec(&store)?;
  let channels = spec.recipe.keyed()["model"]["channels"].clone();
  spec.recipe = spec.recipe.with("model.channels", json!(0))?;

  let compute = test_compute()?;
  let cancel = Cancel::new();
  let Outcome::Finished(run) = the_train::run(&store, &spec, &compute, &Exec::default(), &HashedText, None, &cancel)?
  else {
    return Err("the run did not finish".into());
  };
  let card: serde_json::Value = the_runs::artifacts::read_json(run.artifact(), the_runs::artifacts::CARD)?;

  assert_eq!(
    card["spec"]["recipe"]["model"]["channels"], channels,
    "the run's recipe names the count it was built for"
  );

  Ok(())
}
