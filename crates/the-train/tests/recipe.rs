//! Order, defaults and float spelling keep a key, a typo is refused, and each slot change re-keys exactly what it
//! should; `[exec]` never moves a key, a view re-keyed with the same bytes moves none, and text targets rebuilt with
//! other bytes under the same key move none.

use serde_json::{Value, json};
use the_ir::Requirement;
use the_store::{BoxError, Cancel, Determinism, Key, Producer, Store};
use the_train::catalog::{Catalog, FoldNames, PlanOptions};
use the_train::keys::{InputRole, InputsBill, RunSpec, bill, line};
use the_train::parts::{self, PARTS, Slot};
use the_train::recipe::Recipe;
use the_train::testing::{demo_catalogue, workspace};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider, write_text_vectors};
use the_view::{View, testing};

/// What a test returns.
type TestResult = Result<(), BoxError>;

/// The neural stream every synthetic fixture writes.
const STREAM: &str = "eeg";

/// The real `berger` recipe file's text.
fn berger_text() -> Result<String, BoxError> {
  Ok(std::fs::read_to_string(
    workspace()?.join("experiments/recipes/berger.toml"),
  )?)
}

/// A text provider with no model: each spec names its model, and the vectors are two fixed unit rows whose first
/// entry is `first`, so two providers that differ in it hold different bytes under one key.
struct Hashed {
  /// The first entry of the first vector.
  first: f32,
}

impl TextProvider for Hashed {
  fn spec(&self, model: &str) -> Result<Value, BoxError> {
    Ok(json!({ "family": "hashed", "model": model }))
  }

  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    _cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    let spec = self.spec(model)?;
    let recipe = the_store::Recipe::new("text.targets", Producer::built_in("the-train/tests/hashed", "1"))
      .params(&json!({ "spec": spec, "level": level }))?
      .input(view.key());

    let first = self.first;
    let second = (1.0 - first * first).sqrt();

    let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, move |dir| {
      Ok(write_text_vectors(dir, &[1, 2], &[first, second, -second, first], 2)?)
    })?;

    Ok(TextHandle {
      targets: artifact.key(),
      vectors: artifact.manifest.group_hash("vectors/"),
      dim: 2,
      pieces: None,
      card: json!({}),
      spec,
    })
  }
}

/// The keys a run of `spec` reads and is.
#[derive(Debug, Clone, PartialEq)]
struct Keys {
  /// The epochs.
  epochs: Key,
  /// The split.
  splits: Key,
  /// The fit, if the recipe fits one.
  fit: Option<Key>,
  /// The text targets.
  targets: Key,
  /// The run.
  run: Key,
}

/// Builds what a run of `spec` reads in `store` and returns its keys and bill.
fn keys(store: &Store, spec: &RunSpec, provider: &Hashed) -> Result<(Keys, InputsBill), BoxError> {
  let tasks: Vec<&str> = spec.tasks.iter().map(String::as_str).collect();
  let view = View::open(store, &spec.dataset)?.tasks(&tasks)?;

  let epochs = view.epochs(&spec.recipe.epoch(STREAM)?)?;
  let masks = view.masks(&epochs, spec.recipe.unit_kind())?;
  let splits = view.splits(&spec.split()?)?;

  let fold = splits
    .folds()
    .iter()
    .position(|fold| fold.held_out == spec.held_out)
    .ok_or("the held-out subject has a fold")?;

  let frame = view
    .frame(&epochs, &spec.recipe.signal())?
    .fold(&masks, &splits, fold)?;
  let fitted = spec.recipe.fit_spec().map(|fit| frame.fit(&fit)).transpose()?;

  let text = provider.resolve(
    store,
    &view,
    spec.recipe.text.model(),
    spec.recipe.text_level(),
    &Cancel::new(),
  )?;
  let bill = bill(store, &frame, fitted.as_ref(), &text, None)?;

  let keys = Keys {
    epochs: epochs.key(),
    splits: splits.key(),
    fit: fitted.map(|fitted| fitted.key()),
    targets: text.targets,
    run: spec.key(&bill)?,
  };

  Ok((keys, bill))
}

/// A store holding `cap_readers` as `demo`, and the first spec of `demo`'s base arm and first seed on it.
fn demo_run() -> Result<(tempfile::TempDir, Store, RunSpec), BoxError> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_readers(&store, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let recipe = catalog.recipe("demo", Some("base"))?;
  let protocol = catalog.protocol("loso")?;

  let folds: Vec<FoldNames> = View::open(&store, "demo")?
    .splits(&protocol.split(&recipe)?)?
    .folds()
    .iter()
    .map(FoldNames::from)
    .collect();

  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    seeds: Some(vec![1]),
    ..PlanOptions::default()
  };

  let spec = catalog
    .specs("demo", "demo", &folds, &options)?
    .into_iter()
    .next()
    .ok_or("one spec")?;

  Ok((root, store, spec))
}

#[test]
fn two_spellings_of_berger_have_one_key() -> TestResult {
  let written = Recipe::parse(&berger_text()?)?;

  // Tables reordered, defaults left out or spelled out, `3e-4` written `0.0003`, `[exec]` left out.
  let respelled = Recipe::parse(
    r#"
    program = "contrastive"

    [eval]
    galleries = [{ kind = "text_length_band", tol = 1 }, { kind = "text" },
                 { kind = "cross_reader_length_band", tol = 1 }, { kind = "cross_reader" }]

    [optim]
    betas = [0.9, 0.999]
    lr = 0.0003
    kind = "adamw"
    grad_cache = { chunk = 0 }

    [text]
    model = "e5-base-v2"

    [model]
    kind = "encoder"
    head = { hidden = 512, kind = "plain" }
    temporal = { stride = 4, kernel = 25, layers = 2, heads = 8, width = 64 }

    [view]
    policy = "largest"
    kind = "fixation"

    [loss]
    max_scale = 100
    kind = "info_nce"
    "#,
  )?;

  assert_eq!(written.keyed(), respelled.keyed(), "one typed value");

  let (_root, _store, spec) = demo_run()?;
  let bill = InputsBill {
    reads: Vec::new(),
    text: json!({}),
  };

  let key = |recipe: &Recipe| -> Result<Key, BoxError> {
    let spec = RunSpec {
      recipe: recipe.clone(),
      ..spec.clone()
    };

    Ok(spec.key(&bill)?)
  };

  assert_eq!(key(&written)?, key(&respelled)?, "one run key");

  Ok(())
}

/// Renaming the windowed kind moves no byte of an encoder recipe: `berger`'s run key, its model part and the
/// encoder's row of the parts listing stay where they were.
#[test]
fn renaming_the_windowed_kind_moves_no_encoder_key() -> TestResult {
  let berger = Recipe::parse(&berger_text()?)?;

  let (_root, _store, spec) = demo_run()?;
  let bill = InputsBill {
    reads: Vec::new(),
    text: json!({}),
  };
  let key = |recipe: &Recipe| -> Result<Key, BoxError> {
    let spec = RunSpec {
      recipe: recipe.clone(),
      ..spec.clone()
    };

    Ok(spec.key(&bill)?)
  };

  let encoder = key(&berger)?;
  println!("berger's run key: {}", encoder.to_hex());

  assert_eq!(
    encoder.to_hex(),
    "d763d2c0c4af8d2ad2e913ff268beec0ff37e1fb3fff627393d99aaf50f6f0db",
    "berger's run key"
  );

  let model = |recipe: &Recipe| recipe.parts().into_iter().find(|part| part.slot == Slot::Model);
  let part = model(&berger).ok_or("berger has a model part")?;

  assert_eq!((part.slot, part.kind, part.version), (Slot::Model, "encoder", 2));

  let listed: Vec<(&str, u32)> = PARTS
    .iter()
    .filter(|part| part.slot == Slot::Model)
    .map(|part| (part.kind, part.version))
    .collect();

  assert_eq!(listed, [("brainmodule", 1), ("encoder", 2), ("windowed", 3)]);

  let windowed = berger.with("model.kind", json!("windowed"))?;
  let part = model(&windowed).ok_or("the windowed recipe has a model part")?;

  assert_ne!(key(&windowed)?, encoder, "another kind, another key");
  assert_eq!((part.slot, part.kind, part.version), (Slot::Model, "windowed", 3));

  Ok(())
}

#[test]
fn a_recipe_written_as_toml_reads_back_with_the_same_key() -> TestResult {
  let (_root, _store, spec) = demo_run()?;
  let bill = InputsBill {
    reads: Vec::new(),
    text: json!({}),
  };
  let key = |recipe: &Recipe| -> Result<Key, BoxError> {
    let spec = RunSpec {
      recipe: recipe.clone(),
      ..spec.clone()
    };

    Ok(spec.key(&bill)?)
  };

  let berger = Recipe::parse(&berger_text()?)?;
  let changed = berger.with("exec.device", json!("cpu"))?.with("loss.band", json!(2))?;

  for recipe in [&berger, &changed, &spec.recipe] {
    let text = recipe.to_toml()?;
    let read = Recipe::parse(&text)?;

    assert_eq!(&read, recipe, "{text}");
    assert_eq!(read.keyed(), recipe.keyed());
    assert_eq!(key(&read)?, key(recipe)?, "one run key");
    assert_eq!(read.to_toml()?, text, "writing is stable");
  }

  Ok(())
}

#[test]
fn a_typo_is_refused_and_named() -> TestResult {
  let typo = berger_text()?.replace(
    "head = { kind = \"plain\", hidden = 512 }",
    "head = { kind = \"plain\", hiden = 64 }",
  );
  let refused = Recipe::parse(&typo).err().ok_or("a typo is refused")?;

  assert!(refused.to_string().contains("hiden"), "{refused}");
  assert!(Recipe::parse(&format!("{}\ncolour = \"blue\"\n", berger_text()?)).is_err());

  Ok(())
}

#[test]
fn a_kind_that_is_not_built_is_refused_as_unknown_with_the_slot_s_parts() -> TestResult {
  for (slot, kind) in [
    (Slot::Loss, "consensus"),
    (Slot::Model, "eegnet"),
    (Slot::View, "onset"),
  ] {
    let text = format!("[{slot}]\nkind = \"{kind}\"\n[text]\nmodel = \"m\"\n");
    let refused = Recipe::parse(&text)
      .err()
      .ok_or("an unbuilt kind is refused")?
      .to_string();

    assert!(
      refused.contains(&format!("{slot}: no part is called `{kind}`")),
      "{refused}"
    );
  }

  let refused = Recipe::parse("program = \"policy\"\n[text]\nmodel = \"m\"\n")
    .err()
    .ok_or("an unbuilt program is refused")?
    .to_string();

  assert!(refused.contains("choose one of contrastive"), "{refused}");

  Ok(())
}

#[test]
fn matrices_only_decay_is_refused_under_the_windowed_kind() -> TestResult {
  let berger = Recipe::parse(&berger_text()?)?;
  let windowed = berger.with("model.kind", json!("windowed"))?;

  assert!(windowed.with("optim.decay", json!("matrices")).is_err());
  assert!(berger.with("optim.decay", json!("matrices")).is_ok());

  Ok(())
}

#[test]
fn a_swap_resets_the_slot_and_an_unknown_path_is_refused() -> TestResult {
  let berger = Recipe::parse(&berger_text()?)?;
  let windowed = berger.with("model.kind", json!("windowed"))?;

  // The windowed model takes its own defaults: 40 filters, not the encoder's 32.
  assert_eq!(windowed.keyed()["model"]["filters"], json!(40));
  assert!(
    berger
      .diff(&windowed)
      .iter()
      .all(|difference| difference.path.starts_with("/model"))
  );

  for path in ["loss.bandd", "loss.band.width", "", "nothing", "optim.betas.2"] {
    assert!(berger.with(path, json!(2)).is_err(), "{path} is refused");
  }

  assert_eq!(
    berger.with("optim.betas.1", json!(0.98))?.keyed()["optim"]["betas"],
    json!([0.9, 0.98])
  );

  Ok(())
}

#[test]
fn exec_never_moves_a_key() -> TestResult {
  let berger = Recipe::parse(&berger_text()?)?;

  for (path, value) in [
    ("exec.device", json!("cpu")),
    ("exec.feed", json!("stream")),
    ("exec.checkpoint.secs", json!(30)),
    ("exec.slots", json!(4)),
    ("exec.eval_device", json!("flex")),
  ] {
    let changed = berger.with(path, value)?;

    assert_eq!(berger.keyed(), changed.keyed(), "{path}");
    assert_eq!(
      berger.diff(&changed).len(),
      1,
      "{path} is still a difference of the whole recipe"
    );
  }

  Ok(())
}

/// The fields a part leaves out of its keyed form at their default, by kind and name.
const LEFT_OUT_AT_DEFAULT: [(&str, &str); 9] = [
  ("registry", "layer"),
  ("zscore", "clamp"),
  ("zscore", "per"),
  ("fixation", "lowpass_hz"),
  ("fixation", "demean"),
  ("fixation", "channels"),
  ("trial", "lowpass_hz"),
  ("trial", "demean"),
  ("trial", "channels"),
];

#[test]
fn the_parts_listing_is_sorted_and_every_default_reads_back() -> TestResult {
  let order: Vec<(&str, &str)> = PARTS.iter().map(|part| (part.slot.name(), part.kind)).collect();
  let mut sorted = order.clone();
  sorted.sort_unstable();

  assert_eq!(order, sorted, "sorted by slot then kind");

  for part in PARTS {
    // The part's defaults, as the slot writes them back from its kind alone.
    let minimal = match part.slot {
      Slot::Program => json!(part.kind),
      Slot::Eval => json!({}),
      _ => json!({ "kind": part.kind }),
    };
    let defaults = parts::normalize(part.slot, minimal)?;

    let Value::Object(mut spelled) = defaults.clone() else {
      assert!(
        part.fields.is_empty(),
        "{}.{} has fields but no table",
        part.slot,
        part.kind
      );
      continue;
    };

    let mut names: Vec<&str> = spelled
      .keys()
      .map(String::as_str)
      .filter(|name| *name != "kind")
      .collect();
    // A field left out of the keyed form at its default (so keys made before it stay put) is listed but not spelled;
    // the read-back below proves its default text is that default.
    let mut fields: Vec<&str> = part
      .fields
      .iter()
      .map(|field| field.name)
      .filter(|name| names.contains(name) || !LEFT_OUT_AT_DEFAULT.contains(&(part.kind, *name)))
      .collect();
    names.sort_unstable();
    fields.sort_unstable();
    assert_eq!(
      names, fields,
      "{}.{}: the listed fields are the table's",
      part.slot, part.kind
    );

    // Every default text, read as TOML, is the default.
    for field in part.fields {
      let document: toml::Table = toml::from_str(&format!("value = {}", field.default))?;
      spelled.insert(field.name.to_owned(), serde_json::to_value(&document["value"])?);
    }

    let read = parts::normalize(part.slot, Value::Object(spelled))?;
    assert_eq!(
      read, defaults,
      "{}.{}: a default text is not the default",
      part.slot, part.kind
    );
  }

  Ok(())
}

#[test]
fn a_trial_cohort_meets_every_need_of_the_trial_recipe_and_not_the_fixation_views() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_trial_cohort(&store, "trials")?;
  let view = View::open(&store, "trials")?;
  let index = view.dataset().index();

  // The needs name capabilities the IR computes from the data: a dataset of cued trials meets the trial recipe's.
  let recipe = Recipe::parse(&std::fs::read_to_string(
    demo_catalogue().join("recipes/demo-trials.toml"),
  )?)?;
  let needs = recipe.requires();

  assert!(!needs.is_empty(), "the trial recipe needs something");
  assert_eq!(index.unmet(&needs), Vec::<&Requirement>::new());

  // A part whose need the data lacks is refused: the cohort has no fixations.
  let fixation = PARTS
    .iter()
    .find(|part| part.slot == Slot::View && part.kind == "fixation")
    .ok_or("the view slot has a fixation part")?;
  let wanted: Vec<Requirement> = fixation.requires.requirements().collect();

  assert_eq!(index.unmet(&wanted).len(), wanted.len(), "{wanted:?}");

  Ok(())
}

#[test]
fn each_slot_change_re_keys_exactly_what_it_should() -> TestResult {
  let (_root, store, base) = demo_run()?;
  let provider = Hashed { first: 1.0 };
  let (before, _) = keys(&store, &base, &provider)?;

  // Which keys a change must move, in the order epochs, splits, fit, targets, run; every other must stay.
  let table: [(&str, Value, [bool; 5]); 12] = [
    ("exec.feed", json!("stream"), [false, false, false, false, false]),
    ("exec.checkpoint.secs", json!(30), [false, false, false, false, false]),
    ("replicate", json!("again"), [false, false, false, false, true]),
    ("loss.band", json!(2), [false, false, false, false, true]),
    ("model.dropout", json!(0.2), [false, false, false, false, true]),
    ("optim.lr", json!(0.002), [false, false, false, false, true]),
    ("schedule.kind", json!("constant"), [false, false, false, false, true]),
    ("text.model", json!("another"), [false, false, false, true, true]),
    ("fit.kind", json!("none"), [false, false, true, false, true]),
    ("view.reference", json!("average"), [false, false, true, false, true]),
    ("view.rate_hz", json!(125), [false, false, true, false, true]),
    (
      "view.window",
      json!({ "onset_ms": [0, 200] }),
      [true, false, true, false, true],
    ),
  ];

  for (path, value, expected) in table {
    let spec = RunSpec {
      recipe: base.recipe.with(path, value)?,
      ..base.clone()
    };
    let (after, _) = keys(&store, &spec, &provider)?;

    let moved = [
      before.epochs != after.epochs,
      before.splits != after.splits,
      before.fit != after.fit,
      before.targets != after.targets,
      before.run != after.run,
    ];

    assert_eq!(moved, expected, "{path}: [epochs, splits, fit, targets, run]");
  }

  // A seed moves the run alone: its fold's split is drawn with the protocol's split seed.
  let reseeded = RunSpec {
    seed: 2,
    ..base.clone()
  };
  let (after, _) = keys(&store, &reseeded, &provider)?;

  assert_eq!(
    Keys {
      run: before.run,
      ..after.clone()
    },
    before
  );
  assert_ne!(after.run, before.run);

  Ok(())
}

#[test]
fn a_view_re_keyed_with_the_same_bytes_moves_no_run_key() -> TestResult {
  let (_root, store, spec) = demo_run()?;
  let (_, bill) = keys(&store, &spec, &Hashed { first: 1.0 })?;

  // The epochs artifact published again under another producer version: another key, the same bytes.
  let epochs = &bill.reads[0];
  assert_eq!(epochs.role, InputRole::Epochs);

  let original = store.get(&epochs.key)?.ok_or("the epochs are in the store")?;
  let recipe = the_store::Recipe::new("view.epochs", Producer::built_in("the-view/epochs", "rekeyed"));

  let (copy, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    for file in &original.manifest.files {
      let to = dir.join(&file.path);
      std::fs::create_dir_all(to.parent().ok_or("a file has a folder")?)?;
      std::fs::copy(original.path(&file.path)?, to)?;
    }

    Ok(())
  })?;

  assert_ne!(copy.key(), epochs.key);

  let mut rekeyed = bill.clone();
  rekeyed.reads[0] = line(&store, InputRole::Epochs, copy.key(), None)?;

  assert_ne!(rekeyed.reads[0].key, bill.reads[0].key);
  assert_eq!(spec.key(&rekeyed)?, spec.key(&bill)?, "same bytes, same run");

  // Other bytes in the same place do move it.
  let mut other = bill.clone();
  other.reads[0].content = bill.reads[1].content;
  assert_ne!(spec.key(&other)?, spec.key(&bill)?);

  Ok(())
}

#[test]
fn text_targets_rebuilt_with_other_bytes_under_the_same_key_move_no_run_key() -> TestResult {
  let (_root, store, spec) = demo_run()?;
  let (_root_b, store_b, _) = demo_run()?;

  let (a, bill_a) = keys(&store, &spec, &Hashed { first: 1.0 })?;
  let (b, bill_b) = keys(&store_b, &spec, &Hashed { first: 0.6 })?;

  let text = |bill: &InputsBill| bill.reads.iter().find(|line| line.role == InputRole::Text).cloned();
  let (text_a, text_b) = (text(&bill_a).ok_or("a text line")?, text(&bill_b).ok_or("a text line")?);

  assert_eq!(text_a.key, text_b.key, "one key");
  assert_ne!(text_a.content, text_b.content, "two contents");
  assert_eq!(a.run, b.run, "one run key");

  Ok(())
}

#[test]
fn the_fixed_arm_moves_the_epochs_and_no_part_split_or_text() -> TestResult {
  let catalog = Catalog::load(&workspace()?)?;
  let base = catalog.recipe("berger", Some("base"))?;
  let fixed = catalog.recipe("berger", Some("fixed"))?;

  let differences: Vec<String> = base
    .diff(&fixed)
    .into_iter()
    .map(|difference| difference.path)
    .collect();
  assert_eq!(differences, ["/view/window"]);
  assert_eq!(base.parts(), fixed.parts());
  assert_eq!(base.requires(), fixed.requires());

  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::reading_cohort(&store, "reading")?;
  let view = View::open(&store, "reading")?;

  let protocol = catalog.protocol("loso")?;
  let provider = Hashed { first: 1.0 };
  let cancel = Cancel::new();

  let targets = |recipe: &Recipe| provider.resolve(&store, &view, recipe.text.model(), recipe.text_level(), &cancel);

  assert_ne!(
    view.epochs(&base.epoch(STREAM)?)?.key(),
    view.epochs(&fixed.epoch(STREAM)?)?.key()
  );
  assert_eq!(
    view.splits(&protocol.split(&base)?)?.key(),
    view.splits(&protocol.split(&fixed)?)?.key()
  );
  assert_eq!(targets(&base)?.targets, targets(&fixed)?.targets);

  Ok(())
}
