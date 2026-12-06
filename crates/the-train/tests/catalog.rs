//! The real catalogue parses and every scheduled triple is met by the registry; the demo catalogue parses, plans one
//! run per arm, fold and seed on its fixtures, and needs nothing they lack; three seeds of a fold share one splits
//! key; every rule of the catalogue refuses what breaks it; one run's spec, from the catalogue or a scratch recipe,
//! has the key the plan gives that run; the runs worth warming are one per distinct recipe; and a recipe file's
//! protocol is the one named or the catalogue's only one.

use std::collections::BTreeSet;
use std::error::Error;

use the_ir::Requirement;
use the_store::{Cancel, Store};
use the_train::catalog::{Catalog, CatalogError, FoldNames, PlanOptions, ProtocolName};
use the_train::contrastive::run_key;
use the_train::error::TrainError;
use the_train::keys::RunSpec;
use the_train::testing::{HashedText, demo_catalogue, demo_plan_options, demo_stores, loso, workspace};
use the_view::{View, testing};

/// What a test returns.
type TestResult = Result<(), Box<dyn Error>>;

/// A store holding the demo catalogue's two datasets: `cap_readers` as `demo` and `cap_trial_cohort` as
/// `demo-trials`.
fn demo_store() -> Result<(tempfile::TempDir, Store), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;

  demo_stores(&store)?;

  Ok((root, store))
}

/// The folds of `experiment`'s protocol on its dataset, by name, from the split the protocol draws.
fn folds(catalog: &Catalog, store: &Store, experiment: &str) -> Result<Vec<FoldNames>, Box<dyn Error>> {
  let entry = catalog.experiment(experiment)?;
  let recipe = catalog.recipe(experiment, None)?;
  let protocol = catalog.protocol(&entry.protocols[0])?;

  Ok(
    View::open(store, &entry.datasets[0])?
      .splits(&protocol.split(&recipe)?)?
      .folds()
      .iter()
      .map(FoldNames::from)
      .collect(),
  )
}

/// Whichever requirement of `requires` the dataset `id` of `store` does not meet.
fn unmet(store: &Store, id: &str, requires: &[Requirement]) -> Result<Vec<String>, Box<dyn Error>> {
  let view = View::open(store, id)?;

  Ok(
    view
      .dataset()
      .index()
      .unmet(requires)
      .iter()
      .map(ToString::to_string)
      .collect(),
  )
}

#[test]
fn the_real_catalogue_parses() -> TestResult {
  let catalog = Catalog::load(&workspace()?)?;
  let berger = catalog.experiment("berger")?;
  let windowed = catalog.experiment("berger-windowed")?;

  let arms: Vec<&str> = berger.arms.iter().map(|arm| arm.name.as_str()).collect();
  assert_eq!(arms, ["base", "fixed"]);

  // `extends` copies the recipe, arms, seeds and tasks; `set` swaps the model alone.
  assert_eq!(
    (&windowed.arms, &windowed.seeds, &windowed.tasks),
    (&berger.arms, &berger.seeds, &berger.tasks)
  );

  let differences = catalog
    .recipe("berger", None)?
    .diff(&catalog.recipe("berger-windowed", None)?);
  assert!(
    !differences.is_empty()
      && differences
        .iter()
        .all(|difference| difference.path.starts_with("/model"))
  );

  Ok(())
}

#[test]
fn a_run_naming_no_protocol_takes_the_default_and_hold_out_groups_is_listed_with_its_groups() -> TestResult {
  let catalog = Catalog::load(&workspace()?)?;

  assert_eq!(catalog.choose_protocol(None)?.name, ProtocolName::Loso);

  let groups = catalog.choose_protocol(Some("hold_out_groups"))?;

  assert_eq!(
    (groups.name, groups.groups, groups.default),
    (ProtocolName::HoldOutGroups, Some(2), false)
  );

  Ok(())
}

#[test]
fn every_scheduled_triple_of_the_real_catalogue_is_met_by_the_registry() -> TestResult {
  let workspace = workspace()?;
  let catalog = Catalog::load(&workspace)?;
  let registry: toml::Table = toml::from_str(&std::fs::read_to_string(workspace.join("datasets/registry.toml"))?)?;

  let cards = registry["dataset"].as_array().ok_or("the registry lists datasets")?;
  let mut triples = 0;

  for experiment in &catalog.experiments {
    for protocol in &experiment.protocols {
      let protocol = catalog.protocol(protocol)?;

      for dataset in &experiment.datasets {
        let card = cards
          .iter()
          .find(|card| card["id"].as_str() == Some(dataset))
          .ok_or_else(|| format!("{}: {dataset} is not in the registry", experiment.name))?;

        let capabilities: BTreeSet<&str> = card["capabilities"]
          .as_array()
          .ok_or("a card lists capabilities")?
          .iter()
          .filter_map(toml::Value::as_str)
          .collect();

        for requirement in experiment.requires.iter().chain(&protocol.requires) {
          assert!(
            requirement
              .options()
              .iter()
              .any(|option| capabilities.contains(option.name())),
            "{} on {dataset}: the registry's capabilities lack {requirement}",
            experiment.name
          );
        }

        let subjects = card["subjects"].as_integer().ok_or("a card counts its subjects")?;
        assert!(
          subjects >= i64::from(protocol.min_subjects),
          "{} on {dataset}",
          experiment.name
        );

        triples += 1;
      }
    }
  }

  assert!(triples > 0, "the catalogue schedules something");

  Ok(())
}

#[test]
fn the_demo_catalogue_parses_and_its_arm_changes_the_band_alone() -> TestResult {
  let catalog = Catalog::read(&demo_catalogue())?;

  let base = catalog.recipe("demo", None)?;
  let differences = base.diff(&catalog.recipe("demo", Some("band2"))?);
  let paths: Vec<&str> = differences.iter().map(|difference| difference.path.as_str()).collect();

  assert_eq!(paths, ["/loss/band"]);
  assert_eq!(base, catalog.recipe("demo", Some("base"))?);

  assert_eq!(base.text.model(), "tiny-bert");
  assert_eq!(catalog.recipe("demo-trials", None)?.text.model(), "tiny-bert");

  Ok(())
}

#[test]
fn the_demo_plans_one_run_per_arm_fold_and_seed() -> TestResult {
  let catalog = Catalog::read(&demo_catalogue())?;
  let (_root, store) = demo_store()?;

  for (experiment, dataset) in [("demo", "demo"), ("demo-trials", "demo-trials")] {
    let entry = catalog.experiment(experiment)?;
    let folds = folds(&catalog, &store, experiment)?;
    let specs = catalog.specs(experiment, dataset, &folds, &PlanOptions::default())?;

    assert!(!folds.is_empty(), "{experiment} has folds");
    assert_eq!(
      specs.len(),
      entry.arms.len() * folds.len() * entry.seeds.len(),
      "{experiment}"
    );

    let cells: BTreeSet<(&str, &str, u64)> = specs
      .iter()
      .map(|spec| (spec.arm.as_str(), spec.held_out.as_str(), spec.seed))
      .collect();
    assert_eq!(cells.len(), specs.len(), "{experiment}: no run twice");

    let names: BTreeSet<String> = specs.iter().map(RunSpec::name).collect();
    assert_eq!(names.len(), specs.len());
  }

  // Narrowed by arm, fold and seed.
  let folds = folds(&catalog, &store, "demo")?;
  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    folds: Some(vec![folds[0].held_out.clone(), folds[1].held_out.clone()]),
    seeds: Some(vec![1]),
    ..PlanOptions::default()
  };
  assert_eq!(catalog.specs("demo", "demo", &folds, &options)?.len(), 2);

  let unknown = PlanOptions {
    seeds: Some(vec![99]),
    ..PlanOptions::default()
  };
  assert!(
    catalog.specs("demo", "demo", &folds, &unknown).is_err(),
    "a seed the catalogue lacks"
  );
  assert!(
    catalog.specs("demo", "zuco1", &folds, &PlanOptions::default()).is_err(),
    "not scheduled there"
  );

  Ok(())
}

#[test]
fn each_demo_experiment_needs_nothing_its_fixture_lacks() -> TestResult {
  let catalog = Catalog::read(&demo_catalogue())?;
  let (_root, store) = demo_store()?;

  for experiment in &catalog.experiments {
    let dataset = &experiment.datasets[0];
    let protocol = catalog.protocol(&experiment.protocols[0])?;

    assert_eq!(
      unmet(&store, dataset, &experiment.requires)?,
      Vec::<String>::new(),
      "{}",
      experiment.name
    );
    assert_eq!(
      unmet(&store, dataset, &protocol.requires)?,
      Vec::<String>::new(),
      "{}",
      experiment.name
    );

    // The tasks are the fixture's own, read from its index.
    let view = View::open(&store, dataset)?;
    let index_tasks: BTreeSet<&str> = view
      .dataset()
      .index()
      .tasks
      .iter()
      .map(the_ir::TaskId::as_str)
      .collect();
    let tasks: BTreeSet<&str> = experiment.tasks[dataset].iter().map(String::as_str).collect();
    assert_eq!(tasks, index_tasks, "{}", experiment.name);
  }

  Ok(())
}

#[test]
fn three_seeds_of_a_fold_share_one_splits_key() -> TestResult {
  let catalog = Catalog::read(&demo_catalogue())?;
  let (_root, store) = demo_store()?;
  let view = View::open(&store, "demo")?;

  let folds = folds(&catalog, &store, "demo")?;
  let options = PlanOptions {
    folds: Some(vec![folds[0].held_out.clone()]),
    ..PlanOptions::default()
  };

  let mut specs = catalog.specs("demo", "demo", &folds, &options)?;
  let third = RunSpec {
    seed: 3,
    ..specs[0].clone()
  };
  specs.push(third);

  let seeds: BTreeSet<u64> = specs.iter().map(|spec| spec.seed).collect();
  assert_eq!(seeds.len(), 3, "three seeds");

  let keys: BTreeSet<String> = specs
    .iter()
    .map(|spec| Ok(view.splits(&spec.split()?)?.key().to_string()))
    .collect::<Result<_, Box<dyn Error>>>()?;
  assert_eq!(keys.len(), 1, "one splits artifact for every seed and arm of a fold");

  let validators: BTreeSet<&Vec<String>> = specs.iter().map(|spec| &spec.validation).collect();
  assert_eq!(validators.len(), 1, "one set of validators");

  Ok(())
}

#[test]
fn load_of_a_workspace_equals_read_of_its_folder() -> TestResult {
  let root = testing::tempdir()?;
  let experiments = root.path().join("experiments");
  std::fs::create_dir_all(experiments.join("recipes"))?;

  for file in ["catalog.toml", "recipes/demo.toml", "recipes/demo-trials.toml"] {
    std::fs::copy(demo_catalogue().join(file), experiments.join(file))?;
  }

  assert_eq!(Catalog::load(root.path())?, Catalog::read(&demo_catalogue())?);

  Ok(())
}

/// The demo catalogue with `from` replaced by `to`, read from a scratch folder.
fn changed(from: &str, to: &str) -> Result<Result<Catalog, String>, Box<dyn Error>> {
  let root = testing::tempdir()?;
  std::fs::create_dir_all(root.path().join("recipes"))?;

  for file in ["recipes/demo.toml", "recipes/demo-trials.toml"] {
    std::fs::copy(demo_catalogue().join(file), root.path().join(file))?;
  }

  let text = std::fs::read_to_string(demo_catalogue().join("catalog.toml"))?;
  assert!(text.contains(from), "the demo catalogue holds {from:?}");
  std::fs::write(root.path().join("catalog.toml"), text.replacen(from, to, 1))?;

  Ok(Catalog::read(root.path()).map_err(|error| the_store::WithCauses(&error).to_string()))
}

#[test]
fn the_catalogue_refuses_what_breaks_its_rules() -> TestResult {
  let refusals = [
    ("schema = 3", "schema = 2", "schema 2"),
    ("split_seed = 0", "", "split_seed"),
    (
      "\"montage.positions\", \"subjects.multi\"",
      "\"subjects.multi\"",
      "montage.positions",
    ),
    ("{ \"loss.band\" = 2 }", "{ \"loss.bandwidth\" = 2 }", "loss.bandwidth"),
    ("seeds = [1, 2]", "seeds = [1, 1]", "seed"),
    ("name = \"band2\"", "name = \"base\"", "twice"),
    (
      "tasks = { demo = [\"listen\", \"read\"] }",
      "tasks = { zuco1 = [\"SR\"] }",
      "zuco1",
    ),
    (
      "protocols = [\"loso\"]\ndatasets = [\"demo\"]",
      "protocols = [\"lopo\"]\ndatasets = [\"demo\"]",
      "lopo",
    ),
    (
      "{ \"loss.band\" = 2 }",
      "{ \"fit.kind\" = \"euclidean\" }",
      "enrollment",
    ),
    ("name = \"loso\"", "name = \"leave_one_out\"", "leave_one_out"),
    (
      "recipe = \"recipes/demo.toml\"",
      "recipe = \"recipes/missing.toml\"",
      "missing.toml",
    ),
  ];

  for (from, to, named) in refusals {
    let error = changed(from, to)?.err().ok_or_else(|| format!("{to:?} is refused"))?;

    assert!(error.contains(named), "{to:?}: {error}");
  }

  // The unknown experiment's error lists the known ones.
  let catalog = Catalog::read(&demo_catalogue())?;
  let error = catalog.experiment("berger").err().ok_or("not in the demo")?.to_string();
  assert!(error.contains("demo, demo-trials"), "{error}");

  Ok(())
}

#[test]
fn one_runs_spec_from_the_catalogue_or_a_scratch_recipe_has_the_key_the_plan_gives_it() -> TestResult {
  let (_root, store) = demo_store()?;
  let catalog = Catalog::read(&demo_catalogue())?;
  let cancel = Cancel::new();
  let options = PlanOptions {
    arms: None,
    ..demo_plan_options(&store, &catalog, 2, &[1, 2], false, false)?
  };
  let plan = the_train::plan(&store, &catalog, "demo", "demo", &options, &HashedText, &cancel)?;

  for run in &plan.runs {
    let spec = &run.spec;
    let one = catalog.spec(
      &store,
      "demo",
      Some(&spec.arm),
      "demo",
      &spec.held_out,
      Some(spec.seed),
      None,
    )?;

    assert_eq!(&one, spec, "{}", run.name);
    assert_eq!(run_key(&store, &one, &HashedText, &cancel)?, run.key, "{}", run.name);

    // The same recipe as a scratch run: the spec the plan has but for its place in the catalogue.
    let scratch = RunSpec::scratch(
      &store,
      spec.recipe.clone(),
      &spec.protocol,
      "demo",
      Some(&spec.tasks),
      &spec.held_out,
      spec.seed,
    )?;
    let placed = RunSpec {
      experiment: spec.experiment.clone(),
      arm: spec.arm.clone(),
      scratch: false,
      ..scratch.clone()
    };

    assert!(scratch.scratch && scratch.experiment == "scratch");
    assert_eq!(&placed, spec);
    assert_eq!(run_key(&store, &placed, &HashedText, &cancel)?, run.key);
  }

  // The defaults are the experiment's first arm and first seed.
  let first = &plan.runs[0].spec;
  assert_eq!(
    &catalog.spec(&store, "demo", None, "demo", &first.held_out, None, None)?,
    first
  );

  // Every task of the dataset, when a scratch run names none.
  let every = RunSpec::scratch(&store, first.recipe.clone(), &loso(), "demo", None, &first.held_out, 0)?;
  assert_eq!(every.tasks, first.tasks);

  assert!(
    catalog
      .spec(&store, "demo", Some("wide"), "demo", &first.held_out, None, None)
      .is_err()
  );
  assert!(
    catalog
      .spec(&store, "demo", None, "demo", &first.held_out, Some(9), None)
      .is_err()
  );
  assert!(
    catalog
      .spec(&store, "demo", None, "demo", &first.held_out, None, Some("lopo"))
      .is_err()
  );
  assert!(RunSpec::scratch(&store, first.recipe.clone(), &loso(), "demo", None, "nobody", 0).is_err());

  // A catalogue run changes only `exec`; a scratch run anything.
  assert!(first.clone().with_set("exec.feed", "stream".into()).is_ok());
  match first.clone().with_set("budget.epochs", 40.into()) {
    Err(TrainError::Catalog(CatalogError::Invalid { reason, .. })) => assert!(reason.contains("exec"), "{reason}"),
    other => return Err(format!("a catalogue run took a recipe change: {other:?}").into()),
  }
  assert_eq!(every.with_set("budget.epochs", 40.into())?.recipe.budget.epochs, 40);

  // One run per distinct recipe is warmed: the first of each arm, its first fold and seed.
  let warmed: Vec<&str> = the_train::warm_runs(&plan)
    .iter()
    .map(|run| run.name.as_str())
    .collect();
  let firsts: Vec<&str> = ["base", "band2"]
    .iter()
    .filter_map(|arm| plan.runs.iter().find(|run| run.spec.arm == *arm))
    .map(|run| run.name.as_str())
    .collect();

  assert_eq!(warmed, firsts);

  Ok(())
}

#[test]
fn a_recipe_files_protocol_is_the_one_named_or_the_only_one() -> TestResult {
  let mut catalog = Catalog::read(&demo_catalogue())?;

  assert_eq!(catalog.choose_protocol(None)?.name, ProtocolName::Loso);
  assert_eq!(catalog.choose_protocol(Some("loso"))?.name, ProtocolName::Loso);

  let unknown = catalog.choose_protocol(Some("lopo")).err().ok_or("lopo is refused")?;
  assert!(
    matches!(unknown, TrainError::Catalog(CatalogError::Unknown { .. })),
    "{unknown}"
  );
  assert!(
    unknown.to_string().contains("loso"),
    "the error lists the known ones: {unknown}"
  );

  let mut second = catalog.protocols[0].clone();
  second.name = ProtocolName::LosoStimulus;
  catalog.protocols.push(second);

  assert_eq!(
    catalog.choose_protocol(Some("loso_stimulus"))?.name,
    ProtocolName::LosoStimulus
  );
  let several = catalog.choose_protocol(None).err().ok_or("several and none named")?;
  assert!(
    matches!(&several, TrainError::Catalog(CatalogError::Invalid { reason, .. }) if reason.contains("loso, loso_stimulus")),
    "{several}"
  );

  catalog.protocols.clear();
  let none = catalog.choose_protocol(None).err().ok_or("no protocol at all")?;
  assert!(
    matches!(&none, TrainError::Catalog(CatalogError::Invalid { reason, .. }) if reason.contains("no protocol")),
    "{none}"
  );

  Ok(())
}
