//! A plan prepares each fold's inputs once and the folds side by side, and gives the plan a spec-by-spec preparation
//! gives; a remote plan lists and pushes what the tier lacks.

use std::error::Error;

use the_runs::artifacts::publish_inputs;
use the_store::{Cancel, DirTier, Store};
use the_view::testing;

use super::plan;
use crate::catalog::Catalog;
use crate::contrastive::{Text, prepare};
use crate::testing::{HashedText, demo_catalogue, demo_plan_options};

/// The folds the tests plan.
const FOLDS: usize = 3;

/// The seeds the tests plan.
const SEEDS: [u64; 2] = [1, 2];

#[test]
fn a_plan_prepared_side_by_side_is_the_plan_prepared_spec_by_spec() -> Result<(), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let catalog = Catalog::read(&demo_catalogue())?;
  let cancel = Cancel::new();
  let store = |name: &str| -> Result<Store, Box<dyn Error>> {
    let store = Store::open(root.path().join(name))?;
    testing::cap_readers(&store, "demo")?;

    Ok(store)
  };

  let wide = store("wide")?;
  let options = demo_plan_options(&wide, &catalog, FOLDS, &SEEDS, false, false)?;
  let made = plan(&wide, &catalog, "demo", "demo", &options, &HashedText, &cancel)?;

  // The same plan on one thread, from an empty store.
  let narrow = store("narrow")?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let alone = pool.install(|| plan(&narrow, &catalog, "demo", "demo", &options, &HashedText, &cancel))?;

  assert_eq!(made.runs.len(), FOLDS * SEEDS.len(), "every fold and seed");
  assert_eq!(made, alone, "the same plan at any thread count");

  // The reference: every spec prepared on its own, one after another, from an empty store, as a plan once did.
  let serial = store("serial")?;

  for run in &made.runs {
    let inputs = prepare(&serial, &run.spec, Text::Provider(&HashedText), &cancel)?;
    let (bill, _) = publish_inputs(&serial.without_tier(), &inputs.bill.lines())?;

    assert_eq!(inputs.key, run.key, "{}: the run's key", run.name);
    assert_eq!(bill.manifest.key, run.bill, "{}: the bill's key", run.name);
  }

  let bills: std::collections::BTreeSet<_> = made.runs.iter().map(|run| run.bill).collect();
  println!("{} runs over {} bills", made.runs.len(), bills.len());
  assert_eq!(bills.len(), FOLDS, "the seeds of one fold share its bill");

  Ok(())
}

#[test]
fn a_remote_plan_lists_and_pushes_what_the_tier_lacks() -> Result<(), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let catalog = Catalog::read(&demo_catalogue())?;
  let cancel = Cancel::new();
  let local = Store::open(root.path().join("store"))?;
  testing::cap_readers(&local, "demo")?;

  let folder = root.path().join("tier");
  std::fs::create_dir_all(&folder)?;

  let tier = DirTier::open(&folder)?;
  let store = local.with_remote(tier);
  let listed = demo_plan_options(&store, &catalog, FOLDS, &SEEDS, true, false)?;
  let pushed = demo_plan_options(&store, &catalog, FOLDS, &SEEDS, true, true)?;

  let first = plan(&store, &catalog, "demo", "demo", &listed, &HashedText, &cancel)?;

  println!("the tier lacks {} inputs", first.missing.len());
  assert!(!first.missing.is_empty(), "a new tier holds no input");
  assert!(
    first.missing.windows(2).all(|pair| pair[0].0 < pair[1].0),
    "in key order"
  );
  assert!(first.missing.iter().all(|(_, bytes)| *bytes > 0), "each with its size");
  assert!(store.tier_manifest(&first.key)?.is_some(), "the plan is on the tier");

  for run in &first.runs {
    assert!(
      store.tier_manifest(&run.bill)?.is_some(),
      "{}: its bill is on the tier",
      run.name
    );
  }

  // Listed again, the same; uploaded, the tier lacks nothing after.
  let again = plan(&store, &catalog, "demo", "demo", &listed, &HashedText, &cancel)?;
  let upload = plan(&store, &catalog, "demo", "demo", &pushed, &HashedText, &cancel)?;
  let after = plan(&store, &catalog, "demo", "demo", &listed, &HashedText, &cancel)?;

  assert_eq!(again.missing, first.missing);
  assert_eq!(upload.missing, first.missing, "what it uploads is what it lists");
  assert!(
    after.missing.is_empty(),
    "every input is on the tier: {:?}",
    after.missing
  );

  Ok(())
}
