//! The launcher's pre-scan asks the tier once for every run the local store lacks.

use the_store::{Cancel, Determinism, Key, Producer, Recipe, Store, StoreError};

use super::prescan;
use crate::matrix::logged::{Event, Logged};

/// The runs of the pre-scan.
const RUNS: usize = 16;

#[test]
fn the_prescan_asks_the_tier_once() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let tier = Logged::open(&root.path().join("tier"))?;
  let elsewhere = Store::open(root.path().join("elsewhere"))?.with_remote(tier.clone());

  // Sixteen records only the tier holds, and one key nobody holds.
  let mut keys: Vec<Key> = (0..RUNS)
    .map(|n| {
      let recipe = Recipe::new("test.record", Producer::built_in("prescan-test", "1")).params(&n)?;
      let (artifact, _) = elsewhere.get_or_create(&recipe, Determinism::Recipe, |dir| {
        Ok(std::fs::write(dir.join("n"), n.to_string())?)
      })?;

      Ok(artifact.key())
    })
    .collect::<Result<_, Box<dyn std::error::Error>>>()?;
  keys.push(Recipe::new("test.record", Producer::built_in("prescan-test", "absent")).key());

  let here = Store::open(root.path().join("here"))?.with_remote(tier.clone());
  tier.clear();

  let cancel = Cancel::new();
  let held = prescan(&here, &keys, true, &cancel)?;
  let asked = tier.events();

  // What the loop it replaces answers: one manifest per run, local then the tier's.
  let looped: Vec<bool> = keys
    .iter()
    .map(|key| Ok(here.without_tier().manifest(key)?.is_some() || here.tier_manifest(key)?.is_some()))
    .collect::<Result<_, StoreError>>()?;

  println!("pre-scan: {asked:?}");
  assert_eq!(held, looped, "the hits are the loop's, in plan order");
  assert_eq!(held.iter().filter(|held| **held).count(), RUNS);
  assert_eq!(asked, [Event::Manifests(RUNS + 1)], "one tier call, no single manifest");

  // Without the tier, nothing is asked of it.
  tier.clear();
  assert_eq!(prescan(&here, &keys, false, &cancel)?, vec![false; RUNS + 1]);
  assert_eq!(tier.events(), [], "nothing asked of the tier");

  Ok(())
}
