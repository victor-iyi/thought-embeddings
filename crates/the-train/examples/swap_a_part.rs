//! Swaps one part of a recipe and shows which keys move: the demo recipe on the positioned synthetic readers, then the
//! same recipe with one change at a time. For each, the run key and every input the run reads (epochs, samples,
//! masks, splits, the fit, the text targets): what moved and what stayed, so two arms share what they can.
//!
//! ```sh
//! cargo run -p the-train --features testing --example swap_a_part
//! ```

use std::collections::BTreeMap;
use std::error::Error;

use serde_json::json;
use the_store::{Cancel, Store};
use the_train::keys::{InputsBill, RunSpec};
use the_train::recipe::Recipe;
use the_train::testing::{DEMO_RECIPE, HashedText, scratch_spec};
use the_view::testing;

/// The tasks of the readers fixture.
const TASKS: [&str; 2] = ["listen", "read"];

/// The bill and run key of `spec`, every input built (or found) in `store`, as a run keys itself.
fn keys(store: &Store, spec: &RunSpec) -> Result<(InputsBill, the_store::Key), Box<dyn Error>> {
  Ok(the_train::contrastive::run_bill(
    store,
    spec,
    &HashedText,
    &Cancel::new(),
  )?)
}

/// Builds the base run's keys, then each swap's, and prints what moved.
fn main() -> Result<(), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let base = Recipe::parse(DEMO_RECIPE)?;
  let spec = scratch_spec(&store, "demo", &TASKS, base.clone(), 0, 1)?;
  let (base_bill, base_key) = keys(&store, &spec)?;

  println!("base run {base_key}");

  let mut roles: BTreeMap<&str, usize> = BTreeMap::new();

  for line in &base_bill.reads {
    *roles.entry(line.role.as_str()).or_default() += 1;
  }

  println!("  reads {roles:?}");

  let swaps = [
    ("loss.band", json!(2)),
    ("model.filters", json!(8)),
    ("view.window", json!({ "onset_ms": [0, 200] })),
    ("fit.kind", json!("none")),
    ("exec.log_every", json!(1)),
  ];

  for (path, value) in swaps {
    let recipe = base.with(path, value.clone())?;
    let swapped = RunSpec { recipe, ..spec.clone() };
    let (swapped_bill, swapped_key) = keys(&store, &swapped)?;

    // An input moved when the swapped run reads no artifact of that key; counted by role.
    let mut moved: BTreeMap<&str, usize> = BTreeMap::new();

    for line in &base_bill.reads {
      if !swapped_bill.reads.iter().any(|other| other.key == line.key) {
        *moved.entry(line.role.as_str()).or_default() += 1;
      }
    }

    let moved: Vec<String> = moved.iter().map(|(role, count)| format!("{role} x{count}")).collect();

    println!(
      "{path} = {value}: run key {}; inputs moved: {}",
      if swapped_key == base_key { "the same" } else { "moved" },
      if moved.is_empty() {
        "none".to_owned()
      } else {
        moved.join(", ")
      }
    );
  }

  Ok(())
}
