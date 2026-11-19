//! Writes the demo workspace: a small workspace of synthetic data in which the ordinary commands plan, train and
//! summarise with no download. Then prints what it holds and the next commands to try in it.
//!
//! ```sh
//! cargo run -p the --example demo_workspace -- res/demo
//! ```
//!
//! With no argument it writes into a temporary folder, prints the same and removes the folder again.

use std::error::Error;
use std::path::{Path, PathBuf};

use the::store::Store;
use the::testing::{DemoWorkspace, demo_workspace};
use the::train::Catalog;
use the::view::View;

/// Makes the demo at the folder the first argument names, or in a temporary one, and prints what it holds.
fn main() -> Result<(), Box<dyn Error>> {
  // The commands below would read that store, not the demo's: say so before anything else.
  if the::store::env_var("THE_STORE").is_some() {
    println!(
      "warning: THE_STORE is set in this shell; the commands below would use that store, not the demo's. Unset it \
       first (`unset THE_STORE`)."
    );
  }

  if let Some(root) = std::env::args_os().nth(1).map(PathBuf::from) {
    return show(&demo_workspace(&root)?);
  }

  let scratch = tempfile::tempdir()?;
  let made = demo_workspace(&scratch.path().join("demo"))?;

  show(&made)?;
  println!("(a temporary folder: removed now; pass a folder to keep the demo)");

  Ok(())
}

/// Prints what the demo at `made` holds and the next three commands to try in it.
fn show(made: &DemoWorkspace) -> Result<(), Box<dyn Error>> {
  let store = Store::open(&made.store)?;
  let catalog = Catalog::load(&made.root)?;

  println!("demo workspace  {}", made.root.display());
  println!(
    "store           {} ({} artifacts)",
    made.store.display(),
    store.keys()?.len()
  );
  println!(
    "text encoder    {} (models/registry.toml, its files in the store)",
    made.model
  );

  let mut held_out = None;

  for (experiment, dataset) in [(made.experiment, made.dataset), (made.trials, made.trials)] {
    let entry = catalog.experiment(experiment)?;
    let tasks: Vec<&str> = entry
      .tasks
      .get(dataset)
      .map_or_default(|tasks| tasks.iter().map(String::as_str).collect());
    let view = View::open(&store, dataset)?.tasks(&tasks)?;
    let subjects: Vec<String> = view
      .splits(&catalog.protocol("loso")?.split(&catalog.recipe(experiment, None)?)?)?
      .folds()
      .iter()
      .map(|fold| fold.held_out.clone())
      .collect();
    let arms: Vec<&str> = entry.arms.iter().map(|arm| arm.name.as_str()).collect();

    println!(
      "experiment      {experiment} on dataset {dataset}: tasks {tasks:?}, arms {arms:?}, seeds {:?}, held-out \
       subjects {subjects:?}",
      entry.seeds
    );

    if experiment == made.experiment {
      held_out = subjects.first().cloned();
    }
  }

  let held_out = held_out.ok_or("the demo dataset has a fold")?;

  println!();
  println!("next, from a shell:");
  println!("  cd {}", quoted(&made.root));
  println!("  the train plan demo --dataset demo --arms base --seeds 1");
  println!("  the train run demo --dataset demo --held-out {held_out} --seed 1");

  Ok(())
}

/// `path` as a shell reads it back, quoted when it holds a space.
fn quoted(path: &Path) -> String {
  let text = path.display().to_string();

  if text.contains(' ') { format!("'{text}'") } else { text }
}
