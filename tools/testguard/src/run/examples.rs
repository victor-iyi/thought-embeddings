//! Turning the examples asked for into runs: each is matched to the executable the example build made.

use std::collections::HashMap;
use std::path::Path;

use super::Run;
use crate::error::GuardError;
use crate::examples::{Example, ExampleBinary};

/// One [`Run`] per asked-for example, in the order asked; a repeat of the same example is keyed with `#2`, `#3`.
///
/// Every example runs from `root`, as `cargo run` did from the check script, with only its own arguments.
///
/// # Errors
///
/// [`GuardError::Cargo`] if an asked-for example was not among the ones the build made.
pub(super) fn plan(asked: &[Example], built: &[ExampleBinary], root: &Path) -> Result<Vec<Run>, GuardError> {
  let mut seen: HashMap<String, u32> = HashMap::new();
  let mut runs = Vec::new();

  for example in asked {
    let budget_key = example.key();

    let Some(binary) = built
      .iter()
      .find(|binary| binary.package == example.package && binary.name == example.name)
    else {
      return Err(GuardError::Cargo(format!(
        "the example build did not make `{budget_key}` (asked for as `{}`)",
        std::iter::once(format!("{}:{}", example.package, example.name))
          .chain(example.arguments.iter().cloned())
          .collect::<Vec<_>>()
          .join(" ")
      )));
    };

    let times = seen.entry(budget_key.clone()).or_insert(0);

    *times += 1;

    let key = if *times == 1 {
      budget_key.clone()
    } else {
      format!("{budget_key}#{times}")
    };

    runs.push(Run {
      key,
      budget_key,
      program: binary.executable.clone(),
      package: binary.package.clone(),
      manifest_dir: binary.manifest_dir.clone(),
      directory: root.to_path_buf(),
      arguments: example.arguments.clone(),
      libtest: false,
    });
  }

  Ok(runs)
}
