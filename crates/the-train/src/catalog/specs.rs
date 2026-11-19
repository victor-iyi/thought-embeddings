//! An experiment on a dataset expanded into runs: `arms x folds x seeds`, each a [`RunSpec`].

use super::file::{FoldNames, PlanOptions};
use super::resolve::check_enrollment;
use super::{Catalog, CatalogError};
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::parts::FitPart;

impl Catalog {
  /// The runs of `experiment` on `dataset`: every arm, then every fold in the order given, then every seed, each
  /// narrowed by `options`.
  ///
  /// `folds` are the folds of the experiment's protocol on the dataset, by name: the splits built with the
  /// protocol's [`split`](super::Protocol::split), whose seed is the protocol's `split_seed`, never a run's seed. So
  /// every seed and arm of a fold names the same validators.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] for an unknown experiment, protocol, arm or fold, and [`CatalogError::Invalid`] for a
  /// dataset the experiment is not scheduled on, one it gives no tasks for, a seed it does not list, a protocol not
  /// named when it lists several, a fold whose validators the protocol does not count, or a Euclidean fit outside the
  /// enrollment protocol.
  pub fn specs(
    &self,
    experiment: &str,
    dataset: &str,
    folds: &[FoldNames],
    options: &PlanOptions,
  ) -> Result<Vec<RunSpec>, TrainError> {
    let entry = self.experiment(experiment)?;
    let at = format!("experiment {experiment}");
    let invalid = |reason: String| CatalogError::Invalid { at: at.clone(), reason };

    if !entry.datasets.iter().any(|scheduled| scheduled == dataset) {
      return Err(
        invalid(format!(
          "is not scheduled on {dataset} (it is on {})",
          entry.datasets.join(", ")
        ))
        .into(),
      );
    }

    let mut tasks = entry
      .tasks
      .get(dataset)
      .cloned()
      .ok_or_else(|| invalid(format!("gives no tasks for {dataset}")))?;
    tasks.sort();
    tasks.dedup();

    let protocol = match (&options.protocol, entry.protocols.as_slice()) {
      (Some(name), _) if entry.protocols.contains(name) => self.protocol(name)?,
      (Some(name), _) => return Err(invalid(format!("is not scored under {name}")).into()),
      (None, [only]) => self.protocol(only)?,
      (None, _) => return Err(invalid("is scored under several protocols: name one".to_owned()).into()),
    };

    let arms = match &options.arms {
      None => entry.arms.iter().collect(),
      Some(names) => names
        .iter()
        .map(|name| {
          entry
            .arms
            .iter()
            .find(|arm| &arm.name == name)
            .ok_or_else(|| super::unknown("arm", name, entry.arms.iter().map(|a| a.name.as_str())))
        })
        .collect::<Result<Vec<_>, _>>()?,
    };

    let folds: Vec<&FoldNames> = match &options.folds {
      None => folds.iter().collect(),
      Some(names) => names
        .iter()
        .map(|name| {
          folds
            .iter()
            .find(|fold| &fold.held_out == name)
            .ok_or_else(|| super::unknown("fold", name, folds.iter().map(|f| f.held_out.as_str())))
        })
        .collect::<Result<Vec<_>, _>>()?,
    };

    let seeds = match &options.seeds {
      None => entry.seeds.clone(),
      Some(seeds) => match seeds.iter().find(|seed| !entry.seeds.contains(seed)) {
        Some(seed) => return Err(invalid(format!("lists no seed {seed} (it has {:?})", entry.seeds)).into()),
        None => seeds.clone(),
      },
    };

    let expected = usize::try_from(protocol.validation).unwrap_or(usize::MAX);

    if let Some(fold) = folds.iter().find(|fold| fold.validation.len() != expected) {
      return Err(
        invalid(format!(
          "fold {} has {} validators; protocol {} names {expected}",
          fold.held_out,
          fold.validation.len(),
          protocol.name
        ))
        .into(),
      );
    }

    let mut specs = Vec::with_capacity(arms.len() * folds.len() * seeds.len());

    for arm in arms {
      let recipe = self.recipe(experiment, Some(&arm.name))?;

      if matches!(recipe.fit, FitPart::Euclidean(_)) {
        check_enrollment(
          experiment,
          &arm.name,
          std::slice::from_ref(&protocol.name),
          &self.protocols,
        )?;
      }

      for fold in &folds {
        for seed in &seeds {
          specs.push(RunSpec {
            experiment: experiment.to_owned(),
            arm: arm.name.clone(),
            scratch: false,
            recipe: recipe.clone(),
            dataset: dataset.to_owned(),
            tasks: tasks.clone(),
            protocol: protocol.clone(),
            held_out: fold.held_out.clone(),
            validation: fold.validation.clone(),
            seed: *seed,
          });
        }
      }
    }

    Ok(specs)
  }
}
