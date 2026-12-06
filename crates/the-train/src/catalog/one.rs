//! One run's spec: a catalogue arm narrowed to one fold and seed ([`Catalog::spec`]), or a recipe outside the
//! catalogue on one fold of a protocol ([`RunSpec::scratch`]); and a change to a spec that keeps the catalogue's
//! promise ([`RunSpec::with_set`]).

use serde_json::Value;
use the_store::Store;
use the_view::{Fold, View};

use super::{Catalog, CatalogError, FoldNames, PlanOptions, Protocol};
use crate::contrastive::ContrastiveError;
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::recipe::Recipe;

/// The prefix of the paths a catalogue run may change: `[exec]` never moves a key.
const EXEC: &str = "exec.";

impl Catalog {
  /// The one run of `experiment` on `dataset` that holds out `held_out`: arm `arm` (default: the experiment's first),
  /// seed `seed` (default: its first), under `protocol` (default: its only one). The catalogue's own expansion
  /// ([`Catalog::specs`]) on the folds the plan splits, narrowed to that run, so its key is the plan's for it.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] for an unknown experiment, arm or protocol; [`CatalogError::Invalid`] for an
  /// experiment with no arm, no seed, a protocol it is not scored under or several and none named, and a dataset it
  /// is not scheduled on; the catalogue's error for a fold it does not have; the view's errors.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_store::Store;
  /// use the_train::Catalog;
  ///
  /// /// The spec of the demo experiment's first arm and seed, holding out `S00`.
  /// fn first(store: &Store) -> Result<the_train::RunSpec, the_train::error::TrainError> {
  ///   Catalog::find()?.spec(store, "demo", None, "demo", "S00", None, None)
  /// }
  /// ```
  #[expect(
    clippy::too_many_arguments,
    reason = "a run's place in the matrix: experiment, arm, dataset, fold, seed and protocol"
  )]
  pub fn spec(
    &self,
    store: &Store,
    experiment: &str,
    arm: Option<&str>,
    dataset: &str,
    held_out: &str,
    seed: Option<u64>,
    protocol: Option<&str>,
  ) -> Result<RunSpec, TrainError> {
    let entry = self.experiment(experiment)?;
    let invalid = |reason: String| CatalogError::Invalid {
      at: format!("experiment {experiment}"),
      reason,
    };

    let protocol = chosen(self, protocol, &entry.protocols, &format!("experiment {experiment}"))?;
    let arm = match arm {
      Some(arm) => arm.to_owned(),
      None => entry
        .arms
        .first()
        .map(|arm| arm.name.clone())
        .ok_or_else(|| invalid("has no arm".to_owned()))?,
    };
    let seed = match seed {
      Some(seed) => seed,
      None => *entry
        .seeds
        .first()
        .ok_or_else(|| invalid("lists no seed: name one".to_owned()))?,
    };

    let tasks = entry.tasks.get(dataset).cloned().unwrap_or_default();
    let recipe = self.recipe(experiment, None)?;
    let folds: Vec<FoldNames> = folds(store, dataset, &tasks, protocol, &recipe)?
      .iter()
      .map(FoldNames::from)
      .collect();

    let options = PlanOptions {
      protocol: Some(protocol.name.name().to_owned()),
      arms: Some(vec![arm]),
      folds: Some(vec![held_out.to_owned()]),
      seeds: Some(vec![seed]),
      ..PlanOptions::default()
    };

    let mut specs = self.specs(experiment, dataset, &folds, &options)?;

    if specs.len() != 1 {
      return Err(invalid(format!("gives {} runs, not one", specs.len())).into());
    }

    Ok(specs.remove(0))
  }
}

impl RunSpec {
  /// A run of `recipe`, a recipe outside the catalogue, on `dataset`'s `tasks` (default: every task of the dataset),
  /// holding out `held_out` under `protocol` and trained with `seed`: marked scratch, so no matrix or summary takes
  /// it. The fold's validators are the protocol's, as a plan splits them.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::NoFold`] when the protocol has no fold holding out `held_out`; the catalogue's error for a
  /// unit the protocol does not split by; the view's errors for an unknown dataset or task.
  pub fn scratch(
    store: &Store,
    recipe: Recipe,
    protocol: &Protocol,
    dataset: &str,
    tasks: Option<&[String]>,
    held_out: &str,
    seed: u64,
  ) -> Result<Self, TrainError> {
    let mut tasks: Vec<String> = match tasks {
      Some(tasks) => tasks.to_vec(),
      None => View::open(store, dataset)?
        .dataset()
        .index()
        .tasks
        .iter()
        .map(ToString::to_string)
        .collect(),
    };
    tasks.sort();
    tasks.dedup();

    let fold = folds(store, dataset, &tasks, protocol, &recipe)?
      .into_iter()
      .find(|fold| fold.held_out == held_out)
      .ok_or_else(|| ContrastiveError::NoFold {
        held_out: held_out.to_owned(),
      })?;

    Ok(Self {
      experiment: "scratch".to_owned(),
      arm: "base".to_owned(),
      scratch: true,
      recipe,
      dataset: dataset.to_owned(),
      tasks,
      protocol: protocol.clone(),
      held_out: fold.held_out,
      validation: fold.validation,
      seed,
    })
  }

  /// The spec with the recipe's `path` set to `value`. A catalogue run changes only `exec`, which moves no key: any
  /// other change would make a run that is not the one the catalogue names. A scratch run changes any path.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Invalid`] for a path outside `exec` on a catalogue run, and [`CatalogError::Recipe`] when the
  /// change does not apply.
  pub fn with_set(mut self, path: &str, value: Value) -> Result<Self, TrainError> {
    let at = || self.name();

    if !self.scratch && !path.starts_with(EXEC) {
      return Err(
        CatalogError::Invalid {
          at: at(),
          reason: format!(
            "a catalogue run changes only `exec`, which moves no key; `{path}` would make another run: run the \
             changed recipe as scratch"
          ),
        }
        .into(),
      );
    }

    self.recipe = self
      .recipe
      .with(path, value)
      .map_err(|source| CatalogError::Recipe { at: at(), source })?;

    Ok(self)
  }
}

impl Catalog {
  /// The protocol a run outside the catalogue's experiments (a recipe file) runs under: the one `named`, or, with
  /// no name, the catalogue's only one, else the one it marks `default = true`.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Unknown`] for a name the catalogue does not list; [`CatalogError::Invalid`] when none is named
  /// and the catalogue lists several with no default (or more than one), or none at all.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_train::Catalog;
  ///
  /// let catalog = Catalog::find()?;
  /// let protocol = catalog.choose_protocol(None)?;
  ///
  /// println!("{}", protocol.name);
  /// # Ok::<(), the_train::error::TrainError>(())
  /// ```
  pub fn choose_protocol(&self, named: Option<&str>) -> Result<&Protocol, TrainError> {
    let invalid = |reason: String| CatalogError::Invalid {
      at: "catalogue".to_owned(),
      reason,
    };

    match (named, self.protocols.as_slice()) {
      (Some(name), _) => self.protocol(name),
      (None, [only]) => Ok(only),
      (None, []) => Err(invalid("lists no protocol".to_owned()).into()),
      (None, several) => {
        let mut defaults = several.iter().filter(|protocol| protocol.default);

        match (defaults.next(), defaults.next()) {
          (Some(chosen), None) => Ok(chosen),
          (Some(_), Some(_)) => {
            Err(invalid("marks more than one protocol `default = true`: mark one".to_owned()).into())
          }
          (None, _) => {
            let listed: Vec<&str> = several.iter().map(|protocol| protocol.name.name()).collect();

            Err(
              invalid(format!(
                "several protocols apply ({}): name one, or mark one `default = true`",
                listed.join(", ")
              ))
              .into(),
            )
          }
        }
      }
    }
  }
}

/// The protocol `named`, among `allowed` (the protocols a run may use, `at` naming whose list it is); with no name,
/// the only one.
///
/// # Errors
///
/// [`CatalogError::Invalid`] for a name not allowed or several allowed and none named; [`CatalogError::Unknown`]
/// for an unknown one.
fn chosen<'c>(
  catalog: &'c Catalog,
  named: Option<&str>,
  allowed: &[String],
  at: &str,
) -> Result<&'c Protocol, TrainError> {
  let invalid = |reason: String| CatalogError::Invalid {
    at: at.to_owned(),
    reason,
  };

  match (named, allowed) {
    (Some(name), _) if allowed.iter().any(|known| known == name) => catalog.protocol(name),
    (Some(name), _) => Err(invalid(format!("protocol {name} is not one of {}", allowed.join(", "))).into()),
    (None, [only]) => catalog.protocol(only),
    (None, _) => Err(invalid(format!("several protocols apply ({}): name one", allowed.join(", "))).into()),
  }
}

/// The folds of `protocol` on `dataset`'s `tasks`, as a plan splits them (the protocol's own split seed).
///
/// # Errors
///
/// The view's and the catalogue's errors.
fn folds(
  store: &Store,
  dataset: &str,
  tasks: &[String],
  protocol: &Protocol,
  recipe: &Recipe,
) -> Result<Vec<Fold>, TrainError> {
  let names: Vec<&str> = tasks.iter().map(String::as_str).collect();
  let splits = View::open(store, dataset)?
    .tasks(&names)?
    .splits(&protocol.split(recipe)?)?;

  Ok(splits.folds().to_vec())
}
