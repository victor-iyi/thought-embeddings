//! Reading a catalogue: the file parsed, every recipe read, `extends` resolved, and every rule checked.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;
use the_ir::Requirement;

use super::file::{Arm, Experiment, ExperimentEntry, Protocol};
use super::{CATALOG_FILE, CATALOG_SCHEMA, CatalogError};
use crate::parts::{self, FitPart};
use crate::recipe::Recipe;

/// The catalogue file, as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogFile {
  /// The schema.
  schema: u32,
  /// Where measured numbers come from; kept as written.
  #[serde(default)]
  #[expect(
    dead_code,
    reason = "read so the file's evidence sources are not refused as unknown fields"
  )]
  sources: Option<Value>,
  /// The protocols.
  #[serde(default)]
  protocol: Vec<Protocol>,
  /// The experiments.
  #[serde(default)]
  experiment: Vec<ExperimentEntry>,
}

/// Reads and checks the catalogue of `dir`.
///
/// # Errors
///
/// [`CatalogError`] for a file that does not read or an entry that breaks a rule.
pub(super) fn read(dir: &Path) -> Result<super::Catalog, CatalogError> {
  let path = dir.join(CATALOG_FILE);
  let text = std::fs::read_to_string(&path).map_err(|source| CatalogError::Io {
    path: path.clone(),
    source,
  })?;

  let toml_error = |message: String| CatalogError::Toml {
    path: path.clone(),
    message,
  };

  // Read the schema first, so a file of another schema says so rather than failing on a field it renamed.
  let value: Value = toml::from_str(&text).map_err(|error| toml_error(error.to_string()))?;
  let schema = value.get("schema").and_then(Value::as_u64).unwrap_or(0);

  if schema != u64::from(CATALOG_SCHEMA) {
    return Err(CatalogError::Schema {
      found: u32::try_from(schema).unwrap_or(u32::MAX),
    });
  }

  let file: CatalogFile = serde_json::from_value(value).map_err(|error| toml_error(error.to_string()))?;
  debug_assert_eq!(file.schema, CATALOG_SCHEMA);

  check_protocols(&file.protocol)?;

  let mut resolver = Resolver {
    dir,
    entries: &file.experiment,
    done: BTreeMap::new(),
    visiting: BTreeSet::new(),
  };

  let mut experiments = Vec::with_capacity(file.experiment.len());
  let mut names = BTreeSet::new();

  for entry in &file.experiment {
    if !names.insert(entry.name.as_str()) {
      return Err(invalid(&entry.name, "is listed twice"));
    }

    let mut experiment = resolver.resolve(&entry.name)?;
    experiment.arm_recipes = check_experiment(&experiment, &file.protocol)?;
    experiments.push(experiment);
  }

  Ok(super::Catalog {
    protocols: file.protocol,
    experiments,
  })
}

/// Checks that protocol names are unique and each is a protocol the view splits by.
///
/// # Errors
///
/// [`CatalogError::Invalid`].
fn check_protocols(protocols: &[Protocol]) -> Result<(), CatalogError> {
  let mut names = BTreeSet::new();

  for protocol in protocols {
    if !names.insert(protocol.name.name()) {
      return Err(CatalogError::Invalid {
        at: format!("protocol {}", protocol.name),
        reason: "is listed twice".to_owned(),
      });
    }

    protocol.view_protocol()?;
  }

  Ok(())
}

/// Resolves experiments in any order, each once, following `extends`.
struct Resolver<'a> {
  /// The catalogue's folder: recipe paths resolve against it.
  dir: &'a Path,
  /// The entries as written.
  entries: &'a [ExperimentEntry],
  /// The experiments resolved so far, by name.
  done: BTreeMap<String, Experiment>,
  /// The experiments being resolved, to refuse a cycle of `extends`.
  visiting: BTreeSet<String>,
}

impl Resolver<'_> {
  /// The experiment `name`, its base recipe, arms, seeds and tasks resolved.
  ///
  /// # Errors
  ///
  /// [`CatalogError`] for an unknown or cyclic `extends`, or a recipe that does not read.
  fn resolve(&mut self, name: &str) -> Result<Experiment, CatalogError> {
    if let Some(done) = self.done.get(name) {
      return Ok(done.clone());
    }

    if !self.visiting.insert(name.to_owned()) {
      return Err(invalid(name, "extends itself, through `extends`"));
    }

    let entry = self
      .entries
      .iter()
      .find(|entry| entry.name == name)
      .ok_or_else(|| super::unknown("experiment", name, self.entries.iter().map(|e| e.name.as_str())))?;

    let base = match (&entry.recipe, &entry.extends) {
      (Some(_), Some(_)) => return Err(invalid(name, "names both a `recipe` and `extends`")),
      (Some(path), None) => Some(Inherited::file(&self.dir.join(path), name)?),
      (None, Some(base)) if base == name => return Err(invalid(name, "extends itself")),
      (None, Some(base)) => Some(Inherited::extend(&self.resolve(base)?, name)?),
      (None, None) => None,
    };

    let recipe = match &base {
      Some(base) => Some(apply(&base.recipe, &entry.set, &format!("experiment {name}"))?),
      None if entry.set.is_empty() && entry.arm.is_none() => None,
      None => return Err(invalid(name, "has `set` or arms but names no recipe")),
    };

    let (arms, seeds, tasks) = match base {
      Some(base) => (base.arms, base.seeds, base.tasks),
      None => (None, None, None),
    };

    let requires = entry
      .requires
      .iter()
      .map(|text| Requirement::parse(text).map_err(|error| invalid(name, &format!("requires `{text}`: {error}"))))
      .collect::<Result<Vec<_>, _>>()?;

    let experiment = Experiment {
      name: entry.name.clone(),
      honours: entry.honours.clone(),
      role: entry.role,
      status: entry.status,
      change: entry.change.clone(),
      extends: entry.extends.clone(),
      set: entry.set.clone(),
      recipe,
      requires,
      protocols: entry.protocols.clone(),
      datasets: entry.datasets.clone(),
      tasks: entry.tasks.clone().or(tasks).unwrap_or_default(),
      seeds: entry.seeds.clone().or(seeds).unwrap_or_default(),
      arms: entry.arm.clone().or(arms).unwrap_or_else(|| {
        vec![Arm {
          name: "base".to_owned(),
          set: BTreeMap::new(),
          requires: Vec::new(),
        }]
      }),
      evidence: entry.evidence.clone(),
      arm_recipes: Vec::new(),
    };

    self.visiting.remove(name);
    self.done.insert(name.to_owned(), experiment.clone());

    Ok(experiment)
  }
}

/// What `extends` copies: the base recipe, and the arms, seeds and tasks when the base has them.
struct Inherited {
  /// The base recipe.
  recipe: Recipe,
  /// The base's arms.
  arms: Option<Vec<Arm>>,
  /// The base's seeds.
  seeds: Option<Vec<u64>>,
  /// The base's tasks.
  tasks: Option<BTreeMap<String, Vec<String>>>,
}

impl Inherited {
  /// A recipe file, which brings no arms, seeds or tasks.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Io`] or [`CatalogError::Recipe`].
  fn file(path: &Path, name: &str) -> Result<Self, CatalogError> {
    let text = std::fs::read_to_string(path).map_err(|source| CatalogError::Io {
      path: path.to_path_buf(),
      source,
    })?;

    let recipe = Recipe::parse(&text).map_err(|source| CatalogError::Recipe {
      at: format!("experiment {name}, recipe {}", path.display()),
      source,
    })?;

    Ok(Self {
      recipe,
      arms: None,
      seeds: None,
      tasks: None,
    })
  }
}

impl Inherited {
  /// What experiment `name` copies from `base`, which it extends.
  ///
  /// # Errors
  ///
  /// [`CatalogError::Invalid`] if `base` names no recipe.
  fn extend(base: &Experiment, name: &str) -> Result<Self, CatalogError> {
    let recipe = base
      .recipe
      .clone()
      .ok_or_else(|| invalid(name, &format!("extends {}, which names no recipe", base.name)))?;

    Ok(Self {
      recipe,
      arms: Some(base.arms.clone()),
      seeds: Some(base.seeds.clone()),
      tasks: Some(base.tasks.clone()),
    })
  }
}

/// `recipe` with every change of `set` applied: the changes of a `kind` first, since swapping a part resets its
/// table, then the others in path order.
///
/// # Errors
///
/// [`CatalogError::Recipe`] naming `at` if a path names no field or the result does not read.
pub(super) fn apply(recipe: &Recipe, set: &BTreeMap<String, Value>, at: &str) -> Result<Recipe, CatalogError> {
  let swaps = set.iter().filter(|(path, _)| is_swap(path));
  let changes = set.iter().filter(|(path, _)| !is_swap(path));

  swaps.chain(changes).try_fold(recipe.clone(), |recipe, (path, value)| {
    recipe.with(path, value.clone()).map_err(|source| CatalogError::Recipe {
      at: at.to_owned(),
      source,
    })
  })
}

/// Whether a dotted path sets a part's `kind`.
fn is_swap(path: &str) -> bool {
  path.rsplit('.').next() == Some("kind")
}

/// Checks the rules an experiment keeps on its own and against the protocols, and returns each arm's recipe, in arm
/// order (none for an entry with no recipe).
///
/// # Errors
///
/// [`CatalogError::Invalid`] naming the experiment and the rule, or [`CatalogError::Unknown`] for a protocol the
/// catalogue does not have.
fn check_experiment(experiment: &Experiment, protocols: &[Protocol]) -> Result<Vec<Recipe>, CatalogError> {
  let name = experiment.name.as_str();

  for protocol in &experiment.protocols {
    if !protocols.iter().any(|known| known.name.name() == protocol) {
      return Err(super::unknown(
        "protocol",
        protocol,
        protocols.iter().map(|p| p.name.name()),
      ));
    }
  }

  if let Some(dataset) = experiment
    .tasks
    .keys()
    .find(|dataset| !experiment.datasets.contains(dataset))
  {
    return Err(invalid(
      name,
      &format!("gives tasks for {dataset}, which it is not scheduled on"),
    ));
  }

  let mut arms = BTreeSet::new();

  if let Some(arm) = experiment.arms.iter().find(|arm| !arms.insert(arm.name.as_str())) {
    return Err(invalid(name, &format!("lists arm {} twice", arm.name)));
  }

  let Some(base) = &experiment.recipe else {
    return Ok(Vec::new());
  };

  let mut seeds = BTreeSet::new();

  if experiment.seeds.is_empty() || !experiment.seeds.iter().all(|seed| seeds.insert(*seed)) {
    return Err(invalid(
      name,
      "names a recipe, so it lists at least one seed, each once",
    ));
  }

  // Every arm's recipe reads, and together they need exactly what the experiment says it requires.
  let mut needs = Vec::new();
  let mut recipes = Vec::with_capacity(experiment.arms.len());

  for arm in &experiment.arms {
    let recipe = apply(base, &arm.set, &format!("experiment {name}, arm {}", arm.name))?;
    let own = parts::union(arm.requires.iter().cloned());

    // What an arm declares as its own is met per dataset when it is planned, so it is not the experiment's.
    needs.extend(recipe.requires().into_iter().filter(|need| !own.contains(need)));

    if matches!(recipe.fit, FitPart::Euclidean(_)) {
      check_enrollment(name, &arm.name, &experiment.protocols, protocols)?;
    }

    recipes.push(recipe);
  }

  let union = parts::union(needs);
  let declared = parts::union(experiment.requires.iter().cloned());

  if union != declared {
    return Err(invalid(
      name,
      &format!(
        "requires [{}], but its parts need [{}]: `requires` is the union of the parts' needs",
        join(&declared),
        join(&union),
      ),
    ));
  }

  Ok(recipes)
}

/// Refuses a Euclidean fit under any protocol but `enrollment`: it fits on the held-out subject's own epochs.
///
/// # Errors
///
/// [`CatalogError::Invalid`].
pub(super) fn check_enrollment(
  experiment: &str,
  arm: &str,
  names: &[impl AsRef<str>],
  protocols: &[Protocol],
) -> Result<(), CatalogError> {
  let listed = |protocol: &&Protocol| names.iter().any(|name| name.as_ref() == protocol.name.name());

  for protocol in protocols.iter().filter(listed) {
    if !matches!(protocol.view_protocol()?, the_view::Protocol::Enrollment { .. }) {
      return Err(invalid(
        experiment,
        &format!(
          "arm {arm} fits `euclidean`, which sees the held-out subject's epochs: only the enrollment protocol \
           allows it, not {}",
          protocol.name
        ),
      ));
    }
  }

  Ok(())
}

/// The requirements, comma separated.
fn join(items: &[Requirement]) -> String {
  items.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

/// [`CatalogError::Invalid`] for experiment `name`.
fn invalid(name: &str, reason: &str) -> CatalogError {
  CatalogError::Invalid {
    at: format!("experiment {name}"),
    reason: reason.to_owned(),
  }
}
