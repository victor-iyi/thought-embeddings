//! The catalogue of the enclosing workspace and the run specs it and a scratch recipe make.
//!
//! [`PyRunSpec`] holds either a spec the library made (a catalogue run, a planned run) or a scratch run that waits for
//! a store: its fold is split when it runs, since the dataset it names lives in the store `run` is given.

use std::sync::Arc;

use pyo3::prelude::*;
use the::store::Store;
use the::train::catalog::{Protocol, ProtocolName};
use the::train::error::TrainError as Error;
use the::train::{Catalog, Recipe, RunSpec};

use super::recipe::PyRecipe;
use super::{refuse, to_py_train_error};
use crate::choice::Choice;
use crate::convert;

/// A scratch run before its fold is split: the recipe and where it runs.
#[derive(Clone)]
pub(crate) struct Scratch {
  /// The recipe, outside the catalogue.
  recipe: Recipe,
  /// The catalogue's protocol it is split under.
  protocol: Protocol,
  /// The dataset.
  dataset: String,
  /// The tasks; every task of the dataset when `None`.
  tasks: Option<Vec<String>>,
  /// The held-out subject.
  held_out: String,
  /// The seed.
  seed: u64,
}

/// A run spec, made by the library or waiting for a store.
#[derive(Clone)]
pub(crate) enum Spec {
  /// The library's spec.
  Ready(RunSpec),
  /// A scratch run whose fold is split when it runs.
  Scratch(Scratch),
}

impl Spec {
  /// The library's spec, splitting a scratch run's fold in `store` first.
  ///
  /// # Errors
  ///
  /// The library's errors for a held-out subject with no fold, an unknown dataset or task, as Python exceptions.
  pub(crate) fn resolve(&self, store: &Store) -> PyResult<RunSpec> {
    let resolved: Result<RunSpec, Error> = match self {
      Self::Ready(spec) => Ok(spec.clone()),
      Self::Scratch(scratch) => RunSpec::scratch(
        store,
        scratch.recipe.clone(),
        &scratch.protocol,
        &scratch.dataset,
        scratch.tasks.as_deref(),
        &scratch.held_out,
        scratch.seed,
      ),
    };

    resolved.map_err(to_py_train_error)
  }

  /// The recipe.
  pub(crate) fn recipe(&self) -> &Recipe {
    match self {
      Self::Ready(spec) => &spec.recipe,
      Self::Scratch(scratch) => &scratch.recipe,
    }
  }

  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  pub(crate) fn name(&self) -> String {
    match self {
      Self::Ready(spec) => spec.name(),
      Self::Scratch(scratch) => format!(
        "scratch/base/{}/{}/{}/{}",
        scratch.dataset, scratch.protocol.name, scratch.held_out, scratch.seed
      ),
    }
  }
}

/// The catalogue of the workspace that encloses the working directory.
///
/// # Errors
///
/// `TrainError` when no workspace encloses it, or its catalogue does not read.
pub(super) fn found() -> PyResult<Catalog> {
  Catalog::find().map_err(to_py_train_error)
}

/// One run to train: a recipe on one fold of a dataset, with a seed.
///
/// A catalogue run comes from a plan; a scratch run from `scratch`, which splits its fold when it runs, in the store
/// `run` is given (`validation` is None until then). Every number from a scratch run is marked scratch.
///
/// Example:
///     >>> spec = train.scratch(recipe, dataset='demo', held_out='S1', seed=1)
///     >>> spec.name
///     'scratch/base/demo/loso/S1/1'
#[pyclass(name = "RunSpec", module = "thought_embeddings.train", frozen)]
#[derive(Clone)]
pub(crate) struct PyRunSpec {
  /// The spec.
  pub(crate) inner: Arc<Spec>,
}

#[pymethods]
impl PyRunSpec {
  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  #[getter]
  fn name(&self) -> String {
    self.inner.name()
  }

  /// The experiment; `scratch` for a recipe outside the catalogue.
  #[getter]
  fn experiment(&self) -> String {
    match &*self.inner {
      Spec::Ready(spec) => spec.experiment.clone(),
      Spec::Scratch(_) => "scratch".to_owned(),
    }
  }

  /// The arm.
  #[getter]
  fn arm(&self) -> String {
    match &*self.inner {
      Spec::Ready(spec) => spec.arm.clone(),
      Spec::Scratch(_) => "base".to_owned(),
    }
  }

  /// Whether the run is outside the catalogue, so every number from it is marked scratch.
  #[getter]
  fn scratch(&self) -> bool {
    match &*self.inner {
      Spec::Ready(spec) => spec.scratch,
      Spec::Scratch(_) => true,
    }
  }

  /// The recipe.
  #[getter]
  fn recipe(&self) -> PyRecipe {
    PyRecipe::new(self.inner.recipe().clone())
  }

  /// The dataset.
  #[getter]
  fn dataset(&self) -> String {
    match &*self.inner {
      Spec::Ready(spec) => spec.dataset.clone(),
      Spec::Scratch(scratch) => scratch.dataset.clone(),
    }
  }

  /// The tasks, sorted; None for a scratch run that takes every task of its dataset.
  #[getter]
  fn tasks(&self) -> Option<Vec<String>> {
    match &*self.inner {
      Spec::Ready(spec) => Some(spec.tasks.clone()),
      Spec::Scratch(scratch) => scratch.tasks.clone(),
    }
  }

  /// The protocol's name.
  #[getter]
  fn protocol(&self) -> Choice<ProtocolName> {
    match &*self.inner {
      Spec::Ready(spec) => Choice(spec.protocol.name),
      Spec::Scratch(scratch) => Choice(scratch.protocol.name),
    }
  }

  /// The held-out subject: the fold.
  #[getter]
  fn held_out(&self) -> String {
    match &*self.inner {
      Spec::Ready(spec) => spec.held_out.clone(),
      Spec::Scratch(scratch) => scratch.held_out.clone(),
    }
  }

  /// The validation subjects of the fold; None for a scratch run until it runs.
  #[getter]
  fn validation(&self) -> Option<Vec<String>> {
    match &*self.inner {
      Spec::Ready(spec) => Some(spec.validation.clone()),
      Spec::Scratch(_) => None,
    }
  }

  /// The training seed.
  #[getter]
  fn seed(&self) -> u64 {
    match &*self.inner {
      Spec::Ready(spec) => spec.seed,
      Spec::Scratch(scratch) => scratch.seed,
    }
  }

  /// The spec as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> spec
  ///     RunSpec(name='scratch/base/demo/loso/S1/1', scratch=True)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "RunSpec(name={}, scratch={})",
      convert::repr(py, self.inner.name())?,
      convert::repr(py, self.scratch())?
    ))
  }
}

/// The experiments of the catalogue of the workspace that encloses the working directory.
///
/// Example:
///     >>> train.catalog().experiments
///     ['demo', 'demo-trials']
#[pyclass(name = "Catalog", module = "thought_embeddings.train", frozen)]
pub(crate) struct PyCatalog {
  /// The library's catalogue.
  inner: Arc<Catalog>,
}

#[pymethods]
impl PyCatalog {
  /// The experiments' names, in file order.
  #[getter]
  fn experiments(&self) -> Vec<String> {
    self.inner.experiments.iter().map(|entry| entry.name.clone()).collect()
  }

  /// The protocols' names, in file order.
  #[getter]
  fn protocols(&self) -> Vec<Choice<ProtocolName>> {
    self
      .inner
      .protocols
      .iter()
      .map(|protocol| Choice(protocol.name))
      .collect()
  }

  /// The datasets an experiment is scheduled on.
  ///
  /// Args:
  ///     experiment: The experiment's name.
  ///
  /// Returns:
  ///     The dataset ids.
  ///
  /// Raises:
  ///     TrainError: The catalogue has no such experiment.
  fn datasets(&self, experiment: &str) -> PyResult<Vec<String>> {
    Ok(
      self
        .inner
        .experiment(experiment)
        .map_err(to_py_train_error)?
        .datasets
        .clone(),
    )
  }

  /// An experiment's recipe, with an arm's changes when one is named.
  ///
  /// Args:
  ///     name: The experiment.
  ///     arm: The arm; the experiment's own recipe when None.
  ///
  /// Returns:
  ///     The recipe.
  ///
  /// Raises:
  ///     TrainError: The catalogue has no such experiment or arm.
  ///
  /// Example:
  ///     >>> train.catalog().recipe('demo', 'band2').to_dict()['loss']['band']
  ///     2
  #[pyo3(signature = (name, arm = None))]
  fn recipe(&self, name: &str, arm: Option<&str>) -> PyResult<PyRecipe> {
    self
      .inner
      .recipe(name, arm)
      .map(PyRecipe::new)
      .map_err(to_py_train_error)
  }

  /// The catalogue as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Catalog(experiments={})",
      convert::repr(py, self.experiments())?
    ))
  }
}

/// Reads the catalogue of the workspace that encloses the working directory, as `the train` does.
///
/// Returns:
///     The catalogue.
///
/// Raises:
///     TrainError: No workspace encloses the working directory, or its catalogue does not read.
///
/// Example:
///     >>> 'demo' in train.catalog().experiments
///     True
#[pyfunction]
pub(crate) fn catalog() -> PyResult<PyCatalog> {
  Ok(PyCatalog {
    inner: Arc::new(found()?),
  })
}

/// One run of a recipe outside the catalogue: marked scratch, so no matrix or summary takes it.
///
/// The fold is the catalogue's protocol's (the only one, or `protocol` when there are several), split when the run
/// starts in the store `run` is given.
///
/// Args:
///     recipe: The recipe.
///     dataset: The dataset, by id.
///     held_out: The held-out subject: the fold.
///     tasks: The tasks; every task of the dataset when None.
///     seed: The training seed.
///     protocol: The catalogue's protocol, one of `view.Protocol`; may be left out when it has one.
///
/// Returns:
///     The spec, as `run` takes it.
///
/// Raises:
///     TrainError: No workspace encloses the working directory, its catalogue does not read, or the protocol is
///         not in the catalogue or must be named.
///     ValueError: The protocol is no protocol's name; the message lists them.
///
/// Example:
///     >>> train.scratch(recipe, dataset='demo', held_out='S1').seed
///     42
#[pyfunction]
#[pyo3(signature = (
  recipe, *, dataset, held_out, tasks: "typing.Sequence[str] | None" = None, seed = 42, protocol = None
))]
pub(crate) fn scratch(
  recipe: &PyRecipe,
  dataset: &str,
  held_out: &str,
  tasks: Option<Vec<String>>,
  seed: u64,
  protocol: Option<Choice<ProtocolName>>,
) -> PyResult<PyRunSpec> {
  let catalog = found()?;

  let protocol = catalog
    .choose_protocol(protocol.map(|Choice(protocol)| protocol.name()))
    .map_err(|error| {
      refuse(format!(
        "{error}; a recipe runs under one protocol of the catalogue: protocol= names it"
      ))
    })?
    .clone();

  Ok(PyRunSpec {
    inner: Arc::new(Spec::Scratch(Scratch {
      recipe: (*recipe.inner).clone(),
      protocol,
      dataset: dataset.to_owned(),
      tasks,
      held_out: held_out.to_owned(),
      seed,
    })),
  })
}
