//! [`PyRecipe`]: a recipe read with the library's one parser, varied by dotted path, compared and written back.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyMapping;
use serde_json::Value;
use the::train::Recipe;
use the::train::parts::Slot;
use the::train::recipe::RecipeError;

use super::refuse;
use crate::convert;
use crate::convert::plain;
use crate::view::{Given, JsonMappingHint, JsonObjectHint, Typed, record_hint};

record_hint!(DiffHint, DiffsHint, "thought_embeddings.train", "RecipeDiffRecord");
record_hint!(PartRefHint, PartRefsHint, "thought_embeddings.train", "PartRefRecord");

/// A recipe error as a `TrainError`.
fn to_py_recipe(error: &RecipeError) -> PyErr {
  refuse(crate::error::with_causes(error))
}

/// A Python value as JSON, through the `json` module: what a recipe field or a dict of fields holds.
///
/// # Errors
///
/// `TypeError` for a value JSON cannot hold.
pub(crate) fn json_of(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Value> {
  let text: String = py
    .import("json")?
    .call_method1("dumps", (value,))
    .map_err(|error| {
      let refused = PyTypeError::new_err(format!(
        "a recipe value must be plain JSON (None, a bool, a number, a string, or a list or dict of those): {error}"
      ));

      refused.set_cause(py, Some(error));

      refused
    })?
    .extract()?;

  serde_json::from_str(&text).map_err(|error| PyValueError::new_err(crate::error::with_causes(&error)))
}

/// A recipe: one part per slot, the keyed plain fields, and `exec`, which is never part of a key.
///
/// The slots are program, view, fit, model, text, sampler, loss, optim, schedule, select and eval; `exec` says how a
/// run executes.
///
/// A recipe is read with the same parser the command line and the catalogue use, so the same text gives the same
/// recipe, and the same run key, everywhere. It is immutable: `replace` returns a new one.
///
/// Example:
///     >>> recipe = train.catalog().recipe('demo')
///     >>> recipe.replace({'loss.band': 2}).diff(recipe)[0]['path']
///     '/loss/band'
#[pyclass(name = "Recipe", module = "thought_embeddings.train", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyRecipe {
  /// The library's recipe.
  pub(crate) inner: Arc<Recipe>,
}

impl PyRecipe {
  /// Wraps a library recipe.
  pub(crate) fn new(recipe: Recipe) -> Self {
    Self {
      inner: Arc::new(recipe),
    }
  }
}

#[pymethods]
impl PyRecipe {
  /// Reads a recipe file's text.
  ///
  /// Args:
  ///     text: The TOML text.
  ///
  /// Returns:
  ///     The recipe, every default filled.
  ///
  /// Raises:
  ///     TrainError: The text is not TOML, names a field or part no recipe has, or makes no run.
  ///
  /// Example:
  ///     >>> train.Recipe.parse(text).to_dict()['schema']
  ///     1
  #[staticmethod]
  fn parse(text: &str) -> PyResult<Self> {
    Recipe::parse(text).map(Self::new).map_err(|error| to_py_recipe(&error))
  }

  /// Reads a recipe file.
  ///
  /// Args:
  ///     path: The file.
  ///
  /// Returns:
  ///     The recipe, every default filled.
  ///
  /// Raises:
  ///     OSError: The file cannot be read.
  ///     TrainError: Its text does not read as a recipe.
  ///
  /// Example:
  ///     >>> train.Recipe.load('experiments/recipes/demo.toml').to_dict()['text']['model']
  ///     'tiny-bert'
  #[staticmethod]
  #[expect(clippy::needless_pass_by_value, reason = "PyO3 hands a path argument over owned")]
  fn load(path: PathBuf) -> PyResult<Self> {
    let text =
      std::fs::read_to_string(&path).map_err(|error| PyOSError::new_err(format!("{}: {error}", path.display())))?;

    Self::parse(&text)
  }

  /// Reads a recipe given as a mapping, with the same rules as a file.
  ///
  /// Args:
  ///     value: The recipe as nested mappings of plain values, such as `to_dict` returns.
  ///
  /// Returns:
  ///     The recipe, every default filled.
  ///
  /// Raises:
  ///     TrainError: The mapping names a field or part no recipe has, or makes no run.
  ///     TypeError: A value JSON cannot hold.
  ///
  /// Example:
  ///     >>> train.Recipe.from_dict(recipe.to_dict()) == recipe
  ///     True
  #[staticmethod]
  fn from_dict(py: Python<'_>, value: Given<'_, JsonMappingHint>) -> PyResult<Self> {
    let value = value.0;

    Recipe::from_value(json_of(py, &value)?)
      .map(Self::new)
      .map_err(|error| to_py_recipe(&error))
  }

  /// The same recipe with fields replaced by dotted path, such as `{'loss.band': 2}`.
  ///
  /// Setting a `kind` swaps the part: its table takes the new part's defaults. The changes apply in the mapping's
  /// order.
  ///
  /// Args:
  ///     changes: Each dotted path and its new value.
  ///
  /// Returns:
  ///     A new recipe.
  ///
  /// Raises:
  ///     TrainError: A path names no field, or the result makes no run.
  ///     TypeError: A value JSON cannot hold, or `changes` is not a mapping.
  ///
  /// Example:
  ///     >>> recipe.replace({'loss.band': 2}).to_dict()['loss']['band']
  ///     2
  fn replace(&self, py: Python<'_>, changes: Given<'_, JsonMappingHint>) -> PyResult<Self> {
    let changes = changes.0;
    let changes = changes
      .cast::<PyMapping>()
      .map_err(|_| PyTypeError::new_err("changes must be a mapping of dotted paths to values"))?;

    let mut recipe = (*self.inner).clone();

    for item in changes.items()?.iter() {
      let (path, value): (String, Bound<'_, PyAny>) = item.extract()?;
      recipe = recipe
        .with(&path, json_of(py, &value)?)
        .map_err(|error| to_py_recipe(&error))?;
    }

    Ok(Self::new(recipe))
  }

  /// The paths at which this recipe and another differ, `exec` included, in path order.
  ///
  /// Args:
  ///     other: The recipe to compare with.
  ///
  /// Returns:
  ///     One record per path: `path` (a JSON pointer), `left` (this recipe's value) and `right` (the other's).
  ///
  /// Example:
  ///     >>> recipe.diff(recipe)
  ///     []
  fn diff<'py>(&self, py: Python<'py>, other: &Self) -> PyResult<Typed<'py, DiffsHint>> {
    Ok(Typed::new(plain(py, &self.inner.diff(&other.inner))?))
  }

  /// The recipe as TOML text, every field written out; `Recipe.parse` reads it back to the same recipe.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Raises:
  ///     TrainError: A field holds a value TOML cannot write.
  ///
  /// Example:
  ///     >>> train.Recipe.parse(recipe.to_toml()) == recipe
  ///     True
  fn to_toml(&self) -> PyResult<String> {
    self.inner.to_toml().map_err(|error| to_py_recipe(&error))
  }

  // Each slot's table holds the fields of the part it names, so the tree's shape is the recipe's, not one fixed set.
  /// The recipe as nested dicts, `exec` included: what a run's card records.
  ///
  /// Returns:
  ///     The recipe's fields.
  ///
  /// Example:
  ///     >>> recipe.to_dict()['model']['kind']
  ///     'encoder'
  fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, JsonObjectHint>> {
    Ok(Typed::new(plain(py, &self.inner.keyed_with_exec())?))
  }

  /// The part in each slot, in slot order: `slot`, `kind` and `version`.
  #[getter]
  fn parts<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, PartRefsHint>> {
    Ok(Typed::new(plain(py, &self.inner.parts())?))
  }

  /// What the recipe needs of a dataset, as capability names; `a|b` needs either.
  #[getter]
  fn requires(&self) -> Vec<String> {
    self.inner.requires().iter().map(ToString::to_string).collect()
  }

  /// The registry model the recipe's text slot names.
  #[getter]
  fn text_model(&self) -> String {
    self.inner.text.model().to_owned()
  }

  /// The recipe as Python would spell a summary of it: its model, text model and loss.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> recipe
  ///     Recipe(model='encoder', text='tiny-bert', loss='info_nce')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let kind = |slot: Slot| {
      self
        .inner
        .parts()
        .into_iter()
        .find(|part| part.slot == slot)
        .map_or("", |part| part.kind)
    };

    Ok(format!(
      "Recipe(model={}, text={}, loss={})",
      convert::repr(py, kind(Slot::Model))?,
      convert::repr(py, self.inner.text.model())?,
      convert::repr(py, kind(Slot::Loss))?,
    ))
  }
}
