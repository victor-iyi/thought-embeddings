//! The `train` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Training: the parts a recipe is made of, recipes, the catalogue, plans, one run and the run matrix.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod train {
  /// A slot of a recipe, which one part fills.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Slot: crate::choice::Alias<the::train::parts::Slot> = crate::choice::Alias::NEW;
  /// How the feed brings batches to the device.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const FeedMode: crate::choice::Alias<the::train::recipe::FeedMode> = crate::choice::Alias::NEW;
  /// Which checkpoints a run keeps.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Keep: crate::choice::Alias<the::train::recipe::Keep> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::train::{
    PyCatalog, PyPlan, PyPlannedRun, PyRecipe, PyRunSpec, TrainError, catalog, matrix, parts, plan, run, scratch,
    start_plan,
  };

  use the::train::recipe::{FeedMode, Keep};

  /// The slots a recipe fills, one part each.
  #[pymodule_export]
  const SLOTS: crate::choice::Names<the::train::parts::Slot> = crate::choice::Names::ALL;
  /// How the feed brings batches to the device: `auto`, `resident`, `stream`.
  #[pymodule_export]
  const FEED_MODES: crate::choice::Names<FeedMode> = crate::choice::Names::ALL;
  /// Which checkpoints a run keeps: `best`, `last`, `all`.
  #[pymodule_export]
  const KEEPS: crate::choice::Names<Keep> = crate::choice::Names::ALL;
}
