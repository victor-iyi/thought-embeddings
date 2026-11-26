//! The `view` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Views over THE-IR for any dataset: epochs, NaN runs, masks, splits, frames, fitted transforms and packed batches.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod view {
  /// A role in a fold, as `Frame.role`, `Frame.fit` and `Splits.members` take it.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Role: crate::choice::Alias<the::view::Role> = crate::choice::Alias::NEW;
  /// Which of an anchor's segments an epoch keeps.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Policy: crate::choice::Alias<the::view::Policy> = crate::choice::Alias::NEW;
  /// Whether epochs lying inside another anchor's are left out or kept.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Containment: crate::choice::Alias<the::view::Containment> = crate::choice::Alias::NEW;
  /// How a split holds subjects, stimuli or tasks out.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Protocol: crate::choice::Alias<the::train::catalog::ProtocolName> = crate::choice::Alias::NEW;
  /// What `Frame.fit` fits.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Transform: crate::choice::Alias<crate::view::TransformName> = crate::choice::Alias::NEW;
  /// Whether a fit pools epochs or fits each subject separately.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Per: crate::choice::Alias<the::view::Per> = crate::choice::Alias::NEW;
  /// What `Frame.band_power` averages: the envelope or its square.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Measure: crate::choice::Alias<the::view::Measure> = crate::choice::Alias::NEW;
  /// Which synthetic dataset `synthetic` builds; the `cap_` kinds are the positioned twins of `reading`, `readers`
  /// and `trial_cohort`: the same recordings with channel positions, which a model needs.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const SyntheticKind: crate::choice::Alias<crate::view::SyntheticKind> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::view::{
    Exported, PyBandPower, PyBatch, PyEpochs, PyFitted, PyFoldFrame, PyFrame, PyMasks, PyNan, PyPackAhead, PyPrepared,
    PySplits, PyView, ViewError, synthetic,
  };
  use the::view::{epoch, nan, part_run, run, segment, unit, unit_column, unit_row};

  /// Column names of `Epochs.table`.
  #[pymodule_export]
  const EPOCH_COLUMNS: [&str; epoch::WIDTH] = epoch::NAMES;
  /// Column names of `Epochs.segments`.
  #[pymodule_export]
  const SEGMENT_COLUMNS: [&str; segment::WIDTH] = segment::NAMES;
  /// Column names of `Nan.runs`.
  #[pymodule_export]
  const RUN_COLUMNS: [&str; part_run::WIDTH] = part_run::NAMES;
  /// Column names of `Masks.units`.
  #[pymodule_export]
  const MASK_UNIT_COLUMNS: [&str; unit::WIDTH] = unit::NAMES;
  /// Column names of `Masks.nan`.
  #[pymodule_export]
  const MASK_NAN_COLUMNS: [&str; nan::WIDTH] = nan::NAMES;
  /// Column names of `Masks.runs`.
  #[pymodule_export]
  const MASK_RUN_COLUMNS: [&str; run::WIDTH] = run::NAMES;
  /// Column names of `Splits.unit_rows`.
  #[pymodule_export]
  const UNIT_ROW_COLUMNS: [&str; unit_row::WIDTH] = unit_row::NAMES;
  /// Column names of `Splits.unit_columns`.
  #[pymodule_export]
  const UNIT_COLUMNS: [&str; unit_column::WIDTH] = unit_column::NAMES;
  /// The roles, by code: what `Batch.roles` holds an index of.
  #[pymodule_export]
  const ROLES: crate::choice::Names<the::view::Role> = crate::choice::Names::ALL;
  /// Marks an absent subject, unit, stimulus or recording in a batch.
  #[pymodule_export]
  const UNSET: u32 = the::view::UNSET;
  /// Marks an epoch with no role in `Batch.roles`.
  #[pymodule_export]
  const NO_ROLE: u8 = the::view::NO_ROLE;
}
