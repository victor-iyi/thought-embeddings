//! `synthetic`: a small made-up dataset built into a store, for examples and tests.

use pyo3::prelude::*;
use the::ir::IrError;
use the::store::{Closed, Key, Store};
use the::view::testing;

use crate::choice::Choice;
use crate::ir::to_py_ir;
use crate::store::PyStore;

/// A synthetic dataset `synthetic` builds, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case", kind = "synthetic dataset")]
pub(crate) enum SyntheticKind {
  /// Three subjects' cued trials with class labels.
  Trials,
  /// The same with five subjects.
  TrialCohort,
  /// Two subjects reading three sentences.
  Reading,
  /// Six subjects in two tasks with shared stimuli.
  Readers,
  /// Trials nested in blocks, with NaN.
  Blocks,
  /// Three subjects with NaN where samples dropped.
  Dropouts,
  /// `reading` on a montage with channel positions.
  CapReading,
  /// `readers` on a montage with channel positions.
  CapReaders,
  /// `trial_cohort` on a montage with channel positions.
  CapTrialCohort,
}

impl SyntheticKind {
  /// The fixture that builds this kind.
  const fn build(self) -> fn(&Store, &str) -> Result<Key, IrError> {
    match self {
      Self::Trials => testing::trials,
      Self::TrialCohort => testing::trial_cohort,
      Self::Reading => testing::reading,
      Self::Readers => testing::readers,
      Self::Blocks => testing::blocks,
      Self::Dropouts => testing::dropouts,
      Self::CapReading => testing::cap_reading,
      Self::CapReaders => testing::cap_readers,
      Self::CapTrialCohort => testing::cap_trial_cohort,
    }
  }
}

/// Builds a small synthetic dataset into a store and pins it under an id, for examples and tests.
///
/// It needs no data and names no real dataset. The kinds are `trials` (three subjects' cued trials with class labels,
/// 64-channel EEG at 1 kHz, no gaze), `trial_cohort` (the same with five subjects, enough for a split), `reading` (two
/// subjects reading three sentences, EEG and gaze at 500 Hz), `readers` (six subjects in two tasks with shared
/// stimuli), `blocks` (trials nested in blocks, with NaN), `dropouts` (three subjects with NaN where samples dropped),
/// and the positioned twins `cap_reading`, `cap_readers` and `cap_trial_cohort`: the same recordings, sample for
/// sample, on a montage with channel positions, which a model needs and the plain fixtures lack.
///
/// The dataset is built into `store` and pinned under the id `dataset`.
///
/// Returns:
///     The dataset index artifact's key, as 64 hex characters.
///
/// Raises:
///     IrError: The dataset could not be written.
///
/// Example:
///     >>> synthetic(store, 'trial_cohort', 'trials')
///     >>> View(store, 'trials').dataset
///     'trials'
#[pyfunction]
#[pyo3(signature = (
  store,
  kind,
  dataset,
) -> "str")]
pub(crate) fn synthetic(
  py: Python<'_>,
  store: &PyStore,
  kind: Choice<SyntheticKind>,
  dataset: &str,
) -> PyResult<String> {
  let build = kind.0.build();

  let store = store.inner.clone();

  py.detach(move || build(&store, dataset))
    .map(|key| key.to_hex())
    .map_err(to_py_ir)
}
