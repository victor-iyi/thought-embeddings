//! `synthetic`: a small made-up dataset built into a store, for examples and tests.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::view::testing;

use crate::ir::to_py_ir;
use crate::store::PyStore;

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
  kind: "typing.Literal['trials', 'trial_cohort', 'reading', 'readers', 'blocks', 'dropouts', 'cap_reading', 'cap_readers', 'cap_trial_cohort']",
  dataset,
) -> "str")]
pub(crate) fn synthetic(py: Python<'_>, store: &PyStore, kind: &str, dataset: &str) -> PyResult<String> {
  let build = match kind {
    "trials" => testing::trials,
    "trial_cohort" => testing::trial_cohort,
    "reading" => testing::reading,
    "readers" => testing::readers,
    "blocks" => testing::blocks,
    "dropouts" => testing::dropouts,
    "cap_reading" => testing::cap_reading,
    "cap_readers" => testing::cap_readers,
    "cap_trial_cohort" => testing::cap_trial_cohort,
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown synthetic dataset {other:?}; choose one of trials, trial_cohort, reading, readers, blocks, \
         dropouts, cap_reading, cap_readers, cap_trial_cohort"
      )));
    }
  };

  let store = store.inner.clone();

  py.detach(move || build(&store, dataset))
    .map(|key| key.to_hex())
    .map_err(to_py_ir)
}
