//! The `dash` submodule of the native module: the dashboard, its snapshot and the notebook kit.

use pyo3::prelude::*;

/// The dashboard served from this process, its snapshot, and the kit notebooks draw score bars with.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod dash {
  #[pymodule_export]
  use crate::dash::{DashError, PyDashboard, kit, serve, snapshot, start_serve, start_snapshot};
}
