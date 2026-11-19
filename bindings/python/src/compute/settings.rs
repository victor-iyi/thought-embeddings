//! The one set of runtime settings this process opens its devices under.

use std::path::PathBuf;
use std::sync::OnceLock;

use the::compute::{ComputeError, Settings};
use the::store::{Store, areas};

/// The settings the first caller chose; the runtime accepts no others for the life of the process.
static SETTINGS: OnceLock<Settings> = OnceLock::new();

/// The settings every device of this process is opened under.
///
/// The first call decides. With a store, tuning state lives in the store's `compute` area, where the `the` binary keeps
/// it; without one, in a folder of this process under the system's temporary folder, which no store ever sees. Every
/// later call returns the first one's settings, whatever store it holds, since a second configuration is refused.
///
/// # Errors
///
/// [`ComputeError::Store`] if the store's compute area cannot be created.
pub(crate) fn process(store: Option<&Store>) -> Result<Settings, ComputeError> {
  if let Some(settings) = SETTINGS.get() {
    return Ok(settings.clone());
  }

  let tuning: PathBuf = match store {
    Some(store) => store.local(areas::COMPUTE)?,
    None => std::env::temp_dir().join(format!("thought-embeddings-compute-{}", std::process::id())),
  };

  Ok(SETTINGS.get_or_init(|| Settings::in_dir(tuning)).clone())
}
