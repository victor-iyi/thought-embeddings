//! The devices this build can open, and the backends compiled in, as a frame and as names.

use polars::prelude::{DataFrame, NamedFrom, Series};
use the::compute::Settings;

use crate::error::NbResult;
use crate::frames::frame;

/// The backends compiled into this build, in the order `auto` tries them.
#[must_use]
pub fn backends() -> Vec<&'static str> {
  the::compute::BUILT.iter().map(|backend| backend.name()).collect()
}

impl crate::Context {
  /// The devices of this build as [`devices`] lists them, under this context's compute settings.
  ///
  /// # Errors
  ///
  /// The store's error for its compute area, and a polars error.
  pub fn devices(&self) -> NbResult<DataFrame> {
    devices(&Settings::in_dir(self.store.local(the::store::Area::Compute)?))
  }
}

/// Every device of every compiled-in backend that opens under `settings`: `id`, `backend`, `name`, `memory_bytes`
/// (null where the backend does not report it), `unified_memory`, `driver`.
///
/// # Errors
///
/// A polars error when the frame cannot be built.
pub fn devices(settings: &Settings) -> NbResult<DataFrame> {
  let found = the::compute::devices(settings);

  frame(vec![
    Series::new("id".into(), found.iter().map(|d| d.id.to_string()).collect::<Vec<_>>()).into(),
    Series::new(
      "backend".into(),
      found.iter().map(|d| d.id.backend.name()).collect::<Vec<_>>(),
    )
    .into(),
    Series::new("name".into(), found.iter().map(|d| d.name.clone()).collect::<Vec<_>>()).into(),
    Series::new(
      "memory_bytes".into(),
      found.iter().map(|d| d.memory_bytes).collect::<Vec<_>>(),
    )
    .into(),
    Series::new(
      "unified_memory".into(),
      found.iter().map(|d| d.unified_memory).collect::<Vec<_>>(),
    )
    .into(),
    Series::new(
      "driver".into(),
      found.iter().map(|d| d.driver.clone()).collect::<Vec<_>>(),
    )
    .into(),
  ])
}
