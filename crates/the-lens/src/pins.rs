//! The store pins a lens leaves on what it makes, so a reader finds a run's projection and report without their
//! recipes, and `gc` keeps them.
//!
//! ```text
//! lens.<run key>.projection.<role>.<method>
//! lens.<run key>.report.<role>
//! lens.<run key>.compare.<other run key>.<role>
//! ```

use the_store::{Key, Store};

use crate::LensError;
use crate::projection::Method;

/// What every lens pin starts with.
pub const LENS_PIN_PREFIX: &str = "lens.";

/// The role part of a pin: the role's name, `all` for every row.
fn role_part(role: Option<&str>) -> &str {
  role.unwrap_or("all")
}

/// The pin of the projection of `run`'s rows of `role` (every row for `None`) by `method`.
///
/// # Examples
///
/// ```
/// use the_lens::pins::projection_pin;
/// use the_lens::projection::Method;
/// use the_store::Key;
///
/// let run = Key::from_bytes([0xab; 32]);
///
/// assert_eq!(projection_pin(&run, Some("test"), Method::Umap), format!("lens.{run}.projection.test.umap"));
/// assert_eq!(projection_pin(&run, None, Method::Pca), format!("lens.{run}.projection.all.pca"));
/// ```
#[must_use]
pub fn projection_pin(run: &Key, role: Option<&str>, method: Method) -> String {
  format!("{LENS_PIN_PREFIX}{run}.projection.{}.{method}", role_part(role))
}

/// The pin of the report of `run`'s rows of `role` (every row for `None`).
///
/// # Examples
///
/// ```
/// use the_lens::pins::report_pin;
/// use the_store::Key;
///
/// let run = Key::from_bytes([0xab; 32]);
///
/// assert_eq!(report_pin(&run, Some("test")), format!("lens.{run}.report.test"));
/// assert_eq!(report_pin(&run, None), format!("lens.{run}.report.all"));
/// ```
#[must_use]
pub fn report_pin(run: &Key, role: Option<&str>) -> String {
  format!("{LENS_PIN_PREFIX}{run}.report.{}", role_part(role))
}

/// The pin of the comparison of `run`'s rows of `role` (every row for `None`) with `other`'s.
///
/// # Examples
///
/// ```
/// use the_lens::pins::compare_pin;
/// use the_store::Key;
///
/// let (run, other) = (Key::from_bytes([0xab; 32]), Key::from_bytes([0xcd; 32]));
///
/// assert_eq!(compare_pin(&run, &other, Some("test")), format!("lens.{run}.compare.{other}.test"));
/// ```
#[must_use]
pub fn compare_pin(run: &Key, other: &Key, role: Option<&str>) -> String {
  format!("{LENS_PIN_PREFIX}{run}.compare.{other}.{}", role_part(role))
}

/// Pins the projection and the report a lens made of `run`'s rows of `role` by `method`. Pinning again moves nothing,
/// so a rerun leaves the same two pins.
///
/// # Errors
///
/// The store's errors.
///
/// # Examples
///
/// ```
/// use the_lens::pins::{LENS_PIN_PREFIX, pin_outputs};
/// use the_lens::projection::Method;
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let (run, projection, report) = (Key::from_bytes([1; 32]), Key::from_bytes([2; 32]), Key::from_bytes([3; 32]));
///
/// pin_outputs(&store, &run, Some("test"), Method::Pca, &projection, &report)?;
/// pin_outputs(&store, &run, Some("test"), Method::Pca, &projection, &report)?;
/// assert_eq!(store.pins_with_prefix(LENS_PIN_PREFIX)?.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn pin_outputs(
  store: &Store,
  run: &Key,
  role: Option<&str>,
  method: Method,
  projection: &Key,
  report: &Key,
) -> Result<(), LensError> {
  store.pin(&projection_pin(run, role, method), projection)?;
  store.pin(&report_pin(run, role), report)?;

  Ok(())
}
