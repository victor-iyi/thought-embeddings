//! What a host tells the dashboard about training that the dashboard cannot compute itself: the backends built, the
//! devices with the tuning state they keep, and the parts by slot. The command line and the Python package both send
//! these values, so the pages read one shape from either. Also what a host reads to start a stopped run again
//! ([`resumable`]), and the device opened beside a host's reads ([`resolve_beside`]).
//!
//! # Examples
//!
//! ```
//! let backends = the_train::host::built();
//! let parts = the_train::host::parts_by_slot();
//!
//! assert!(backends.as_array().is_some_and(|names| !names.is_empty()), "this build holds a backend");
//! assert!(parts["slots"].is_array(), "the Parts page reads one entry per slot");
//! ```

mod resume;

use serde::Serialize;
use serde_json::{Value, json};
use the_compute::{BUILT, Compute, ComputeError, DeviceIdentity, DeviceSpec, Settings, TuningReport, tuning_report};
use the_store::{Cancel, StoreError};

use crate::error::TrainError;
use crate::parts::{Needs, PARTS, PartInfo, Slot};

pub use resume::{Resumable, resumable};

/// One device as the dashboard's Devices page reads it: the device's own fields, and the build's tuning state.
#[derive(Serialize)]
struct DeviceEntry<'a> {
  /// The device.
  #[serde(flatten)]
  device: &'a DeviceIdentity,
  /// The tuning state of the build, which every device of the host shares.
  tuning: &'a TuningReport,
}

/// One part as the dashboard's Parts page reads it.
#[derive(Serialize)]
struct PartEntry {
  /// The part's kind, as a recipe names it.
  name: &'static str,
  /// Its version.
  version: u32,
  /// Its fields, each with its default when it has one.
  fields: Vec<FieldEntry>,
  /// The IR capabilities it needs, each `a` or `a|b`.
  needs: Needs,
}

/// One field of a part, as the Parts page reads it.
#[derive(Serialize)]
struct FieldEntry {
  /// Its name.
  name: &'static str,
  /// Its default as TOML; left out for a field a recipe must give.
  #[serde(skip_serializing_if = "Option::is_none")]
  default: Option<&'static str>,
}

/// The names of the backends this build holds.
#[must_use]
pub fn built() -> Value {
  json!(BUILT.iter().map(|backend| backend.name()).collect::<Vec<_>>())
}

/// Every device the host can open, each with the build's tuning state under `tuning`.
///
/// One folder keeps the state of every device, so every entry carries the same report; a device with no state yet
/// still carries one, with nothing in it, so the page says so.
///
/// # Errors
///
/// [`TrainError::Compute`] when the tuning folder cannot be listed or read, or `cancel` fires; [`TrainError::Store`]
/// ([`StoreError::Json`]) when the folder's path cannot be written as JSON.
pub fn devices(settings: &Settings, cancel: &Cancel) -> Result<Value, TrainError> {
  let tuning = tuning_report(settings, cancel)?;
  let devices = the_compute::devices(settings);

  let entries: Vec<DeviceEntry<'_>> = devices
    .iter()
    .map(|device| DeviceEntry {
      device,
      tuning: &tuning,
    })
    .collect();

  serde_json::to_value(&entries).map_err(|source| {
    TrainError::Store(StoreError::Json {
      path: tuning.folder.clone(),
      source,
    })
  })
}

/// Every slot with its parts, as `{"slots": [{"slot", "parts": [{"name", "version", "fields", "needs"}]}]}`.
#[must_use]
pub fn parts_by_slot() -> Value {
  let slots: Vec<Value> = Slot::ALL
    .into_iter()
    .map(|slot| {
      let parts: Vec<PartEntry> = PARTS.iter().filter(|part| part.slot == slot).map(entry).collect();

      json!({ "slot": slot, "parts": parts })
    })
    .collect();

  json!({ "slots": slots })
}

/// A part's row on the Parts page.
fn entry(part: &PartInfo) -> PartEntry {
  let fields = part
    .fields
    .iter()
    .map(|field| FieldEntry {
      name: field.name,
      default: (!field.default.is_empty()).then_some(field.default),
    })
    .collect();

  PartEntry {
    name: part.kind,
    version: part.version,
    fields,
    needs: part.requires,
  }
}

/// The name of the thread [`resolve_beside`] opens the device on.
const DEVICE_THREAD: &str = "the-device";

/// Opens the device `requested` names under `settings` on a thread of its own, named `the-device`, while `reads`
/// (the host's spec, registry or run lookups) run on the calling thread: the device and the reads arrive together.
///
/// `reads` starts no device work and needs no [`Send`], so a host's reads may hold what only its own thread may
/// hold. When both fail, the reads' error is the one returned, as a host that read first and opened the device after
/// would have reported it.
///
/// # Errors
///
/// The reads' error; else the device's, as [`Compute::resolve`] reports it.
///
/// # Panics
///
/// When the device thread panics, the panic goes on on the calling thread.
///
/// # Examples
///
/// ```no_run
/// use the_compute::{DeviceSpec, Settings};
///
/// let settings = Settings::in_dir(std::env::temp_dir().join("the-tuning"));
/// let (compute, spec) =
///   the_train::host::resolve_beside(Some(DeviceSpec::FLEX), &settings, || Ok::<_, the_train::error::TrainError>("a spec"))?;
///
/// assert_eq!(spec, "a spec");
/// println!("{}", compute.identity().id);
/// # Ok::<(), the_train::error::TrainError>(())
/// ```
pub fn resolve_beside<T, E, F>(requested: Option<DeviceSpec>, settings: &Settings, reads: F) -> Result<(Compute, T), E>
where
  F: FnOnce() -> Result<T, E>,
  E: From<ComputeError>,
{
  beside(|| Compute::resolve(requested, settings), reads)
}

/// [`resolve_beside`] over any way of opening a device: `open` on the device thread, `reads` on this one.
///
/// # Errors
///
/// As [`resolve_beside`].
fn beside<T, E, F>(open: impl FnOnce() -> Result<Compute, ComputeError> + Send, reads: F) -> Result<(Compute, T), E>
where
  F: FnOnce() -> Result<T, E>,
  E: From<ComputeError>,
{
  std::thread::scope(|scope| {
    let device = std::thread::Builder::new()
      .name(DEVICE_THREAD.to_owned())
      .spawn_scoped(scope, open);

    let read = reads();
    let compute = match device {
      Ok(handle) => handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
      Err(error) => Err(ComputeError::Spec(format!(
        "the device thread could not start: {error}"
      ))),
    };

    // The reads' error first: the one a host that read before it opened the device reported.
    let read = read?;

    Ok((compute?, read))
  })
}

#[cfg(test)]
mod tests;
