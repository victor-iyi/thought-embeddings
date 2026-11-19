//! What a host tells the dashboard about training that the dashboard cannot compute itself: the backends built, the
//! devices with the tuning state they keep, and the parts by slot. The command line and the Python package both send
//! these values, so the pages read one shape from either.

use serde::Serialize;
use serde_json::{Value, json};
use the_compute::{BUILT, DeviceIdentity, Settings, TuningReport, tuning_report};
use the_store::{Cancel, StoreError};

use crate::error::TrainError;
use crate::parts::{PARTS, PartInfo, SLOTS};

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
  needs: &'static [&'static str],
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
  let slots: Vec<Value> = SLOTS
    .iter()
    .map(|&slot| {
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

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_part_is_listed_once_under_its_slot_with_its_needs_and_only_given_defaults() {
    let listed = parts_by_slot();
    let slots = listed["slots"].as_array().cloned().unwrap_or_default();
    let mut seen = 0;

    assert_eq!(slots.len(), SLOTS.len());

    for slot in &slots {
      for part in slot["parts"].as_array().cloned().unwrap_or_default() {
        let info = PARTS
          .iter()
          .find(|info| info.slot == slot["slot"] && info.kind == part["name"])
          .expect("every listed part is one of PARTS");

        assert_eq!(part["version"], info.version);
        assert_eq!(part["needs"], json!(info.requires));

        for (field, written) in info
          .fields
          .iter()
          .zip(part["fields"].as_array().cloned().unwrap_or_default())
        {
          assert_eq!(written["name"], field.name);
          assert_eq!(written.get("default").is_some(), !field.default.is_empty());
        }

        seen += 1;
      }
    }

    assert_eq!(seen, PARTS.len());
  }
}
