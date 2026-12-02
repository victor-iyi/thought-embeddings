//! `GET /api/ops/options?parts=...`: what the launch forms offer (experiments, datasets, devices, the remote tier) and
//! the defaults this machine runs with, each default with the sentence that says why. Only the parts asked for are
//! read, on the store's call lane: the catalogue for experiments and datasets, a sample of the machine for devices.
//! The text encoder a machine should use is computed here too, and served with the registry's models.

use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};
use the_runs::probe::SystemSample;
use the_store::Closed;

use super::host::Catalogue;
use super::{Feed, QUEUED, TRAINERS};
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

// A dedicated card this size trains the largest encoder the registry pins with room for the batches; below it, or on
// memory a laptop shares with its system, the small one keeps the machine usable.
/// The device memory from which a GPU counts as large, in bytes.
const LARGE_GPU_BYTES: u64 = 16 << 30;

// A state costs a write of the model and the optimiser; every five minutes a stop or a crash loses little, and the
// writes stay a small share of the time.
/// The seconds between two states a run is started with.
const CHECKPOINT_SECS: u64 = 300;

/// The backend every build carries, on the CPU.
const CPU_BACKEND: &str = "flex";

/// The CPU device as `the devices ls`, `/api/meta` and `--device` name it.
const CPU_DEVICE: &str = "flex:0";

/// A part of the options a page asks for.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Part;
///
/// assert_eq!(Part::from_name("datasets"), Some(Part::Datasets));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case")]
pub enum Part {
  /// The store's folder and the remote tier.
  Workspace,
  /// The system the server runs on.
  Host,
  /// The devices a run may take.
  Devices,
  /// The catalogue's experiments.
  Experiments,
  /// The workspace's datasets.
  Datasets,
  /// The defaults for this machine, each with why.
  Defaults,
  /// The jobs' limits.
  Limits,
}

/// Whether device `id` (`BACKEND:N`) is on the CPU.
fn on_cpu(id: &str) -> bool {
  id.split(':').next() == Some(CPU_BACKEND)
}

/// The devices this build trains on, as `--device` names them: every compiled GPU, else the CPU.
fn usable(compiled: &Value) -> Vec<String> {
  let gpus: Vec<String> = compiled
    .as_array()
    .into_iter()
    .flatten()
    .filter_map(|device| device["id"].as_str())
    .filter(|id| !on_cpu(id))
    .map(str::to_owned)
    .collect();

  if gpus.is_empty() {
    vec![CPU_DEVICE.to_owned()]
  } else {
    gpus
  }
}

/// The most training jobs at once: `given`, else one per device this build trains on; from 1 to [`TRAINERS`].
pub(crate) fn trainers(compiled: &Value, given: Option<usize>) -> usize {
  given.unwrap_or_else(|| usable(compiled).len()).clamp(1, TRAINERS)
}

/// A device a launch form offers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Device {
  /// As `--device` takes it.
  id: String,
  /// What the page shows.
  label: String,
  /// Whether this build can train on it.
  compiled: bool,
  /// Whether it is the default.
  recommended: bool,
}

/// The defaults of the launch forms, with why each was chosen.
#[derive(Clone, Debug, Serialize)]
struct Defaults {
  /// The device of one run.
  device: String,
  /// The devices of a matrix, one worker each: every device this build trains on.
  devices: Vec<String>,
  /// The feed.
  feed: Feed,
  /// The seconds between two states.
  checkpoint_secs: u64,
  /// Whether a run is evaluated on its held-out subject.
  eval: bool,
  /// Why, a short sentence each.
  why: Vec<String>,
}

/// The parts `request` asks for in `parts`, every part when it names none.
///
/// # Errors
///
/// The 400 that names the parts, for a part it does not know.
fn parts(request: &Request) -> Result<Vec<Part>, Response> {
  let Some(asked) = request.param("parts").filter(|asked| !asked.is_empty()) else {
    return Ok(Part::ALL.to_vec());
  };

  asked
    .split(',')
    .map(|name| {
      Part::from_name(name).ok_or_else(|| {
        Response::error(
          400,
          &format!("no part `{name}`; `parts` lists some of {}", Part::NAMES.join(", ")),
        )
      })
    })
    .collect()
}

/// `GET /api/ops/options`: the parts asked for; what cannot be read is named in `errors` and left out.
pub(crate) fn options(shared: &Shared, request: &Request) -> Response {
  let parts = match parts(request) {
    Ok(parts) => parts,
    Err(refusal) => return refusal,
  };

  let mut errors = Vec::new();
  let mut reply = Map::new();

  let catalogue = if parts.contains(&Part::Experiments) || parts.contains(&Part::Datasets) {
    match &shared.workspace {
      Some(workspace) => workspace.catalogue(&shared.store).unwrap_or_else(|error| {
        errors.push(format!("the workspace's catalogue could not be read: {error}"));
        Catalogue::default()
      }),
      None => Catalogue::default(),
    }
  } else {
    Catalogue::default()
  };

  let compiled = &shared.host.devices;
  let (device, why) = device(compiled);

  for part in parts {
    let value = match part {
      Part::Workspace => serde_json::json!({
        "store": store_path(shared.store.root()),
        "remote": remote(shared.remote.as_deref()),
      }),
      Part::Host => serde_json::json!({ "os": std::env::consts::OS }),
      Part::Devices => {
        let sample = crate::locked(&shared.probe)
          .get_or_insert_with(crate::probe::system)
          .sample();

        serde_json::json!(devices(compiled, &sample, &device))
      }
      Part::Experiments => serde_json::json!(catalogue.experiments),
      Part::Datasets => serde_json::json!(catalogue.datasets),
      Part::Defaults => serde_json::json!(defaults(compiled, &device, why.clone())),
      Part::Limits => {
        let (train, other) = shared.jobs.limits();

        serde_json::json!({ "jobs": train + other, "train": train, "other": other, "queued": QUEUED })
      }
    };

    reply.insert(part.name().to_owned(), value);
  }

  reply.insert("errors".to_owned(), serde_json::json!(errors));

  Response::json(200, &Value::Object(reply))
}

/// The store's folder, relative to its workspace when it sits in one.
fn store_path(root: &Path) -> String {
  the_store::find_workspace(root)
    .and_then(|workspace| root.strip_prefix(workspace).ok())
    .unwrap_or(root)
    .display()
    .to_string()
}

/// The configured remote tier: whether there is one, its folder, and whether that folder answers now.
fn remote(remote: Option<&Path>) -> Value {
  serde_json::json!({
    "configured": remote.is_some(),
    "path": remote,
    "reachable": remote.is_some_and(Path::is_dir),
  })
}

/// The device one run takes by default, and why: the first GPU this build trains on, else the CPU.
fn device(compiled: &Value) -> (String, String) {
  let first = usable(compiled)
    .into_iter()
    .next()
    .unwrap_or_else(|| CPU_DEVICE.to_owned());

  let why = if on_cpu(&first) {
    "This build finds no GPU it can train on: the CPU (flex). A GPU whose backend it lacks is listed, not offered"
      .to_owned()
  } else {
    format!("The first GPU this build can use: {first}")
  };

  (first, why)
}

/// The devices a form offers: each the host compiled in and found, then each GPU the probe sees that this build
/// cannot use, and the CPU. Each is named as the host names it (`flex:0`, `cuda:1`), the name `--device` takes.
fn devices(compiled: &Value, sample: &SystemSample, recommended: &str) -> Vec<Device> {
  let mut devices: Vec<Device> = compiled
    .as_array()
    .into_iter()
    .flatten()
    .filter_map(|device| {
      let id = device["id"].as_str()?;
      let name = device["name"].as_str().unwrap_or(id);

      Some(Device {
        id: id.to_owned(),
        label: format!("{name} ({id})"),
        compiled: true,
        recommended: id == recommended,
      })
    })
    .collect();

  for gpu in &sample.dev {
    if !devices.iter().any(|device| device.id == gpu.id) {
      devices.push(Device {
        id: gpu.id.clone(),
        label: format!("GPU {} (not compiled into this build)", gpu.id),
        compiled: false,
        recommended: false,
      });
    }
  }

  if !devices.iter().any(|device| on_cpu(&device.id)) {
    devices.push(Device {
      id: CPU_DEVICE.to_owned(),
      label: format!("CPU ({CPU_DEVICE})"),
      compiled: true,
      recommended: recommended == CPU_DEVICE,
    });
  }

  devices
}

/// The defaults for this machine: one run on `device`, a matrix on every device this build trains on.
fn defaults(compiled: &Value, device: &str, device_why: String) -> Defaults {
  let devices = usable(compiled);

  let why = vec![
    device_why,
    format!(
      "Several folds or seeds run as one matrix, one worker per device this build trains on: {} ({})",
      devices.len(),
      devices.join(", ")
    ),
    "The feed is auto: samples stay on the device when they fit its memory, else batches stream".to_owned(),
    format!(
      "A state every {} minutes: a stop or a crash loses at most that",
      CHECKPOINT_SECS / 60
    ),
    "Each run is scored on its held-out subject when it finishes".to_owned(),
  ];

  Defaults {
    device: device.to_owned(),
    devices,
    feed: Feed::Auto,
    checkpoint_secs: CHECKPOINT_SECS,
    eval: true,
    why,
  }
}

/// A text encoder of the registry, as the choice of one reads it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Encoder<'a> {
  /// Its name.
  pub(crate) name: &'a str,
  /// The bytes of its files.
  pub(crate) bytes: u64,
  /// Whether the store holds every file.
  pub(crate) stored: bool,
}

/// Whether this build trains on a large dedicated GPU: one with at least [`LARGE_GPU_BYTES`] of its own memory.
fn large_gpu(compiled: &Value) -> bool {
  compiled.as_array().into_iter().flatten().any(|device| {
    let id = device["id"].as_str().unwrap_or(CPU_DEVICE);
    let unified = device["unified_memory"].as_bool().unwrap_or(false);

    !on_cpu(id)
      && !unified
      && device["memory_bytes"]
        .as_u64()
        .is_some_and(|bytes| bytes >= LARGE_GPU_BYTES)
  })
}

/// The text encoder this machine should use, and why: the largest on a large dedicated GPU; else the smallest the
/// store holds, else the smallest of the registry.
pub(crate) fn recommended(compiled: &Value, encoders: &[Encoder<'_>]) -> Option<(String, String)> {
  if large_gpu(compiled) {
    let largest = encoders.iter().max_by_key(|encoder| encoder.bytes)?;

    return Some((
      largest.name.to_owned(),
      format!(
        "A large dedicated GPU: the largest text encoder of the registry, {}",
        largest.name
      ),
    ));
  }

  if let Some(held) = encoders
    .iter()
    .filter(|encoder| encoder.stored)
    .min_by_key(|encoder| encoder.bytes)
  {
    return Some((
      held.name.to_owned(),
      format!(
        "No large dedicated GPU: the smallest text encoder this store holds, {}, keeps the machine usable",
        held.name
      ),
    ));
  }

  let smallest = encoders.iter().min_by_key(|encoder| encoder.bytes)?;

  Some((
    smallest.name.to_owned(),
    format!(
      "No large dedicated GPU: the smallest text encoder of the registry, {}, keeps the machine usable",
      smallest.name
    ),
  ))
}

#[cfg(test)]
mod tests;
