//! The read-only lists: this machine's devices with a fresh sample and the claims of the tier, the model registry
//! with what the store holds of each model, the library of parts and plans, this store's sizes, and one artifact by
//! key.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use the_hub::Registry;
use the_runs::list::{RunSummary, State};
use the_store::io::Lane;
use the_store::{GcOptions, Key, Store};

use super::now::is_live;
use super::sourced::Source;
use super::view::io_failure;
use super::{ApiError, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::response::Response;

/// The most manifests one artifact page reads to find the pins that reach its key.
const REACH_MANIFESTS: usize = 4096;

/// `GET /api/devices`: what the host says it sees, a fresh sample of this machine, which run holds each device, and
/// the tier's claims as last listed.
///
/// The sample and each of its devices carry the probe's live source, stamped with the sample's own time (the probe
/// drops a background reading that is no longer fresh rather than send it as this moment's); each claim carries the
/// tier's, stamped when the tier was listed.
pub(super) fn devices(shared: &Shared) -> Result<Response, DashError> {
  devices_of(shared, super::list_runs(&shared.store)?)
}

/// [`devices`] on the runtime: who holds a device from the scan's list once it caught up with the store, else from a
/// listing; the sample and the reply on the call lane.
///
/// # Errors
///
/// As [`devices`], and [`DashError::Cancelled`] once the server stops.
pub(super) async fn devices_async(shared: &Arc<Shared>) -> Result<Response, DashError> {
  let listed = crate::stream::caught_up(shared)
    .await
    .map(|scanned| scanned.listed.clone());
  let (cancel, shared) = (shared.cancel.clone(), Arc::clone(shared));

  the_io::blocking(Lane::Call, &cancel, move |_| match listed {
    Some(listed) => devices_of(&shared, listed),
    None => devices(&shared),
  })
  .await
  .map_err(io_failure)?
}

/// The devices page, with who holds each device read from `listed`, the run summaries as listed.
fn devices_of(shared: &Shared, listed: Vec<RunSummary>) -> Result<Response, DashError> {
  let sample = crate::locked(&shared.probe)
    .get_or_insert_with(crate::probe::system)
    .sample();
  let read = Source::live(Source::PROBE, crate::probe::read_unix_ms(&sample));

  let mut sample = serde_json::json!(sample);
  if let Some(devices) = sample["dev"].as_array_mut() {
    for device in devices {
      device["source"] = serde_json::json!(read);
    }
  }
  sample["source"] = serde_json::json!(read);

  let holders: Vec<serde_json::Value> = listed
    .into_iter()
    .filter(|summary| is_live(summary.state) && !summary.device.is_empty())
    .map(|summary| {
      serde_json::json!({ "device": summary.device, "run": summary.key, "name": summary.name,
        "state": summary.state, "paused": summary.state == State::Paused, "scratch": summary.scratch,
        "source": Source::journal(summary.key) })
    })
    .collect();

  let now = the_store::now_unix_ms();
  // A listing always has its time; a claim without one would be sent with no source, and the page would refuse it.
  let listed = shared
    .claims
    .listed_at_unix_ms()
    .map(|at| Source::live(Source::TIER, at));
  let claims: Vec<serde_json::Value> = shared
    .claims
    .listed()
    .iter()
    .map(|claim| {
      serde_json::json!({ "name": claim.name, "run": claim.run, "owner": claim.holder.who(),
        "host": claim.holder.host, "pid": claim.holder.pid, "expires_unix_ms": claim.holder.expires_unix_ms,
        "live": claim.holder.live_at(now), "note": claim.holder.note, "source": listed })
    })
    .collect();

  ok(&serde_json::json!({
    "host": shared.host.devices,
    "built": shared.host.built,
    "sample": sample,
    "holders": holders,
    "claims": claims,
    "claims_listed_unix_ms": shared.claims.listed_at_unix_ms(),
  }))
}

/// The registry: the one given at start-up, else the one of the workspace that holds the store, else the one found
/// from the working directory.
pub(crate) fn registry(shared: &Shared) -> Result<Registry, DashError> {
  if let Some(registry) = &shared.registry {
    return Ok(registry.clone());
  }

  match the_store::find_workspace(shared.store.root()) {
    Some(workspace) => Ok(Registry::load(workspace)?),
    None => Ok(Registry::find()?),
  }
}

/// `GET /api/models`: each registry entry, which of its files the store holds, and the text encoder this machine
/// should use, with why.
pub(super) fn models(shared: &Shared) -> Result<Response, DashError> {
  let registry = registry(shared)?;
  let states = registry
    .entries()
    .iter()
    .map(|entry| Ok((entry, the_hub::status(&shared.store, entry)?)))
    .collect::<Result<Vec<_>, DashError>>()?;

  let encoders: Vec<crate::ops::Encoder<'_>> = states
    .iter()
    .filter(|(entry, _)| entry.role == the_hub::source::Role::TextEncoder)
    .map(|(entry, state)| crate::ops::Encoder {
      name: &entry.name,
      bytes: entry.source.files.iter().map(|file| file.bytes).sum(),
      stored: state.complete(),
    })
    .collect();
  let recommended = crate::ops::recommended(&shared.host.devices, &encoders)
    .map(|(model, why)| serde_json::json!({ "model": model, "why": why }));

  let models: Vec<serde_json::Value> = states
    .iter()
    .map(|(entry, state)| {
      serde_json::json!({
        "entry": entry,
        "files": state.files,
        "complete": state.complete(),
        "missing_bytes": state.missing_bytes(),
        "fetch": state.fetch_command(),
      })
    })
    .collect();

  ok(&serde_json::json!({ "models": models, "recommended": recommended }))
}

/// `GET /api/library`: the parts the host lists, the registry's models by role, and the plans this store pins with
/// their matrix sizes.
pub(super) fn library(shared: &Shared) -> Result<Response, DashError> {
  library_of(shared, false)
}

/// [`library`] on the runtime: the plans the scan listed once it caught up with the store, else listed here; the
/// registry and the reply on the call lane.
///
/// # Errors
///
/// As [`library`], and [`DashError::Cancelled`] once the server stops.
pub(super) async fn library_async(shared: &Arc<Shared>) -> Result<Response, DashError> {
  let scanned = crate::stream::caught_up(shared).await.is_some();
  let (cancel, shared) = (shared.cancel.clone(), Arc::clone(shared));

  the_io::blocking(Lane::Call, &cancel, move |_| library_of(&shared, scanned))
    .await
    .map_err(io_failure)?
}

/// The library page; `scanned` says a scan's pass listed the plan pins since the request came, so they are not listed
/// again.
fn library_of(shared: &Shared, scanned: bool) -> Result<Response, DashError> {
  let models = match registry(shared) {
    Ok(registry) => serde_json::json!(
      registry
        .entries()
        .iter()
        .map(
          |entry| serde_json::json!({ "name": entry.name, "role": entry.role, "status": entry.status,
          "license": entry.card.license })
        )
        .collect::<Vec<_>>()
    ),
    Err(error) => serde_json::json!({ "error": the_store::WithCauses(&error).to_string() }),
  };

  let mut plans = crate::locked(&shared.plans);
  let listed = if scanned {
    plans.latest()
  } else {
    plans.pinned(&shared.store)?
  };
  let plans: Vec<serde_json::Value> = listed
    .into_iter()
    .map(|(pin, key, file)| {
      let arms: BTreeSet<&str> = file.runs.iter().map(|run| run.arm.as_str()).collect();
      let folds: BTreeSet<&str> = file.runs.iter().map(|run| run.held_out.as_str()).collect();
      let seeds: BTreeSet<u64> = file.runs.iter().map(|run| run.seed).collect();

      serde_json::json!({ "pin": pin, "plan": key, "experiment": file.experiment, "dataset": file.dataset,
        "protocol": file.protocol, "runs": file.runs.len(), "arms": arms.len(), "folds": folds.len(),
        "seeds": seeds.len(), "source": Source::artifact(key) })
    })
    .collect();

  ok(&serde_json::json!({ "parts": shared.host.parts, "models": models, "plans": plans }))
}

/// `GET /api/store`: this store's sizes by artifact kind and by local area, and what a collection would free now.
///
/// Read live, each group with the store's live source. The manifests are read once: the kinds, the totals and the
/// collection all come from that one pass. The pins, the quarantine and the areas are read beside it, and none of
/// them reads a manifest. The collection only reports (artifacts younger than an hour are spared, as `the store gc`
/// spares them). Nothing is removed. A store whose manifests do not all read says so in `collection.error`.
pub(super) fn store(shared: &Shared) -> Result<Response, DashError> {
  ok(&sizes(&shared.store.without_tier())?)
}

/// The reply of [`store`] for `store`, its manifests read once.
fn sizes(store: &Store) -> Result<serde_json::Value, DashError> {
  // The manifests on this thread, and the reads that need none beside them. Each read is already parallel on rayon's
  // pool, so the scoped thread only starts the second group early and waits; this crate takes no rayon dependency
  // for a two-way join.
  let (scanned, beside) = std::thread::scope(|scope| {
    let beside = scope.spawn(|| -> Result<_, the_store::StoreError> {
      Ok((store.pins()?.len(), store.quarantined()?.0, store.local_sizes()?))
    });
    let scanned = store.scan();

    (scanned, beside.join())
  });
  let joined = |what: &str| crate::http::HttpError::Thread(format!("the thread reading the store's {what} panicked"));
  let (manifests, unreadable) = scanned?;
  let (pins, quarantined, local) = beside.map_err(|_| joined("pins and areas"))??;
  let collection = store.gc_report(&manifests, &unreadable, GcOptions::default());
  let read = Source::live(Source::STORE, the_store::now_unix_ms());

  let mut kinds: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
  for manifest in &manifests {
    let entry = kinds.entry(manifest.recipe.kind.as_str()).or_default();
    entry.0 += 1;
    entry.1 += manifest.total_bytes();
  }

  // The totals are the kinds' sums, read in the same pass, so the page's bars and its totals agree.
  let total: u64 = kinds.values().map(|(_, bytes)| bytes).sum();
  let kinds: Vec<serde_json::Value> = kinds
    .into_iter()
    .map(|(kind, (artifacts, bytes))| {
      serde_json::json!({ "kind": kind, "artifacts": artifacts, "bytes": bytes, "source": read })
    })
    .collect();
  let areas: Vec<serde_json::Value> = local
    .iter()
    .map(|(area, bytes)| serde_json::json!({ "area": area, "bytes": bytes, "source": read }))
    .collect();
  let collection = match collection {
    Ok(report) => serde_json::json!({ "artifacts": report.unreachable.len(), "bytes": report.unreachable_bytes,
      "kept": report.kept, "spared": report.spared, "stale_staging": report.stale_staging,
      "old_quarantine": report.old_quarantine, "source": read }),
    Err(error) => serde_json::json!({ "error": the_store::WithCauses(&error).to_string(), "source": read }),
  };

  Ok(serde_json::json!({
    "totals": { "artifacts": manifests.len(), "bytes": total, "pins": pins,
      "unreadable": unreadable.len(), "quarantined": quarantined, "source": read },
    "kinds": kinds,
    "areas": areas,
    "collection": collection,
  }))
}

/// `GET /api/artifacts/{key}`: an artifact by key or unique prefix: its manifest, its recipe, and the pins that reach
/// it through their inputs.
pub(super) fn artifact(shared: &Shared, key: &str) -> Result<Response, DashError> {
  let store = &shared.store;
  let key = match key.parse::<Key>() {
    Ok(key) => key,
    Err(_) => match store.resolve(key)?.as_slice() {
      [key] => *key,
      [] => return Err(ApiError::NotFound(format!("no artifact is known as `{key}`")).into()),
      _ => return Err(ApiError::NotFound(format!("`{key}` names several artifacts")).into()),
    },
  };

  let manifest = store
    .manifest(&key)?
    .ok_or_else(|| ApiError::NotFound(format!("no artifact {key} here or on the tier")))?;

  ok(&serde_json::json!({
    "key": key,
    "manifest": manifest,
    "recipe": manifest.recipe,
    "bytes": manifest.total_bytes(),
    "local": store.contains(&key),
    "pins": reaching(store, &key)?,
    "source": Source::artifact(key),
  }))
}

/// The pins that name `key` or reach it through the inputs of what they name, read from local manifests, at most
/// [`REACH_MANIFESTS`] of them.
fn reaching(store: &Store, key: &Key) -> Result<Vec<serde_json::Value>, DashError> {
  let local = store.without_tier();
  let mut found = Vec::new();
  let mut read = 0;

  // A breadth-first walk from each pin down its inputs; each pin's walk stops at the key or at the bound.
  for (name, pinned) in local.pins()? {
    let mut queue = VecDeque::from([pinned]);
    let mut seen = BTreeSet::new();

    while let Some(next) = queue.pop_front() {
      if next == *key {
        found.push(serde_json::json!({ "pin": name, "key": pinned, "direct": pinned == *key }));
        break;
      }

      if read >= REACH_MANIFESTS || !seen.insert(next) {
        continue;
      }

      read += 1;

      if let Some(manifest) = local.manifest(&next)? {
        queue.extend(manifest.recipe.inputs.iter().copied());
      }
    }
  }

  Ok(found)
}

#[cfg(test)]
mod tests {
  use the_store::testing::reads;
  use the_store::{Determinism, Producer, Recipe};

  use super::*;

  #[test]
  fn the_store_page_reads_the_manifests_once() -> Result<(), Box<dyn std::error::Error>> {
    reads::record()?;

    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;

    for n in 0..3 {
      let recipe = Recipe::new("test.sized", Producer::built_in("test", "1")).params(&n)?;
      store.get_or_create(&recipe, Determinism::Exact, |dir| {
        Ok(std::fs::write(dir.join("x.bin"), [0_u8; 10])?)
      })?;
    }

    // Publishing hashed each file once; only what the page reads after that is counted.
    let before = reads::under(root.path()).len();
    let reply = sizes(&store)?;

    assert_eq!(
      reads::under(root.path()).split_off(before),
      [root.path()],
      "one pass over the manifests, and no file hashed"
    );
    assert_eq!(reply["totals"]["artifacts"], 3);
    assert_eq!(reply["totals"]["bytes"], 30);
    assert_eq!(reply["kinds"][0]["kind"], "test.sized");
    assert_eq!(
      reply["collection"]["spared"], 3,
      "younger than an hour: spared, as `the store gc` spares them"
    );

    Ok(())
  }

  /// A probe that reads nothing.
  struct Blank;

  impl the_runs::probe::Probe for Blank {
    fn sample(&mut self) -> the_runs::probe::SystemSample {
      the_runs::probe::SystemSample::default()
    }
  }

  #[test]
  fn a_poisoned_probe_lock_still_answers_the_devices_page() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let mut options = crate::DashOptions::default();
    options.limits.disk_every = None;
    let shared = crate::http::shared(&store, crate::HostInfo::default(), &options, "127.0.0.1:0".parse()?)?;

    *crate::locked(&shared.probe) = Some(Box::new(Blank));
    let poisoner = std::thread::scope(|scope| {
      scope
        .spawn(|| {
          let _held = crate::locked(&shared.probe);
          panic!("a holder panics and poisons the lock");
        })
        .join()
    });

    assert!(poisoner.is_err() && shared.probe.is_poisoned());

    let response = devices(&shared)?;

    assert_eq!(response.status, 200, "a server fault is not answered as a missing page");

    Ok(())
  }
}
