//! A snapshot of the dashboard as one HTML file: the same page, its styles, scripts and modules inlined, and the
//! answers of the API for the selected runs or plan in one JSON block. It needs no server, opens offline, names no
//! address and holds no control token. The file is also published as a `runs.export` artifact.
//!
//! [`snapshot`] builds the state a server would share, with control off and no listener or thread, asks the API's
//! own dispatcher for everything the pages ask of the selected runs (parsing each request as a served page's would be,
//! so each answer is the bytes a server would send), and writes the file. A page of the snapshot reads its answers from
//! the block through `assets/snapshot.js` instead of the network; what the block does not hold answers "not in this
//! snapshot".

mod collect;
mod page;
mod restrict;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use serde_json::{Value, json};
use the_store::{Cancel, Determinism, Key, Outcome, Recipe, Store, producer};

use crate::error::DashError;
use crate::http::{DashOptions, HostInfo, Limits};

/// The artifact kind a published snapshot has.
pub const KIND: &str = "runs.export";

/// The version of the snapshot's producer; bump it when the document changes for the same answers.
pub const VERSION: u32 = 2;

// A stored snapshot inlines every asset, and its key holds `VERSION`, not the assets: a changed asset with the same
// version would hand out the old page. A test pins this digest with the version, so changing either alone fails.
/// The BLAKE3 of every embedded asset's path and bytes, as of [`VERSION`].
#[cfg(test)]
const PAGE_DIGEST: &str = "22b7548dfd35cfe957c3dd293a94c95800acbaa0fcd44c78770c7be731e0038c";

/// The file a snapshot artifact holds.
pub const FILE: &str = "snapshot.html";

/// The schema of the answers block.
pub const SCHEMA: &str = "the.dash.snapshot/1";

/// The errors of the `snapshot` module.
#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
  /// The selection names no run.
  #[error("the selection names no run")]
  Empty,
  /// A run or plan the selection names is not in the store, or a name matches several plans.
  #[error("nothing here is known as `{0}` (a run's key, id or name, or one pinned plan)")]
  Unknown(String),
  /// A request a snapshot needs answered was not answered.
  #[error("the server answered {status} to `{path}`: {message}")]
  Answer {
    /// The request.
    path: String,
    /// The status.
    status: u16,
    /// What the server said.
    message: String,
  },
  /// A request the snapshot made does not read as one.
  #[error("the request for `{path}` does not read: {why}")]
  Request {
    /// The request.
    path: String,
    /// What is wrong with it.
    why: String,
  },
  /// The page this crate embeds does not have the shape a snapshot is made from.
  #[error("the page cannot be made into a snapshot: {0}")]
  Page(String),
  /// `index.html` links a stylesheet that is not one of the embedded assets, so a snapshot could not carry it.
  #[error("`index.html` links the stylesheet `assets/{0}`, which is not an embedded asset")]
  Stylesheet(String),
  /// The answers do not serialise.
  #[error("the answers do not serialise: {0}")]
  Json(#[source] serde_json::Error),
  /// The file could not be written.
  #[error("cannot write {path}: {source}")]
  Write {
    /// The file.
    path: PathBuf,
    /// What the system said.
    #[source]
    source: std::io::Error,
  },
}

/// What a snapshot is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
  /// These runs, each named by key, id, a unique prefix or name.
  Runs(Vec<String>),
  /// Every run of one pinned plan, named by its pin or a prefix of its key; its matrices come with it.
  Plan(String),
}

/// What [`snapshot`] made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
  /// The key of the `runs.export` artifact that holds the file.
  pub key: Key,
  /// Whether this call made the artifact; `false` when a snapshot of the same answers was already published, whose
  /// file was copied to `out`.
  pub created: bool,
  /// The size of the file in bytes.
  pub bytes: u64,
  /// The runs it holds.
  pub runs: Vec<String>,
  /// How many API answers it holds.
  pub answers: usize,
}

/// Writes a snapshot of `selection` to `out` and publishes it as a `runs.export` artifact.
///
/// `host` and `options` are what the dashboard would be served with (its registry and tier are read the same way);
/// control is off, and the store's disk is not read, so a snapshot carries no disk warning. The artifact is keyed by the selected runs and the answers, not by when they were read: a second
/// snapshot that reads the same answers is the stored file, copied to `out`, with the time the first one was taken.
///
/// A cancelled snapshot keeps nothing: run again, it asks every question again from the start.
///
/// # Errors
///
/// [`DashError::Cancelled`] when `cancel` is set, [`SnapshotError`] for a selection that names nothing, an answer the
/// server refuses, and a file that cannot be written, and the server's and the store's errors.
pub fn snapshot(
  store: &Store,
  host: HostInfo,
  options: &DashOptions,
  selection: &Selection,
  out: &Path,
  cancel: &Cancel,
) -> Result<Snapshot, DashError> {
  let serving = DashOptions {
    bind: IpAddr::V4(Ipv4Addr::LOCALHOST),
    port: 0,
    control: false,
    token: None,
    exe: None,
    // A disk listing starts on a thread and is never waited for, so a snapshot that read it would pay for an answer
    // it does not keep.
    limits: Limits {
      disk_every: None,
      ..options.limits
    },
    ..options.clone()
  };
  // Nothing binds the address: the request checks it names are never run, since no request comes over a socket.
  let shared = crate::http::shared(store, host, &serving, SocketAddr::new(serving.bind, 0))?;

  // A served page sees the tier's claims once the server has listed them; list them now, once.
  shared.claims.poll(Instant::now());

  let collected = collect::collect(&shared, selection, cancel)?;
  let selected = match selection {
    Selection::Runs(_) => json!({ "kind": "runs", "runs": collected.runs }),
    Selection::Plan(name) => json!({ "kind": "plan", "plan": name, "runs": collected.runs }),
  };
  // The answers are hashed as they are serialised, into no buffer; the page is built only when the store lacks it.
  let mut answers = blake3::Hasher::new();
  serde_json::to_writer(&mut answers, &(&selected, &collected.answers)).map_err(SnapshotError::Json)?;

  let recipe = Recipe::new(KIND, producer!("the-dash/snapshot", VERSION)).params(&json!({
    "format": "html",
    "runs": collected.runs,
    "answers": answers.finalize().to_hex().to_string(),
  }))?;
  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
    let html = page::build(&Data {
      schema: SCHEMA,
      taken_unix_ms: crate::api::now_unix_ms(),
      selection: &selected,
      answers: &collected.answers,
    })?;
    std::fs::write(dir.join(FILE), html)?;

    Ok(())
  })?;

  // The stored file is the one handed out: a repeat of the same answers gives the first one's bytes.
  let bytes = copy_whole(&artifact.path(FILE)?, out).map_err(|source| SnapshotError::Write {
    path: out.to_owned(),
    source,
  })?;

  Ok(Snapshot {
    key: artifact.manifest.key,
    created: outcome == Outcome::Created,
    bytes,
    runs: collected.runs,
    answers: collected.answers.len(),
  })
}

/// Copies `from` to `out` through a sibling written first and renamed onto `out`, so a copy cut short never leaves a
/// part of a page at `out`; the sibling is removed when the copy fails.
fn copy_whole(from: &Path, out: &Path) -> std::io::Result<u64> {
  let partial = out.with_extension("html.partial");
  let copied = std::fs::copy(from, &partial).and_then(|bytes| std::fs::rename(&partial, out).map(|()| bytes));

  if copied.is_err() {
    let _ = std::fs::remove_file(&partial);
  }

  copied
}

/// The answers block of a snapshot.
#[derive(Serialize)]
struct Data<'a> {
  /// [`SCHEMA`].
  schema: &'static str,
  /// When the answers were read, milliseconds since the Unix epoch.
  taken_unix_ms: u64,
  /// What was selected, and the runs it named.
  selection: &'a Value,
  /// The answers, each as the API wrote it.
  answers: &'a [collect::Answer],
}

#[cfg(test)]
mod tests {
  use super::{PAGE_DIGEST, VERSION, copy_whole};

  #[test]
  fn the_version_is_bumped_with_every_change_of_an_embedded_asset() {
    let mut hasher = blake3::Hasher::new();

    for (path, bytes) in crate::assets::FILES {
      hasher.update(&(path.len() as u64).to_le_bytes());
      hasher.update(path.as_bytes());
      hasher.update(&(bytes.len() as u64).to_le_bytes());
      hasher.update(bytes);
    }

    assert_eq!(
      (VERSION, hasher.finalize().to_hex().as_str()),
      (2, PAGE_DIGEST),
      "an asset changed: bump `VERSION`, and pin it here with the new digest"
    );
  }

  #[test]
  fn a_failed_copy_leaves_the_file_at_out_as_it_was_and_no_part_beside_it() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let (from, out) = (dir.path().join("stored.html"), dir.path().join("snapshot.html"));
    std::fs::write(&out, b"an earlier snapshot")?;

    assert!(copy_whole(&from, &out).is_err(), "there is nothing to copy");
    assert_eq!(std::fs::read(&out)?, b"an earlier snapshot");
    assert!(!out.with_extension("html.partial").exists());

    std::fs::write(&from, b"<!doctype html>")?;

    assert_eq!(copy_whole(&from, &out)?, 15);
    assert_eq!(std::fs::read(&out)?, b"<!doctype html>");
    assert!(!out.with_extension("html.partial").exists(), "renamed onto `out`");

    Ok(())
  }
}
