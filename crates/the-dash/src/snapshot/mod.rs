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
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use collect::Asking;
use futures_util::FutureExt as _;
use serde::Serialize;
use serde_json::{Value, json};
use the_io::IoError;
use the_store::{Cancel, Determinism, Key, Outcome, Recipe, Store, producer};

use crate::error::DashError;
use crate::http::{DashOptions, HostInfo, Limits, Shared};

/// The artifact kind a published snapshot has.
pub const KIND: &str = "runs.export";

/// The version of the snapshot's producer; bump it when the document changes for the same answers.
pub const VERSION: u32 = 13;

// A stored snapshot inlines every asset, and its key holds `VERSION`, not the assets: a changed asset with the same
// version would hand out the old page. A test pins this digest with the version, so changing either alone fails.
/// The BLAKE3 of every embedded asset's path and bytes, as of [`VERSION`].
#[cfg(test)]
const PAGE_DIGEST: &str = "8e28c4111531b9146ebde8bde788498850812fc86facadd77fbd8373f2ec5983";

/// The file a snapshot artifact holds.
pub const FILE: &str = "snapshot.html";

/// The schema of the answers block.
pub const SCHEMA: &str = "the.dash.snapshot/1";

/// The errors of the `snapshot` module.
///
/// # Examples
///
/// ```
/// use the_dash::snapshot::SnapshotError;
///
/// let error = SnapshotError::Unknown("nope".to_owned());
///
/// assert!(error.to_string().starts_with("no run or plan here is known as `nope`"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
  /// The selection names no run.
  #[error("the selection names no run; name at least one")]
  Empty,
  /// A run or plan the selection names is not in the store, or a name matches several plans.
  #[error("no run or plan here is known as `{0}`; name a run by its key, id or name, or one pinned plan")]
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
  #[error("the request for `{path}` is malformed: {why}")]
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
  #[error("cannot write the answers as JSON")]
  Json(#[source] serde_json::Error),
  /// The answers could not be asked on the runtime: on one of its own threads, or when it fails.
  #[error("cannot collect the snapshot")]
  Io(#[source] IoError),
  /// The file could not be written.
  #[error("cannot write {path}")]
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
/// control is off, and the store's disk is not read, so a snapshot carries no disk warning. The artifact is keyed by
/// the selected runs and the answers, not by when they were read: a second snapshot that reads the same answers is the
/// stored file, copied to `out`, with the time the first one was taken.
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
  let shared = Arc::new(crate::http::shared(
    store,
    host,
    &serving,
    SocketAddr::new(serving.bind, 0),
  )?);

  // A served page sees the tier's claims once the server has listed them; list them now, once.
  shared.claims.poll(Instant::now());

  let collected = collected(&shared, selection, cancel)?;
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

/// The answers of a snapshot of `selection`: asked on the runtime from this plain thread, plans and runs a few at a
/// time; on a pool's thread, which may not wait on the runtime, one after another here. A runtime thread is refused.
///
/// # Errors
///
/// As [`collect::collect`], and [`SnapshotError::Io`] on a runtime thread or when the runtime fails.
fn collected(shared: &Arc<Shared>, selection: &Selection, cancel: &Cancel) -> Result<collect::Collected, DashError> {
  let asked = collect::collect(Arc::clone(shared), selection.clone(), cancel.clone(), Asking::Runtime);

  match the_io::block_on(asked, cancel) {
    Ok(collected) => collected,
    Err(IoError::SyncOnWorker { .. }) => {
      let here = collect::collect(Arc::clone(shared), selection.clone(), cancel.clone(), Asking::Here);

      // Asked here, every request is answered on this thread: the future never waits, so one poll ends it.
      here
        .now_or_never()
        .unwrap_or_else(|| Err(SnapshotError::Io(IoError::Closed).into()))
    }
    Err(IoError::Cancelled | IoError::Closed) => Err(DashError::Cancelled),
    Err(error) => Err(SnapshotError::Io(error).into()),
  }
}

/// Copies `from` to `out` through a sibling written first and renamed onto `out`, so a copy cut short never leaves a
/// part of a page at `out`; the sibling is removed when the copy fails. Each call names its own sibling, so two
/// copies to one `out` never write the same one.
fn copy_whole(from: &Path, out: &Path) -> std::io::Result<u64> {
  static COPIES: AtomicU64 = AtomicU64::new(0);

  let name = out
    .file_name()
    .map_or_default(|name| name.to_string_lossy().into_owned());
  let partial = out.with_file_name(format!(
    ".{name}.{}.{}.partial",
    std::process::id(),
    COPIES.fetch_add(1, Ordering::Relaxed)
  ));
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
mod tests;
