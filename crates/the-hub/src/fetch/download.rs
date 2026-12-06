//! `fetch`: the download of what the store lacks, as one work list on the shared network budget.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use the_ingest::{Obtained, RemoteFile, fetch_files_async};
use the_io::OnDrop;
use the_store::io::Lane;
use the_store::{Area, Cancel, Key, Store};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tracing::{Instrument as _, info, info_span};

use super::HubOptions;
use super::state::{ModelState, status_many};
use crate::HubError;
use crate::api::resolve_url;
use crate::error::TASK_PANICKED;
use crate::source::{ModelEntry, ModelSource, SourceFile, endpoint_host, file_recipe, sha256_hex};
use publish::{prune_partials, publish_one, settle};

/// The async form a refused blocking fetch names.
const FETCH_ASYNC: &str = "the_hub::fetch_async";

/// The name of the folder the partial files of one repository's commit wait in, under the store's downloads area, so
/// an interrupted fetch resumes there.
fn partial_name(source: &ModelSource) -> String {
  sha256_hex(
    format!(
      "{}\n{}\n{}",
      endpoint_host(&source.endpoint),
      source.repo,
      source.revision
    )
    .as_bytes(),
  )
}

/// One file of the work list: the entry it was planned for and what it is.
struct Work {
  /// The source the file belongs to.
  source: ModelSource,
  /// The file.
  file: SourceFile,
  /// Its artifact's key.
  key: Key,
  /// Its download, under the downloads area.
  remote: RemoteFile,
}

/// Downloads the missing files of each entry; the only function that reaches the network for weights.
///
/// Each file is requested at `resolve/<commit>/<path>`, ranged and resumable, and checked against the registry's size
/// and SHA-256 as bytes arrive. Every missing file of every entry goes into one work list (a file two entries name is
/// downloaded once), up to [`HubOptions::jobs`] at a time and never more than the process's network budget allows. A
/// partial download waits under the store's `downloads` area; each file moves into its artifact by rename as soon as
/// its checksum matches, so a fetch that fails keeps every file it finished. Files already in the store are not
/// requested, and only the files an entry lists are fetched.
///
/// It runs on the async runtime and waits for it here: a thread of that runtime or of a rayon pool is refused.
///
/// # Errors
///
/// [`HubError::Unpinned`] if a missing file has no SHA-256 in the registry (before any request),
/// [`HubError::Ingest`] if a download fails (a checksum mismatch among them; the lowest file of the work list that
/// failed is named) or the call runs on a thread that must not wait
/// ([`IngestError::WrongThread`](the_ingest::IngestError::WrongThread)),
/// [`HubError::Store`] if an artifact cannot be published, and [`HubError::Cancelled`] if `cancel` fires; partial
/// files stay, and a rerun resumes them.
///
/// # Examples
///
/// ```
/// use the_store::{Area, Cancel, Store};
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let server = the_hub::testing::hub(the_hub::testing::files());
/// let options = the_hub::testing::options(&server);
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// let states = the_hub::fetch::fetch(&store, &[entry], &options, &Cancel::new())?;
///
/// assert!(states[0].complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fetch(
  store: &Store,
  entries: &[&ModelEntry],
  options: &HubOptions,
  cancel: &Cancel,
) -> Result<Vec<ModelState>, HubError> {
  blocking_form(store, entries, None, options, cancel)
}

/// [`fetch`] with the plan already made: `plan` is what [`status_many`] said of `entries`, in their order.
///
/// Only what `plan` lists as missing is asked for, so a caller that printed the plan does not read the store again.
/// The states returned are `plan` with each file this call published marked present.
///
/// # Errors
///
/// As [`fetch`]; [`HubError::Invalid`] if `plan` does not hold one state per entry.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store};
///
/// let entry = the_hub::testing::entry();
/// let server = the_hub::testing::hub(the_hub::testing::files());
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// let plan = the_hub::fetch::status_many(&store, &[&entry])?;
/// let states = the_hub::fetch::fetch_planned(&store, &[&entry], plan, &the_hub::testing::options(&server), &Cancel::new())?;
///
/// assert!(states[0].complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fetch_planned(
  store: &Store,
  entries: &[&ModelEntry],
  plan: Vec<ModelState>,
  options: &HubOptions,
  cancel: &Cancel,
) -> Result<Vec<ModelState>, HubError> {
  blocking_form(store, entries, Some(plan), options, cancel)
}

/// [`fetch`] awaited: the work runs as a task of the async runtime, and this future waits for it.
///
/// It returns as soon as `cancel` fires or the future is dropped (which cancels the task); files already published
/// stay, partial files stay to be resumed.
///
/// # Errors
///
/// As [`fetch`], but never [`IngestError::WrongThread`](the_ingest::IngestError::WrongThread).
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store};
///
/// let entry = the_hub::testing::entry();
/// let server = the_hub::testing::hub(the_hub::testing::files());
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let cancel = Cancel::new();
///
/// let work = the_hub::fetch_async(store, vec![entry], the_hub::testing::options(&server), cancel.clone());
/// let states = the_io::block_on(work, &cancel)??;
///
/// assert!(states[0].complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub async fn fetch_async(
  store: Store,
  entries: Vec<ModelEntry>,
  options: HubOptions,
  cancel: Cancel,
) -> Result<Vec<ModelState>, HubError> {
  the_io::spawned(&cancel, OnDrop::RunOn, TASK_PANICKED, HubError::from, move |child| {
    fetch_core(store, entries.into(), None, options, child)
  })
  .await
}

/// The blocking forms: owned clones handed to the core, which runs on the runtime while this thread waits.
fn blocking_form(
  store: &Store,
  entries: &[&ModelEntry],
  plan: Option<Vec<ModelState>>,
  options: &HubOptions,
  cancel: &Cancel,
) -> Result<Vec<ModelState>, HubError> {
  let entries: Arc<[ModelEntry]> = entries.iter().map(|entry| (*entry).clone()).collect();
  let work = fetch_core(store.clone(), entries, plan, options.clone(), cancel.clone());

  the_io::block_on(work, cancel).map_err(|error| HubError::from(error.instead(FETCH_ASYNC)))?
}

/// The one core of every form: the plan, the refusal of an unpinned file, one work list, each file published as it
/// is checked, and the states that result.
pub(crate) async fn fetch_core(
  store: Store,
  entries: Arc<[ModelEntry]>,
  plan: Option<Vec<ModelState>>,
  options: HubOptions,
  cancel: Cancel,
) -> Result<Vec<ModelState>, HubError> {
  cancel.check()?;

  let states = if let Some(plan) = plan {
    plan
  } else {
    let (store, entries) = (store.clone(), Arc::clone(&entries));

    the_io::blocking(Lane::Call, &cancel, move |_| status_many(&store, &entries)).await??
  };

  if states.len() != entries.len() {
    return Err(HubError::invalid(
      "fetch",
      format!("a plan of {} states for {} entries", states.len(), entries.len()),
    ));
  }

  let work = work_list(&entries, &states, &options)?;

  if work.is_empty() {
    return Ok(states);
  }

  let bytes: u64 = work.iter().map(|item| item.file.bytes).sum();
  let span = info_span!("hub_fetch", models = entries.len(), files = work.len());

  async move {
    info!(bytes, "downloading the missing files");

    let published = download(&store, work, &options, &cancel).await?;

    Ok(mark_present(states, &published))
  }
  .instrument(span)
  .await
}

/// Every missing file of every entry, in entry then registry order, each once.
///
/// # Errors
///
/// [`HubError::Unpinned`] for the first missing file with no SHA-256, and [`HubError::Store`] if a key cannot be made.
fn work_list(entries: &[ModelEntry], states: &[ModelState], options: &HubOptions) -> Result<Vec<Work>, HubError> {
  let missing = |state: &ModelState, file: &SourceFile| {
    state
      .files
      .iter()
      .any(|planned| planned.path == file.path && !planned.present)
  };

  // Refused before any request, for the first such file in entry then registry order.
  for (entry, state) in entries.iter().zip(states) {
    if let Some(file) = entry
      .source
      .files
      .iter()
      .find(|file| file.sha256.is_none() && missing(state, file))
    {
      return Err(HubError::Unpinned {
        name: entry.name.clone(),
        path: file.path.clone(),
      });
    }
  }

  let mut seen = BTreeSet::new();
  let mut work = Vec::new();

  for (entry, state) in entries.iter().zip(states) {
    let source = &entry.source;
    let (base, partial) = (options.base(&source.endpoint), partial_name(source));

    for file in source.files.iter().filter(|file| missing(state, file)) {
      let key = file_recipe(source, file)?.key();

      // Two entries naming one file would race one partial file: it is downloaded once.
      if !seen.insert(key) {
        continue;
      }

      work.push(Work {
        source: source.clone(),
        file: file.clone(),
        key,
        remote: RemoteFile {
          path: format!("{partial}/{}", file.path),
          url: resolve_url(base, &source.repo, &source.revision.to_string(), &file.path),
          bytes: Some(file.bytes),
          sha256: file.sha256.map(|sha256| sha256.to_string()),
        },
      });
    }
  }

  Ok(work)
}

/// Downloads `work` into the downloads area and publishes each file as it is checked; returns the keys published.
///
/// # Errors
///
/// The error of the lowest file of `work` that failed, to download or to publish; [`HubError::Cancelled`] if `cancel`
/// fires.
async fn download(store: &Store, work: Vec<Work>, options: &HubOptions, cancel: &Cancel) -> Result<Vec<Key>, HubError> {
  let downloads = {
    let store = store.clone();

    the_io::blocking(Lane::Call, cancel, move |_| store.local(Area::Downloads)).await??
  };

  let work: Arc<[Work]> = work.into();
  let remotes: Vec<RemoteFile> = work.iter().map(|item| item.remote.clone()).collect();

  // Sized to the list, so a send never finds it full: `done` runs on a runtime thread and only sends.
  let (sender, mut received) = mpsc::channel::<(usize, Obtained)>(work.len());

  let done = move |index: usize, obtained: &Obtained| {
    let _ = sender.try_send((index, obtained.clone()));
  };

  let mut fetching = std::pin::pin!(fetch_files_async(
    remotes,
    downloads.clone(),
    options.transport(),
    cancel.clone(),
    done,
  ));

  let mut publishes = JoinSet::new();
  let mut obtained = BTreeSet::new();

  let fetched = loop {
    tokio::select! {
      biased;
      Some((index, got)) = received.recv() => {
        obtained.insert(index);
        publishes.spawn(publish_one(store, &work, index, got, cancel).await);
      }
      fetched = &mut fetching => break fetched,
    }
  };

  // Every `done` ran before the fetch ended: what is still queued is published too.
  while let Ok((index, got)) = received.try_recv() {
    obtained.insert(index);
    publishes.spawn(publish_one(store, &work, index, got, cancel).await);
  }

  let mut outcomes: BTreeMap<usize, Result<(), HubError>> = BTreeMap::new();

  while let Some(joined) = publishes.join_next().await {
    let (index, outcome) = joined.map_err(|error| {
      HubError::from(the_io::IoError::Panicked {
        what: error.to_string(),
      })
    })?;

    outcomes.insert(index, outcome);
  }

  prune_partials(&downloads, &work, cancel).await;

  settle(&work, &downloads, fetched, &obtained, outcomes, cancel)
}

/// `states` with the file of each key in `published` marked present, in the same order.
fn mark_present(mut states: Vec<ModelState>, published: &[Key]) -> Vec<ModelState> {
  let published: BTreeSet<&Key> = published.iter().collect();

  for file in states.iter_mut().flat_map(|state| state.files.iter_mut()) {
    if file.key.as_ref().is_some_and(|key| published.contains(key)) {
      file.present = true;
    }
  }

  states
}

/// The publish of each checked file, the prune of emptied folders, and the settling of the outcome.
mod publish;

/// What the tests watch of each publish: the thread it runs on, how many started and ended, and a delay to hold it.
#[cfg(test)]
pub(crate) mod hook;
