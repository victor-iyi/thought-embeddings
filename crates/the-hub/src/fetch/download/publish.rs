//! What follows a fetch's downloads: each checked file published into its artifact on the call lane, the emptied
//! partial folders pruned, and the fetch's outcome settled from the files it finished.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use the_ingest::{IngestError, Obtained};
use the_store::io::{LONG_CALLS, Lane};
use the_store::{Cancel, Key, Store};
use tracing::info;

use super::Work;
use crate::HubError;
use crate::error::from_io;
use crate::fetch::publish;

/// The keys published, or the error of the lowest file of the work list that failed.
///
/// # Errors
///
/// [`HubError::Cancelled`] once `cancel` fired; else the lowest failure, the fetch's being placed at the lowest file
/// it did not obtain.
pub(super) fn settle(
  work: &[Work],
  downloads: &Path,
  fetched: Result<Vec<Obtained>, IngestError>,
  obtained: &BTreeSet<usize>,
  outcomes: BTreeMap<usize, Result<(), HubError>>,
  cancel: &Cancel,
) -> Result<Vec<Key>, HubError> {
  if cancel.is_cancelled() || fetched.as_ref().is_err_and(IngestError::is_cancelled) {
    return Err(HubError::Cancelled);
  }

  let fetch_failure = fetched.err().map(|error| {
    let index = (0..work.len())
      .find(|index| !obtained.contains(index))
      .unwrap_or(work.len());

    (index, HubError::from(error))
  });

  let mut published = Vec::with_capacity(outcomes.len());
  let mut publish_failure = None;

  for (index, outcome) in outcomes {
    match outcome {
      Ok(()) => published.push(work[index].key),
      Err(error) if publish_failure.is_none() => publish_failure = Some((index, error)),
      Err(_) => {}
    }
  }

  let failure = match (fetch_failure, publish_failure) {
    (Some(fetch), Some(publish)) => Some(if publish.0 < fetch.0 { publish } else { fetch }),
    (one, other) => one.or(other),
  };

  if let Some((index, error)) = failure {
    info!(
      published = published.len(),
      failed = %work.get(index).map_or_else(|| downloads.display().to_string(), |item| item.file.path.clone()),
      "the fetch stopped; the files it finished are kept"
    );

    return Err(error);
  }

  Ok(published)
}

/// Waits for a long-call permit on the runtime (no thread held while it waits), then gives the call lane the
/// publish of file `index`, which holds that permit to its end.
pub(super) async fn publish_one(
  store: &Store,
  work: &Arc<[Work]>,
  index: usize,
  got: Obtained,
  cancel: &Cancel,
) -> impl Future<Output = (usize, Result<(), HubError>)> + Send + 'static {
  let permit = LONG_CALLS.acquire().await;
  let (store, work) = (store.clone(), Arc::clone(work));

  let path = got.path.clone();

  let job = the_io::blocking(Lane::Call, cancel, move |_| {
    let _permit = permit;
    let item = &work[index];

    #[cfg(test)]
    let _watch = super::hook::Publishing::start();

    let published = publish(
      &store,
      &item.source,
      &item.file,
      got.path.clone(),
      false,
      Some(got.blake3),
    );

    // A file another process published first is still in the downloads area; it has no use now.
    let _ = fs::remove_file(&got.path);

    published.map(|(_, outcome)| info!(path = %item.file.path, ?outcome, "published"))
  });

  async move {
    let outcome = match job.await {
      Ok(outcome) => outcome,
      Err(error) => Err(from_io(error, &path)),
    };

    (index, outcome)
  }
}

/// Removes the emptied partial folders of `work`, off the runtime; a folder that still holds a file stays.
pub(super) async fn prune_partials(downloads: &Path, work: &[Work], cancel: &Cancel) {
  let folders: BTreeSet<PathBuf> = work
    .iter()
    .filter_map(|item| item.remote.path.split('/').next())
    .map(|name| downloads.join(name))
    .collect();

  // Nothing depends on it: a folder left behind is pruned by the next fetch, or aged out of the downloads area.
  let _ = the_io::blocking(Lane::Call, cancel, move |_| {
    for folder in &folders {
      prune(folder);
    }
  })
  .await;
}

/// Removes the empty folders under `dir`, `dir` itself last; folders with files stay.
fn prune(dir: &Path) {
  let Ok(listing) = fs::read_dir(dir) else {
    return;
  };

  for item in listing.flatten() {
    if item.file_type().is_ok_and(|kind| kind.is_dir()) {
      prune(&item.path());
    }
  }

  // Fails while anything is left in it, which is what is wanted.
  let _ = fs::remove_dir(dir);
}
