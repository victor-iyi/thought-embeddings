//! Lists an OSF project's storage: every file the adapter places, page by page, from the folders it descends into.
//!
//! The pages are read in rounds of up to [`ROUND`]. A round is fetched on the runtime ([`step`]); the adapter, which
//! never enters a future, reads its answers on the caller's thread ([`Frontier::read`]) and names the next pages.
//!
//! No page is asked for when the pinned source index already names every file present at its size ([`covered`]),
//! unless the fetch asks to refresh.

mod frontier;
mod page;
mod pinned;

use std::path::Path;

use the_adapter::{Adapter, IngestError, Remote, RemoteFile};
use the_store::io::Lane;
use the_store::{Cancel, Store};

use super::Settings;
use super::retry::Retry;
use super::run::agent;
use crate::jobs::{Options, STREAM_BYTES};
use crate::net::{Client, from_io, without_query};
use frontier::Frontier;
use page::step;
use pinned::covered;

// The build's memory budget counts a download's buffers; the two figures must stay one.
const _: () = assert!(STREAM_BYTES == (super::stream::BUFFERS * super::hashes::CHUNK) as u64);

/// The root of the OSF API, under which every project's storage is listed.
pub(super) const OSF_API: &str = "https://api.osf.io/v2";

// A listing whose `next` link or folder links loop back is caught by the visited set; this bounds a host that hands out
// fresh links for ever. It is a bound, not a measurement: far above the pages any dataset's listing should need.
/// Listing pages one fetch reads at most before it gives up on the listing.
pub(super) const MAX_PAGES: usize = 10_000;

/// Listing pages asked for at once: as many as downloads.
const ROUND: usize = super::MAX_DOWNLOADS;

/// The listing URL of OSF project `project`'s storage under the API root `api`.
pub(super) fn osf_listing(api: &str, project: &str) -> String {
  format!("{api}/nodes/{project}/files/osfstorage/")
}

/// Every file of an OSF storage listing the adapter places, listing only the folders it descends into; the blocking
/// driver.
///
/// Each page is a JSON:API document. `data` holds the entries (`attributes.kind` is `file` or `folder`). A folder's
/// listing is at `relationships.files.links.related.href`, and the next page of the same listing at `links.next`.
/// Each round of pages is fetched on the runtime while this thread waits; the adapter reads the answers here, between
/// rounds.
///
/// # Arguments
///
/// * `client` - the HTTP client; its retry policy is not used, `retry` is.
/// * `adapter` - decides which folders to list ([`Adapter::descend`]) and where each file goes ([`Adapter::place`]).
/// * `start` - the URL of the storage's root listing.
/// * `max_pages` - pages read at most ([`MAX_PAGES`] in a fetch).
///
/// # Errors
///
/// - [`IngestError::Fetch`] if a page cannot be read, is not JSON, has no `data` array, names a wanted file with no
///   download link or a wanted folder with no listing link, or the listing runs past `max_pages` pages. A link to a
///   page already read is skipped, so a listing that loops back ends.
/// - [`IngestError::Cancelled`] if `cancel` fires.
/// - [`IngestError::WrongThread`] on a thread of the runtime or of a rayon pool.
pub(super) fn list_osf(
  client: &Client,
  adapter: &dyn Adapter,
  start: &str,
  retry: &Retry,
  cancel: &Cancel,
  max_pages: usize,
) -> Result<Vec<RemoteFile>, IngestError> {
  let mut frontier = Frontier::new(start, max_pages);

  loop {
    cancel.check()?;

    let round = frontier.round()?;

    if round.is_empty() {
      return Ok(frontier.into_files());
    }

    let work = step(round, client.clone(), *retry, cancel.clone());

    let pages = the_io::block_on(work, cancel)
      .map_err(|error| from_io(error.instead("the_ingest::fetch_async"), without_query(start).as_ref()))?;

    frontier.read(adapter, pages)?;
  }
}

/// [`list_osf`], awaited: the adapter reads each round's answers between awaits.
///
/// # Errors
///
/// As [`list_osf`], but never [`IngestError::WrongThread`].
pub(super) async fn list_async(
  client: &Client,
  adapter: &dyn Adapter,
  start: &str,
  retry: &Retry,
  cancel: &Cancel,
  max_pages: usize,
) -> Result<Vec<RemoteFile>, IngestError> {
  let mut frontier = Frontier::new(start, max_pages);

  loop {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    let round = frontier.round()?;

    if round.is_empty() {
      return Ok(frontier.into_files());
    }

    let pages = step(round, client.clone(), *retry, cancel.clone()).await;

    frontier.read(adapter, pages)?;
  }
}

/// The files to fetch for `adapter`, read on this thread: its fixed list, or its OSF project's listing, a round of
/// pages at a time, unless the pinned source index covers every file ([`covered`]) and `options.refresh` is off.
///
/// # Errors
///
/// [`IngestError::NoRemote`] if the adapter names no remote source, [`IngestError::Cancelled`] if `options.cancel`
/// fires, and every error of [`list_osf`].
pub(crate) fn listed_blocking(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  settings: &Settings,
) -> Result<Vec<RemoteFile>, IngestError> {
  let Some(remote) = adapter.remote() else {
    return Err(IngestError::NoRemote(adapter.id().to_string()));
  };

  options.cancel.check()?;

  match remote {
    Remote::Osf { project } => {
      if !options.refresh
        && let Some(files) = covered(store, adapter.id(), root)
      {
        return Ok(files);
      }

      list_osf(
        &agent(settings.retry.stall),
        adapter,
        &osf_listing(&settings.osf_api, project),
        &settings.retry,
        &options.cancel,
        MAX_PAGES,
      )
    }
    Remote::Files(files) => Ok(files),
  }
}

/// [`listed_blocking`], awaited: the check of the pinned index runs on a call-lane thread, the pages on the runtime.
///
/// # Errors
///
/// As [`listed_blocking`].
pub(super) async fn listed_async(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  settings: &Settings,
) -> Result<Vec<RemoteFile>, IngestError> {
  let Some(remote) = adapter.remote() else {
    return Err(IngestError::NoRemote(adapter.id().to_string()));
  };

  if options.cancel.is_cancelled() {
    return Err(IngestError::Cancelled);
  }

  match remote {
    Remote::Osf { project } => {
      if !options.refresh {
        // It reads the store and stats files, so it runs off the runtime, over owned values.
        let (owned, dataset, folder) = (store.clone(), adapter.id(), root.to_path_buf());

        let found = the_io::blocking(Lane::Call, &options.cancel, move |_| covered(&owned, dataset, &folder))
          .await
          .map_err(|error| from_io(error, root))?;

        if let Some(files) = found {
          return Ok(files);
        }
      }

      list_async(
        &agent(settings.retry.stall),
        adapter,
        &osf_listing(&settings.osf_api, project),
        &settings.retry,
        &options.cancel,
        MAX_PAGES,
      )
      .await
    }
    Remote::Files(files) => Ok(files),
  }
}

#[cfg(test)]
mod tests;
