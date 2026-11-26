//! Lists an OSF project's storage: every file the adapter places, page by page, from the folders it descends into.
//!
//! The pages are read in rounds of up to [`ROUND`]. A round is fetched on the runtime ([`step`]); the adapter, which
//! never enters a future, reads its answers on the caller's thread ([`Frontier::read`]) and names the next pages.
//!
//! No page is asked for when the pinned source index already names every file present at its size ([`covered`]),
//! unless the fetch asks to refresh.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};

use the_adapter::{Adapter, IngestError, Remote, RemoteFile};
use the_store::io::Lane;
use the_store::{Cancel, Store};
use tokio::task::JoinHandle;
use tracing::{debug, info};

use super::retry::{Failure, Retry};
use super::run::agent;
use super::{Settings, TARGET, fetch_error};
use crate::index::pinned_source;
use crate::jobs::{Options, STREAM_BYTES};
use crate::net::{Client, from_io, without_query};

// The build's memory budget counts a download's buffers; the two figures must stay one.
const _: () = assert!(STREAM_BYTES == (super::stream::BUFFERS * super::hashes::CHUNK) as u64);

/// The root of the OSF API, under which every project's storage is listed.
pub(super) const OSF_API: &str = "https://api.osf.io/v2";

// A listing whose `next` link or folder links loop back is caught by the visited set; this bounds a host that hands out
// fresh links for ever. It is a bound, not a measurement: far above the pages any dataset's listing should need.
/// Listing pages one fetch reads at most before it gives up on the listing.
pub(super) const MAX_PAGES: usize = 10_000;

/// Listing pages asked for at once: as many as downloads.
pub(super) const ROUND: usize = super::MAX_DOWNLOADS;

/// The largest listing page read: far above any page OSF serves, so a host cannot fill memory.
const PAGE_CAP: u64 = 64 << 20;

/// The listing URL of OSF project `project`'s storage under the API root `api`.
pub(super) fn osf_listing(api: &str, project: &str) -> String {
  format!("{api}/nodes/{project}/files/osfstorage/")
}

/// A listing under way: the pages still to read, in the order they were found, the pages read, and the files found.
pub(super) struct Frontier {
  /// Pages found and not yet read, oldest first.
  pending: VecDeque<String>,
  /// Every page read or being read.
  listed: HashSet<String>,
  /// The files the adapter places, in the order their pages were read.
  files: Vec<RemoteFile>,
  /// Pages read at most.
  max_pages: usize,
}

impl Frontier {
  /// A listing that starts at `start` and reads at most `max_pages` pages.
  pub(super) fn new(start: &str, max_pages: usize) -> Self {
    Self {
      pending: VecDeque::from([start.to_owned()]),
      listed: HashSet::new(),
      files: Vec::new(),
      max_pages,
    }
  }

  /// The next round: up to [`ROUND`] unread pages, in the order they were found; empty once the listing is done.
  ///
  /// A page already read is skipped, so a listing that loops back ends.
  ///
  /// # Errors
  ///
  /// [`IngestError::Fetch`] naming the first page past `max_pages`.
  pub(super) fn round(&mut self) -> Result<Vec<String>, IngestError> {
    let mut round = Vec::new();

    while round.len() < ROUND
      && let Some(url) = self.pending.pop_front()
    {
      if self.listed.contains(&url) {
        continue;
      }

      if self.listed.len() == self.max_pages {
        return Err(fetch_error(
          &url,
          &format!("the listing runs past {} pages", self.max_pages),
        ));
      }

      self.listed.insert(url.clone());
      round.push(url);
    }

    Ok(round)
  }

  /// Reads the answers `texts` to the pages of `round`, in round order, into the files and the pages to read next.
  ///
  /// # Errors
  ///
  /// The first error in round order: a page that could not be fetched, or one [`read_page`] refuses.
  pub(super) fn read(
    &mut self,
    adapter: &dyn Adapter,
    round: &[String],
    texts: Vec<Result<String, IngestError>>,
  ) -> Result<(), IngestError> {
    for (url, text) in round.iter().zip(texts) {
      let mut found = Vec::new();

      read_page(adapter, url, &text?, &mut found, &mut self.files)?;
      self.pending.extend(found);
    }

    Ok(())
  }

  /// The files found.
  pub(super) fn into_files(self) -> Vec<RemoteFile> {
    self.files
  }
}

/// A task of the runtime, aborted when this is dropped.
struct Aborting(JoinHandle<Result<String, IngestError>>);

impl Drop for Aborting {
  fn drop(&mut self) {
    self.0.abort();
  }
}

// The pages of a round do not depend on each other, so they are asked for side by side, one network permit each; the
// answers come back in the round's order, so the files found and the page an error names are the same whatever order
// they arrive in.
/// Fetches the pages of `round` on `client`, each retried as `retry` says; their texts in round order.
///
/// It owns what it uses, so it can be handed to the runtime whole.
pub(super) async fn step(
  round: Vec<String>,
  client: Client,
  retry: Retry,
  cancel: Cancel,
) -> Vec<Result<String, IngestError>> {
  let runtime = match the_io::try_runtime() {
    Ok(runtime) => runtime,
    Err(error) => {
      let error = from_io(error, without_query(round.first().map_or("", String::as_str)).as_ref());

      return round.iter().map(|url| Err(fetch_error(url, &error))).collect();
    }
  };

  let tasks: Vec<Aborting> = round
    .into_iter()
    .map(|url| {
      let (client, cancel) = (client.clone(), cancel.clone());

      Aborting(runtime.spawn(async move {
        retry
          .run(&cancel, without_query(&url), |_| listing_page(&client, &url, &cancel))
          .await
      }))
    })
    .collect();

  let mut texts = Vec::with_capacity(tasks.len());

  for mut task in tasks {
    texts.push(match (&mut task.0).await {
      Ok(text) => text,
      Err(_) => Err(IngestError::Cancelled),
    });
  }

  texts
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

    let work = step(round.clone(), client.clone(), *retry, cancel.clone());

    let texts = the_io::block_on(work, cancel)
      .map_err(|error| from_io(error.instead("the_ingest::fetch_async"), without_query(start).as_ref()))?;

    frontier.read(adapter, &round, texts)?;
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

    let texts = step(round.clone(), client.clone(), *retry, cancel.clone()).await;

    frontier.read(adapter, &round, texts)?;
  }
}

/// Reads one listing page into `files` and `pages`.
///
/// The files the adapter places go to `files`. The pages this one leads to (its next page, the listing of each
/// folder the adapter descends into) go to `pages`.
///
/// # Errors
///
/// [`IngestError::Fetch`] naming `url` if the page is not JSON, has no `data` array, or names a wanted file with no
/// download link or a wanted folder with no listing link.
fn read_page(
  adapter: &dyn Adapter,
  url: &str,
  text: &str,
  pages: &mut Vec<String>,
  files: &mut Vec<RemoteFile>,
) -> Result<(), IngestError> {
  let page: serde_json::Value = serde_json::from_str(text).map_err(|error| fetch_error(url, &error))?;

  let Some(entries) = page.get("data").and_then(serde_json::Value::as_array) else {
    return Err(fetch_error(url, &"the listing has no `data` array"));
  };

  if let Some(next) = page.pointer("/links/next").and_then(serde_json::Value::as_str) {
    pages.push(next.to_owned());
  }

  for entry in entries {
    let attributes = &entry["attributes"];
    let path = attributes["materialized_path"].as_str().unwrap_or_default();

    match attributes["kind"].as_str() {
      Some("folder") if adapter.descend(path) => {
        let Some(link) = entry
          .pointer("/relationships/files/links/related/href")
          .and_then(serde_json::Value::as_str)
        else {
          return Err(fetch_error(url, &format!("folder {path} has no listing link")));
        };

        pages.push(link.to_owned());
      }
      Some("file") => {
        let Some(local) = adapter.place(path) else { continue };

        let Some(download) = entry.pointer("/links/download").and_then(serde_json::Value::as_str) else {
          return Err(fetch_error(url, &format!("{path} has no download link")));
        };

        files.push(RemoteFile {
          path: local,
          url: download.to_owned(),
          bytes: attributes["size"].as_u64(),
          sha256: attributes
            .pointer("/extra/hashes/sha256")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        });
      }
      _ => {}
    }
  }

  Ok(())
}

/// One attempt at one page of a listing, as text: one exchange, one network permit.
///
/// # Errors
///
/// A [`Failure`] holding an [`IngestError::Fetch`]; transient as [`Failure::request`] and [`Failure::status`]
/// decide, or when the body breaks off; permanent once `cancel` fires or for a page larger than [`PAGE_CAP`].
async fn listing_page(client: &Client, url: &str, cancel: &Cancel) -> Result<String, Failure> {
  let mut exchange = client.send(url, &[], cancel).await?;

  if let Some(refused) = exchange.refusal(url) {
    return Err(refused);
  }

  let mut body = Vec::new();

  while let Some(chunk) = exchange.chunk(url, client.retry().stall, cancel).await? {
    body.extend_from_slice(&chunk);

    if body.len() as u64 > PAGE_CAP {
      return Err(Failure::permanent(fetch_error(
        url,
        &format!("the page is larger than {PAGE_CAP} bytes"),
      )));
    }
  }

  String::from_utf8(body).map_err(|error| Failure::permanent(fetch_error(url, &error)))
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

// The fetch's own check finds each such file present, so the empty URL is never read. A file that vanishes between
// this look and that one fails with a fetch error naming no URL; `refresh` lists again.
/// The files of `dataset`'s pinned source index, when it names at least one and every one is a file under `root` at
/// the size it records; else `None`, and the project is listed.
///
/// Each comes back with an empty URL, its size and no checksum. An index that is missing, lost or unreadable, and a
/// file that is missing or of another size, all give `None`.
pub(super) fn covered(store: &Store, dataset: &str, root: &Path) -> Option<Vec<RemoteFile>> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "the pinned index is read off the async runtime"
  );

  let index = match pinned_source(store, dataset) {
    Ok(Some((_, index))) => index,
    Ok(None) => return None,
    Err(error) => {
      debug!(target: TARGET, dataset, %error, "the pinned source index cannot be read; the project is listed");

      return None;
    }
  };

  let mut files: Vec<RemoteFile> = Vec::new();
  let mut seen: HashSet<&str> = HashSet::new();

  // Sequential: one stat per file, a few hundred at most, and the answer is needed before anything else starts.
  for record in index.units.iter().flat_map(|unit| &unit.sources) {
    if !seen.insert(record.path.as_str()) {
      continue;
    }

    let path: PathBuf = root.join(&record.path);
    let present = std::fs::metadata(&path).is_ok_and(|meta| meta.is_file() && meta.len() == record.bytes);

    if !present {
      debug!(target: TARGET, dataset, file = %record.path, "a file of the pinned source index is missing or resized; the project is listed");

      return None;
    }

    files.push(RemoteFile {
      path: record.path.clone(),
      url: String::new(),
      bytes: Some(record.bytes),
      sha256: None,
    });
  }

  if files.is_empty() {
    return None;
  }

  info!(target: TARGET, dataset, files = files.len(), "every file of the pinned source index is in place; the project is not listed");

  Some(files)
}

#[cfg(test)]
mod tests;
