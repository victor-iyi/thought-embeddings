//! Lists an OSF project's storage: every file the adapter places, page by page, from the folders it descends into.

use std::collections::HashSet;

use rayon::prelude::*;
use the_adapter::{Adapter, IngestError, RemoteFile};
use the_store::Cancel;

use super::fetch_error;
use super::retry::{Failure, Retry};

/// The root of the OSF API, under which every project's storage is listed.
pub(super) const OSF_API: &str = "https://api.osf.io/v2";

// A listing whose `next` link or folder links loop back is caught by the visited set; this bounds a host that hands out
// fresh links for ever. It is a bound, not a measurement: far above the pages any dataset's listing should need.
/// Listing pages one fetch reads at most before it gives up on the listing.
pub(super) const MAX_PAGES: usize = 10_000;

/// The listing URL of OSF project `project`'s storage under the API root `api`.
pub(super) fn osf_listing(api: &str, project: &str) -> String {
  format!("{api}/nodes/{project}/files/osfstorage/")
}

// A page names the pages that follow it: the next page of its own listing and the listing of each folder on it. The
// pages known at one time (a wave) do not depend on each other, so they are asked for side by side, and their
// answers are read in the wave's order. The files found, and the page an error names, are then the same whatever
// order the answers arrive in.
/// Every file of an OSF storage listing the adapter places, listing only the folders it descends into.
///
/// Each page is a JSON:API document. `data` holds the entries (`attributes.kind` is `file` or `folder`). A folder's
/// listing is at `relationships.files.links.related.href`, and the next page of the same listing at `links.next`.
/// Pages that do not depend on each other (the listings of sibling folders) are read at once, as many as the rayon
/// pool this runs on has threads.
///
/// # Arguments
///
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
pub(super) fn list_osf(
  agent: &ureq::Agent,
  adapter: &dyn Adapter,
  start: &str,
  retry: &Retry,
  cancel: &Cancel,
  max_pages: usize,
) -> Result<Vec<RemoteFile>, IngestError> {
  let mut files = Vec::new();
  let mut pages = vec![start.to_owned()];
  let mut listed = HashSet::new();

  while !pages.is_empty() {
    cancel.check()?;

    let mut wave = Vec::with_capacity(pages.len());

    for url in pages.drain(..) {
      if listed.contains(&url) {
        continue;
      }

      if listed.len() == max_pages {
        return Err(fetch_error(&url, &format!("the listing runs past {max_pages} pages")));
      }

      listed.insert(url.clone());
      wave.push(url);
    }

    let texts: Vec<Result<String, IngestError>> = wave
      .par_iter()
      .map(|url| {
        cancel.check()?;
        retry.run(cancel, url, |_| listing_page(agent, url))
      })
      .collect();

    for (url, text) in wave.iter().zip(texts) {
      read_page(adapter, url, &text?, &mut pages, &mut files)?;
    }
  }

  Ok(files)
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

/// One attempt at one page of a listing, as text.
///
/// # Errors
///
/// A [`Failure`] holding an [`IngestError::Fetch`]; transient as [`Failure::request`] and [`Failure::status`]
/// decide, or when the body breaks off.
fn listing_page(agent: &ureq::Agent, url: &str) -> Result<String, Failure> {
  let reply = agent
    .get(url)
    .config()
    .http_status_as_error(false)
    .build()
    .call()
    .map_err(|error| Failure::request(url, &error))?;

  if let Some(refused) = Failure::status(url, &reply) {
    return Err(refused);
  }

  reply
    .into_body()
    .read_to_string()
    .map_err(|error| Failure::request(url, &error))
}
