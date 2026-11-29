//! A listing under way: the pages still to read and the files found, and how one page is read into them.
//!
//! # Examples
//!
//! Shown in use by [`Frontier::read`], through the test
//! `an_osf_listing_follows_every_page_and_lists_only_the_folders_the_adapter_descends_into` in `fetch/tests/listing.rs`.

use std::collections::{HashSet, VecDeque};

use the_adapter::{Adapter, IngestError, RemoteFile};

use super::ROUND;
use super::page::Page;
use crate::fetch::fetch_error;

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

  /// Reads a round's `pages`, in round order, into the files and the pages to read next.
  ///
  /// # Errors
  ///
  /// The first error in round order: a page that could not be fetched, or one [`read_page`] refuses.
  ///
  /// # Examples
  ///
  /// Shown in use by the test `a_listing_that_is_not_json_has_no_data_or_lacks_a_wanted_link_is_an_error_naming_the_page`
  /// in `fetch/tests/listing.rs`, which reads the error of the first bad page.
  pub(super) fn read(&mut self, adapter: &dyn Adapter, pages: Vec<Page>) -> Result<(), IngestError> {
    for page in pages {
      let (url, text) = page?;
      let mut found = Vec::new();

      read_page(adapter, &url, &text, &mut found, &mut self.files)?;
      self.pending.extend(found);
    }

    Ok(())
  }

  /// The files found.
  pub(super) fn into_files(self) -> Vec<RemoteFile> {
    self.files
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
