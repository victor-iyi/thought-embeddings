//! One round of listing pages, fetched side by side on the runtime, each page one exchange under one network permit.
//!
//! # Examples
//!
//! Shown in use by [`step`], through the test `a_listing_round_has_at_most_six_pages_in_flight` in
//! `fetch/tests/listing.rs`.

use the_adapter::IngestError;
use the_io::{OnDrop, Task};
use the_store::Cancel;

use crate::fetch::fetch_error;
use crate::fetch::retry::{Failure, Retry};
use crate::net::{Client, from_io, without_query};

/// The largest listing page read: far above any page OSF serves, so a host cannot fill memory.
const PAGE_CAP: u64 = 64 << 20;

/// A page read: its URL, handed back so the round need not be copied, and its text.
///
/// # Examples
///
/// Shown in use by [`step`], which returns one per URL of its round.
pub(super) type Page = Result<(String, String), IngestError>;

// The pages of a round do not depend on each other, so they are asked for side by side, one network permit each; the
// answers come back in the round's order, so the files found and the page an error names are the same whatever order
// they arrive in.
/// Fetches the pages of `round` on `client`, each retried as `retry` says; each URL with its text, in round order.
///
/// It owns what it uses, so it can be handed to the runtime whole. Dropping it aborts the round's tasks.
///
/// # Examples
///
/// Shown in use by the test `the_listings_of_sibling_folders_are_read_side_by_side_and_their_files_come_out_the_same`
/// in `fetch/tests/listing.rs`.
pub(super) async fn step(round: Vec<String>, client: Client, retry: Retry, cancel: Cancel) -> Vec<Page> {
  let runtime = match the_io::try_runtime() {
    Ok(runtime) => runtime,
    Err(error) => {
      let error = from_io(error, without_query(round.first().map_or("", String::as_str)).as_ref());

      return round.iter().map(|url| Err(fetch_error(url, &error))).collect();
    }
  };

  let tasks: Vec<Task<Page>> = round
    .into_iter()
    .map(|url| {
      let (client, cancel) = (client.clone(), cancel.clone());

      let page = runtime.spawn(async move {
        let text = retry
          .run(&cancel, without_query(&url), |_| listing_page(&client, &url, &cancel))
          .await?;

        Ok((url, text))
      });

      Task::new(page, OnDrop::Abort)
    })
    .collect();

  let mut pages = Vec::with_capacity(tasks.len());

  for task in tasks {
    pages.push(task.await.unwrap_or(Err(IngestError::Cancelled)));
  }

  pages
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
