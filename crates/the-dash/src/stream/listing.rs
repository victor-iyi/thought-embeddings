//! What the scan thread keeps of the run list from one scan to the next, and the one scan that sends what changed as
//! `runs` and `now` messages and publishes what it saw.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use the_runs::list::RunSummary;
use the_store::Key;

use super::Message;
use super::hub::Scanned;
use super::scan::Scanner;
use crate::api::{Row, now_message, settle};
use crate::error::DashError;
use crate::http::Shared;

/// What the scan thread keeps from one scan to the next.
#[derive(Debug)]
pub(super) struct Listing {
  /// The run list, re-summarised where it changed.
  scanner: Scanner,
  /// Each run's row as it was last sent.
  rows: HashMap<Key, Arc<str>>,
  /// The `now` data as it was last sent.
  now: Arc<str>,
  /// The scans so far.
  scans: u64,
}

impl Listing {
  /// Nothing scanned yet.
  pub(super) fn new() -> Self {
    Self {
      scanner: Scanner::new(),
      rows: HashMap::new(),
      now: Arc::from(""),
      scans: 0,
    }
  }
}

/// Scans the run list once, sends what changed as `runs` and `now` messages, and publishes what it saw.
///
/// # Errors
///
/// The errors of the scan and of reading a plan or a pin.
pub(super) fn scan_and_send(shared: &Shared, listing: &mut Listing) -> Result<(), DashError> {
  #[cfg(test)]
  super::counts::scanned_on(shared.store.root(), std::thread::current().name());

  listing.scanner.next(&shared.store, Instant::now())?;

  let listed = listing.scanner.summaries();
  let mut summaries = listed.clone();
  settle(shared, &mut summaries);

  // Each run's row is built once, for its own message and for the `now` data.
  let built: Vec<Row> = summaries
    .iter()
    .map(|summary| Row::of(&shared.store, summary.clone()))
    .collect::<Result<_, DashError>>()?;
  let index: HashMap<Key, usize> = summaries
    .iter()
    .enumerate()
    .map(|(at, summary)| (summary.key, at))
    .collect();
  let row_of = |summary: &RunSummary| {
    index
      .get(&summary.key)
      .and_then(|at| built.get(*at))
      .cloned()
      .map_or_else(|| Row::of(&shared.store, summary.clone()), Ok)
  };
  let head = now_message(
    &shared.store,
    &mut crate::locked(&shared.plans),
    &summaries,
    shared.disk.as_ref(),
    Some(&shared.claims),
    row_of,
  )?;
  let now: Arc<str> = Arc::from(serde_json::to_string(&head).map_err(the_runs::RunsError::Encode)?);

  let rows: Vec<Arc<str>> = built
    .iter()
    .map(|row| serde_json::to_string(row).map(Arc::from))
    .collect::<Result<_, _>>()
    .map_err(the_runs::RunsError::Encode)?;

  let changed: Vec<&str> = summaries
    .iter()
    .zip(&rows)
    .filter(|(summary, row)| listing.rows.get(&summary.key) != Some(*row))
    .map(|(_, row)| &**row)
    .collect();
  let mut gone: Vec<&Key> = listing.rows.keys().filter(|key| !index.contains_key(*key)).collect();
  gone.sort();
  let removed: Vec<String> = gone.iter().map(|key| format!("\"{key}\"")).collect();

  let mut messages = Vec::with_capacity(2);

  if !changed.is_empty() || !removed.is_empty() {
    let message = format!(
      r#"{{"changed":[{}],"removed":[{}]}}"#,
      changed.join(","),
      removed.join(",")
    );
    messages.push(Message::Runs(Arc::from(message)));
  }

  if now != listing.now {
    messages.push(Message::Now(Arc::clone(&now)));
  }

  shared.hub.send_batch(None, &messages);

  let whole: Vec<&str> = rows.iter().map(|row| &**row).collect();
  shared.hub.keep_latest(
    Arc::from(format!(r#"{{"changed":[{}],"removed":[]}}"#, whole.join(","))),
    Arc::clone(&now),
  );

  listing.rows = summaries
    .iter()
    .zip(&rows)
    .map(|(summary, row)| (summary.key, Arc::clone(row)))
    .collect();
  listing.now = Arc::clone(&now);

  shared.hub.publish(Arc::new(Scanned {
    listed,
    summaries,
    rows,
    head,
    now,
    scan: listing.scans,
  }));
  listing.scans += 1;

  Ok(())
}
