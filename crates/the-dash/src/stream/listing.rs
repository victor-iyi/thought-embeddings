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
  /// Each run's row as it was last sent, and its JSON: a row that did not change is not written again.
  rows: HashMap<Key, (Row, Arc<str>)>,
  /// The whole run list as it was last kept for a stream that opens, and the runs it lists in order: it is written
  /// again only when a row changed or the order did.
  whole: Option<(Vec<Key>, Arc<str>)>,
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
      whole: None,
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

  let at = Instant::now();
  listing.scanner.next(&shared.store, at)?;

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

  // A row that serialises to what was sent keeps the JSON sent: only a row that changed is written.
  let rows: Vec<Arc<str>> = built
    .iter()
    .map(|row| match listing.rows.get(&row.key) {
      Some((sent, text)) if unchanged(sent, row) => Ok(Arc::clone(text)),
      _ => serde_json::to_string(row).map(Arc::from),
    })
    .collect::<Result<_, _>>()
    .map_err(the_runs::RunsError::Encode)?;

  let changed: Vec<&str> = summaries
    .iter()
    .zip(&rows)
    .filter(|(summary, row)| listing.rows.get(&summary.key).map(|(_, text)| text) != Some(*row))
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

  let order: Vec<Key> = summaries.iter().map(|summary| summary.key).collect();
  let whole = match listing.whole.take() {
    Some((before, whole)) if changed.is_empty() && removed.is_empty() && before == order => whole,
    _ => {
      let whole: Vec<&str> = rows.iter().map(|row| &**row).collect();

      Arc::from(format!(r#"{{"changed":[{}],"removed":[]}}"#, whole.join(",")))
    }
  };
  shared.hub.keep_latest(Arc::clone(&whole), Arc::clone(&now));
  listing.whole = Some((order, whole));

  listing.rows = summaries
    .iter()
    .zip(built)
    .zip(&rows)
    .map(|((summary, row), text)| (summary.key, (row, Arc::clone(text))))
    .collect();
  listing.now = Arc::clone(&now);

  shared.hub.publish(Arc::new(Scanned {
    listed,
    summaries,
    rows,
    head,
    now,
    scan: listing.scans,
    at,
  }));
  listing.scans += 1;

  Ok(())
}

/// Whether `row` serialises to the same JSON as `sent`, the row last sent for its run: equal, and equal to the bit in
/// its two floats, where `0.0 == -0.0` would hide a change of bytes (and NaN equals nothing, so it is written again).
/// Shown by the `#[cfg(test)]` test `an_unchanged_row_keeps_the_json_sent_and_a_changed_one_is_written_again`.
fn unchanged(sent: &Row, row: &Row) -> bool {
  let bits = |value: Option<f64>| value.map(f64::to_bits);

  sent == row && bits(sent.rate) == bits(row.rate) && bits(sent.eta_s) == bits(row.eta_s)
}

#[cfg(test)]
mod tests {
  use the_runs::testing::{self, Synthetic};
  use the_store::Store;

  use super::unchanged;
  use crate::api::Row;

  #[test]
  fn an_unchanged_row_keeps_the_json_sent_and_a_changed_one_is_written_again() -> Result<(), Box<dyn std::error::Error>>
  {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let _ = testing::run(&store, &Synthetic::default())?;
    let summary = the_runs::list(&store)?.into_iter().next().ok_or("a run")?;

    let sent = Row::of(&store, summary.clone())?;
    let same = Row::of(&store, summary)?;
    assert!(unchanged(&sent, &same));
    assert_eq!(
      serde_json::to_string(&sent)?,
      serde_json::to_string(&same)?,
      "and so its JSON"
    );

    let mut further = same.clone();
    further.done += 1;
    assert!(!unchanged(&sent, &further), "a field moved");

    // Equal as numbers, not as bytes.
    let (mut zero, mut negative) = (same.clone(), same);
    zero.rate = Some(0.0);
    negative.rate = Some(-0.0);
    assert!(
      !unchanged(&zero, &negative),
      "{} and {}",
      serde_json::to_string(&zero)?,
      serde_json::to_string(&negative)?
    );

    let mut nan = zero.clone();
    nan.eta_s = Some(f64::NAN);
    assert!(!unchanged(&nan, &nan.clone()), "NaN is written again");

    Ok(())
  }
}
