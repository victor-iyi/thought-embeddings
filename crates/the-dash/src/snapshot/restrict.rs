//! The cuts a snapshot makes of the API's answers: the lists reduced to the selected runs, each item kept as the bytes
//! the API wrote, and the keys an answer names.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::Value;
use serde_json::value::RawValue;

use super::SnapshotError;
use crate::api::JUST_FINISHED;

/// An answer's fields, each as the API wrote it.
type Fields = BTreeMap<String, Box<RawValue>>;

/// `raw`'s fields; an answer that is not an object has none.
fn fields(raw: &RawValue) -> Fields {
  serde_json::from_str(raw.get()).unwrap_or_default()
}

/// The items of the list `name` of `fields`, each as written; none when it is not a list.
fn items(fields: &Fields, name: &str) -> Vec<Box<RawValue>> {
  fields
    .get(name)
    .and_then(|list| serde_json::from_str(list.get()).ok())
    .unwrap_or_default()
}

/// The text of the field `name` of the object `item`, when it is a string.
fn text_of(item: &RawValue, name: &str) -> Option<String> {
  fields(item)
    .get(name)
    .and_then(|value| serde_json::from_str(value.get()).ok())
}

/// The items of the list `name` whose field `by` is one of `kept`.
fn kept_items(fields: &Fields, name: &str, by: &str, kept: &[String]) -> Vec<Box<RawValue>> {
  items(fields, name)
    .into_iter()
    .filter(|item| text_of(item, by).is_some_and(|value| kept.contains(&value)))
    .collect()
}

/// `value` written as JSON.
///
/// # Errors
///
/// [`SnapshotError::Json`] when it does not serialise.
pub(super) fn raw(value: &impl Serialize) -> Result<Box<RawValue>, SnapshotError> {
  serde_json::value::to_raw_value(value).map_err(SnapshotError::Json)
}

/// The rows of `all` (a `runs` answer) whose key is one of `keys`, in the order of `keys`, each as written.
pub(super) fn rows_of(all: &RawValue, keys: &[String]) -> Vec<Box<RawValue>> {
  let mut by_key: BTreeMap<String, Box<RawValue>> = items(&fields(all), "runs")
    .into_iter()
    .filter_map(|row| Some((text_of(&row, "key")?, row)))
    .collect();

  keys.iter().filter_map(|key| by_key.remove(key)).collect()
}

/// The newest finished rows of `kept` (each as written; `rows` the same rows parsed), as many as the home page shows,
/// newest first.
fn newest_finished(kept: &[Box<RawValue>], rows: &[Value]) -> Vec<Box<RawValue>> {
  let mut finished: Vec<(u64, &Box<RawValue>)> = rows
    .iter()
    .zip(kept)
    .filter(|(row, _)| row["state"].as_str() == Some("finished"))
    .map(|(row, written)| (row["updated_unix_ms"].as_u64().unwrap_or_default(), written))
    .collect();

  finished.sort_by_key(|(updated, _)| std::cmp::Reverse(*updated));
  finished.truncate(JUST_FINISHED);

  finished.into_iter().map(|(_, written)| written.clone()).collect()
}

/// `/api/now` as it reads for the selected runs alone: their live cards, their attention items, the matrices of the
/// selected plans, and the counts of the states and the newest finished of `rows`.
///
/// `kept` holds the selected runs' rows as the API wrote them, in the order of `rows`. The finished runs are taken from
/// them, not from the store-wide list, which newer runs outside the selection may have filled.
///
/// # Errors
///
/// [`SnapshotError::Json`] when the cut does not serialise.
pub(super) fn restrict_now(
  now: &RawValue,
  runs: &[String],
  plans: &[String],
  kept: &[Box<RawValue>],
  rows: &[Value],
) -> Result<Box<RawValue>, SnapshotError> {
  let mut now = fields(now);
  let mut counts: BTreeMap<&str, u64> = BTreeMap::new();

  for row in rows {
    if let Some(state) = row["state"].as_str() {
      *counts.entry(state).or_default() += 1;
    }
  }

  let live = raw(&kept_items(&now, "live", "key", runs))?;
  let finished = raw(&newest_finished(kept, rows))?;
  let attention = raw(&kept_items(&now, "attention", "run", runs))?;
  let matrices = raw(&kept_items(&now, "matrices", "plan", plans))?;

  // A trail is a run's own lines: a run the selection leaves out leaves its trail out too.
  if now.contains_key("trails") {
    let trails = raw(&kept_items(&now, "trails", "run", runs))?;
    now.insert("trails".to_owned(), trails);
  }

  now.insert("live".to_owned(), live);
  now.insert("just_finished".to_owned(), finished);
  now.insert("attention".to_owned(), attention);
  now.insert("matrices".to_owned(), matrices);
  now.insert("counts".to_owned(), raw(&counts)?);

  raw(&now)
}

/// `/api/library` with only the selected plans.
///
/// # Errors
///
/// [`SnapshotError::Json`] when the cut does not serialise.
pub(super) fn restrict_library(library: &RawValue, plans: &[String]) -> Result<Box<RawValue>, SnapshotError> {
  let mut library = fields(library);
  let kept = raw(&kept_items(&library, "plans", "plan", plans))?;

  library.insert("plans".to_owned(), kept);

  raw(&library)
}

/// Adds every JSON string of `text` that is 64 lowercase hexadecimal digits to `into`.
pub(super) fn keys_in(text: &str, into: &mut BTreeSet<String>) {
  let bytes = text.as_bytes();
  let key = |at: usize| {
    bytes.get(at..at + 64).is_some_and(|digits| {
      digits
        .iter()
        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    })
  };

  // A key is a whole string: a quote, 64 digits, a quote. A key carries no escape, so the quotes are the string's.
  for (at, _) in text.match_indices('"') {
    if key(at + 1) && bytes.get(at + 65) == Some(&b'"') {
      into.insert(text[at + 1..at + 65].to_owned());
    }
  }
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeSet;

  use super::{fields, keys_in, restrict_now, rows_of};

  #[test]
  fn the_finished_runs_of_a_selection_are_its_own_even_when_newer_runs_filled_the_store_wide_list()
  -> Result<(), Box<dyn std::error::Error>> {
    let now: Box<serde_json::value::RawValue> =
      serde_json::from_str(r#"{"just_finished":[{"key":"newer","state":"finished","updated_unix_ms":9}]}"#)?;
    let kept: Vec<Box<serde_json::value::RawValue>> = [
      r#"{"key":"a","state":"finished","updated_unix_ms":1}"#,
      r#"{"key":"b","state":"running","updated_unix_ms":3}"#,
      r#"{"key":"c","state":"finished","updated_unix_ms":2}"#,
    ]
    .into_iter()
    .map(serde_json::from_str)
    .collect::<Result<_, _>>()?;
    let rows: Vec<serde_json::Value> = kept
      .iter()
      .map(|row| serde_json::from_str(row.get()))
      .collect::<Result<_, _>>()?;
    let runs = ["a", "b", "c"].map(str::to_owned);

    let cut = restrict_now(&now, &runs, &[], &kept, &rows)?;

    let finished = fields(&cut).remove("just_finished").map(|list| list.get().to_owned());
    assert_eq!(
      finished.as_deref(),
      Some(
        r#"[{"key":"c","state":"finished","updated_unix_ms":2},{"key":"a","state":"finished","updated_unix_ms":1}]"#
      ),
      "the selected runs, newest first, as the API wrote them"
    );

    Ok(())
  }

  #[test]
  fn a_key_is_a_whole_string_of_64_lowercase_digits() {
    let key = "ab".repeat(32);
    let text = format!(
      r#"{{"a":"{key}","b":"{key}0","c":"{}","d":["{key}"]}}"#,
      key.to_uppercase()
    );
    let mut found = BTreeSet::new();

    keys_in(&text, &mut found);

    assert_eq!(found.into_iter().collect::<Vec<_>>(), [key]);
  }

  #[test]
  fn rows_are_kept_in_the_order_named_and_as_the_api_wrote_them() -> Result<(), serde_json::Error> {
    let all: Box<serde_json::value::RawValue> =
      serde_json::from_str(r#"{"runs":[{"key":"a","z":1,"b":2},{"key":"b"},{"key":"c"}]}"#)?;

    let rows = rows_of(&all, &["c".to_owned(), "a".to_owned(), "gone".to_owned()]);

    let written: Vec<&str> = rows.iter().map(|row| row.get()).collect();
    assert_eq!(written, [r#"{"key":"c"}"#, r#"{"key":"a","z":1,"b":2}"#]);

    Ok(())
  }
}
