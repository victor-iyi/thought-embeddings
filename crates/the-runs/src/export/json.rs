//! The run as JSON: the card, the chain, and every event as it was written, scorecards byte for byte.
//!
//! ```text
//! { "schema": "the.run.export/1", "run": KEY, "record": KEY | null, "card": {...} | null,
//!   "chain": [ { "ordinal", "key", "output", "attempt" } ], "forks": [ ordinal ], "losers": [ ordinal ],
//!   "events": [ { "attempt", "lost", "source", "line": { the line as written } } ] }
//! ```

use std::io::Write;

use serde::Serialize;
use serde_json::value::RawValue;
use the_store::{Key, Store};

use super::written;
use crate::artifacts::CARD;
use crate::error::{RunsError, io, json as json_error};
use crate::live;
use crate::reader::{RunReader, Source};

/// The schema of the export.
const SCHEMA: &str = "the.run.export/1";

/// One link of the chain, as the export writes it.
#[derive(Serialize)]
struct Link {
  /// Its ordinal.
  ordinal: u64,
  /// Its key.
  key: Key,
  /// Its output hash.
  output: Key,
  /// The attempt that sealed it; 0 when this store cannot read it.
  attempt: u32,
}

/// Where an event was read, and by which attempt.
#[derive(Serialize)]
struct Place {
  /// The attempt.
  attempt: u32,
  /// Whether its work was done again.
  lost: bool,
  /// The artifact it was read from, or `journal`.
  source: String,
}

/// Writes `reader`'s run as one JSON object: the record's card (or the live attempt's `open.json`), the chain, and
/// every event line as it was written.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written; the store's errors and [`RunsError::Io`] or
/// [`RunsError::Json`] when the card cannot be read.
pub fn json(store: &Store, reader: &RunReader, out: &mut dyn Write) -> Result<(), RunsError> {
  let card = card(store, reader)?;
  let chain = reader.chain();

  let links: Vec<Link> = chain
    .links
    .iter()
    .map(|link| Link {
      ordinal: link.ordinal,
      key: link.key,
      output: link.output,
      attempt: link.attempt().map_or(0, |attempt| attempt.number),
    })
    .collect();
  let forks: Vec<u64> = chain.forks.iter().map(|fork| fork.ordinal).collect();
  let losers: Vec<u64> = chain.losers.iter().map(|loser| loser.ordinal).collect();

  write!(
    out,
    r#"{{"schema":"{SCHEMA}","run":{},"record":{},"card":{},"chain":{},"forks":{},"losers":{},"events":["#,
    encode(reader.run())?,
    encode(&reader.record())?,
    card.as_ref().map_or("null", |card| card.get()),
    encode(&links)?,
    encode(&forks)?,
    encode(&losers)?,
  )
  .map_err(written)?;

  for (index, read) in reader.lines().iter().enumerate() {
    let place = Place {
      attempt: read.attempt,
      lost: read.lost,
      source: match read.source {
        Source::Artifact(key) => key.to_hex(),
        Source::Journal => "journal".to_owned(),
      },
    };
    let line = read.line.encode()?;
    let place = encode(&place)?;

    // The line as written, without its newline: its card stays the bytes Verdict wrote.
    let place = place.strip_suffix('}').unwrap_or(&place);
    let separator = if index == 0 { "" } else { "," };

    out.write_all(separator.as_bytes()).map_err(written)?;
    out.write_all(place.as_bytes()).map_err(written)?;
    out.write_all(br#","line":"#).map_err(written)?;
    out
      .write_all(line.strip_suffix(b"\n").unwrap_or(&line))
      .map_err(written)?;
    out.write_all(b"}").map_err(written)?;
  }

  out.write_all(b"]}\n").map_err(written)
}

/// The record's card, else the live attempt's `open.json`, as the JSON it holds.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] or [`RunsError::Json`] when a file does not read.
fn card(store: &Store, reader: &RunReader) -> Result<Option<Box<RawValue>>, RunsError> {
  let path = match reader.record().map(|record| store.get(record)).transpose()?.flatten() {
    Some(record) => record.path(CARD)?,
    None => live::folder(store, reader.run())?.join("open.json"),
  };

  let bytes = match std::fs::read(&path) {
    Ok(bytes) => bytes,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
    Err(source) => return Err(io(&path)(source)),
  };

  // A line break in JSON text is whitespace between tokens (a string cannot hold one raw), so dropping them puts the
  // card on one line with every token as written.
  let text: Vec<u8> = bytes
    .into_iter()
    .filter(|byte| !matches!(byte, b'\n' | b'\r'))
    .collect();
  let text =
    String::from_utf8(text).map_err(|error| io(&path)(std::io::Error::new(std::io::ErrorKind::InvalidData, error)))?;

  RawValue::from_string(text).map(Some).map_err(json_error(&path))
}

/// `value` as JSON text.
///
/// # Errors
///
/// [`RunsError::Encode`] when it does not serialise.
fn encode<T: Serialize + ?Sized>(value: &T) -> Result<String, RunsError> {
  serde_json::to_string(value).map_err(RunsError::Encode)
}
