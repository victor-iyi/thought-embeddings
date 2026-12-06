//! A `TensorBoard` event file, written by hand: two protobuf messages (`Event`, `Summary` with its `Value`) and the
//! record framing, each record's length and data guarded by a masked CRC-32C.
//!
//! ```text
//! record  = length (u64 LE) | masked crc of length (u32 LE) | data | masked crc of data (u32 LE)
//! Event   = 1: wall_time (double) | 2: step (int64) | 3: file_version (string) | 5: summary (Summary)
//! Summary = 1: value (repeated Value);  Value = 1: tag (string) | 2: simple_value (float)
//! ```
//!
//! A lost line's values are tagged `lost/<tag>` (`lost/attempt-N/<tag>` where two attempts' lost values meet at one
//! step), so redone work is its own series.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use super::crc::{crc32c, masked};
use super::written;
use crate::error::RunsError;
use crate::event::Event;
use crate::reader::RunReader;

/// The version the first event of every file names.
const FILE_VERSION: &str = "brain.Event:2";

/// The tag prefix of a lost line's values.
const LOST: &str = "lost";

/// Writes `reader`'s training scalars and episode values as a `TensorBoard` event file: one event per line, its step
/// the line's units and its wall time the line's. Scores are not written: a scalar cannot carry a score's basis.
///
/// The format has no flag for work done again, so a lost line's values go under their own tags, `lost/<tag>`, and
/// `TensorBoard` draws redone work as a series of its own beside the curve that replaced it. Where two attempts lost
/// a value of one tag at one step, that tag's lost values also name their attempt: `lost/attempt-N/<tag>`.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written.
pub fn tfevents(reader: &RunReader, out: &mut dyn Write) -> Result<(), RunsError> {
  let start = reader.lines().first().map_or(0.0, |line| line.line.t);
  let colliding = colliding(reader);
  let mut event = Vec::new();

  double(&mut event, 1, start);
  bytes(&mut event, 3, FILE_VERSION.as_bytes());
  record(out, &event)?;

  for read in reader.lines() {
    let Some(values) = values(&read.line.event) else {
      continue;
    };
    let mut summary = Vec::new();

    for (name, value) in values {
      let tag = match (read.lost, colliding.contains(name)) {
        (false, _) => name.to_owned(),
        (true, false) => format!("{LOST}/{name}"),
        (true, true) => format!("{LOST}/attempt-{}/{name}", read.attempt),
      };

      let mut entry = Vec::new();
      bytes(&mut entry, 1, tag.as_bytes());
      float(&mut entry, 2, value);
      bytes(&mut summary, 1, &entry);
    }

    event.clear();
    double(&mut event, 1, read.line.t);
    varint_field(&mut event, 2, read.line.u);
    bytes(&mut event, 5, &summary);
    record(out, &event)?;
  }

  Ok(())
}

/// The values a line carries as scalars: a training scalars line's and an episode's; `None` for any other line.
fn values(event: &Event) -> Option<Vec<(&str, f64)>> {
  match event {
    Event::Scalars { v, .. } => Some(v.iter().map(|(name, value)| (name.as_str(), *value)).collect()),
    Event::Episode { v } => Some(v.iter().map(|(name, value)| (name.as_str(), *value)).collect()),
    _ => None,
  }
}

/// The tags of which two attempts lost a value at one step: written once per attempt, so neither hides the other.
fn colliding(reader: &RunReader) -> BTreeSet<&str> {
  let mut first: BTreeMap<(&str, u64), u32> = BTreeMap::new();
  let mut colliding = BTreeSet::new();

  for read in reader.lines().iter().filter(|read| read.lost) {
    let Some(values) = values(&read.line.event) else {
      continue;
    };

    for (name, _) in values {
      let attempt = *first.entry((name, read.line.u)).or_insert(read.attempt);

      if attempt != read.attempt {
        colliding.insert(name);
      }
    }
  }

  colliding
}

/// Writes one framed record.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written.
fn record(out: &mut dyn Write, data: &[u8]) -> Result<(), RunsError> {
  let length = (data.len() as u64).to_le_bytes();
  let mut framed = Vec::with_capacity(data.len() + 16);

  framed.extend_from_slice(&length);
  framed.extend_from_slice(&masked(crc32c(&length)).to_le_bytes());
  framed.extend_from_slice(data);
  framed.extend_from_slice(&masked(crc32c(data)).to_le_bytes());

  out.write_all(&framed).map_err(written)
}

/// A field's key: its number and wire type.
fn key(out: &mut Vec<u8>, field: u64, wire: u64) {
  varint(out, (field << 3) | wire);
}

/// A base-128 varint.
fn varint(out: &mut Vec<u8>, mut value: u64) {
  while value >= 0x80 {
    out.push(u8::try_from(value & 0x7F).unwrap_or_default() | 0x80);
    value >>= 7;
  }

  out.push(u8::try_from(value).unwrap_or_default());
}

/// A varint field (wire type 0).
fn varint_field(out: &mut Vec<u8>, field: u64, value: u64) {
  key(out, field, 0);
  varint(out, value);
}

/// A double field (wire type 1).
fn double(out: &mut Vec<u8>, field: u64, value: f64) {
  key(out, field, 1);
  out.extend_from_slice(&value.to_le_bytes());
}

/// A length-delimited field (wire type 2).
fn bytes(out: &mut Vec<u8>, field: u64, value: &[u8]) {
  key(out, field, 2);
  varint(out, value.len() as u64);
  out.extend_from_slice(value);
}

/// A float field (wire type 5).
#[expect(
  clippy::cast_possible_truncation,
  reason = "the simple value of an event file is a 32-bit float"
)]
fn float(out: &mut Vec<u8>, field: u64, value: f64) {
  key(out, field, 5);
  out.extend_from_slice(&(value as f32).to_le_bytes());
}
