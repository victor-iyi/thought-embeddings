//! The record (`train.run`): the selected weights, the whole event log with the lost tails its segments keep, the card
//! and the selection decision.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{
  Artifact, Blob, BlobWriter, Determinism, FileEntry, FileWriter, Key, Outcome, Recipe, Store, write_file,
};

use super::{CARD, CURSOR, SELECTED_MODEL, produce};
use crate::error::{RunsError, io, json};
use crate::reader::kept_tails;
use crate::segment::{EVENTS, SYSTEM, lost_path};

/// One evaluation the selection rule saw: the unit, its selection value and the scorecard's key.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
  /// The unit evaluated.
  pub unit: u64,
  /// The selection scalar.
  pub value: f64,
  /// The scorecard it came from; the value is never stored without it.
  pub scorecard: Key,
}

/// One entry of a cursor's selection history, written `[unit, value, scorecard]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry(pub u64, pub f64, pub Key);

/// `selection.json`: the rule, every evaluation with its scorecard's key, and the winner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectionRecord {
  /// The rule, as the recipe states it.
  pub rule: serde_json::Value,
  /// Every evaluation, in order.
  pub evaluations: Vec<Evaluation>,
  /// The one the rule chose; `None` when nothing was evaluated.
  pub winner: Option<Evaluation>,
}

/// What a record is made of.
#[derive(Clone, Copy, Debug)]
pub struct RunParts<'a> {
  /// `card.json`: a state's card plus the lineage.
  pub card: &'a serde_json::Value,
  /// `recipe.toml`: the recipe, canonical.
  pub recipe_toml: &'a str,
  /// The state the selection rule chose; its `model.bpk` becomes `selected/model.bpk`.
  pub selected: &'a Artifact,
  /// The last full state, kept under `last/` when the exec settings ask for it.
  pub last: Option<&'a Artifact>,
  /// Further files by relative path: the montage, its basis, the fit.
  pub files: &'a [(String, Vec<u8>)],
  /// `selection.json`.
  pub selection: &'a SelectionRecord,
  /// The chain's segments, in order: their event and system streams are concatenated, and every lost tail they keep
  /// is kept once more under the same name, so the record holds the run's whole history without them.
  pub segments: &'a [Artifact],
}

/// The model file every state holds.
const MODEL: &str = "model.bpk";

/// The files a full state holds that `last/` keeps.
const LAST: [&str; 3] = [MODEL, "optim.bpk", CURSOR];

/// Publishes a finished run's record under `recipe` (from [`run_recipe`](super::run_recipe)).
///
/// Beside the concatenated `events.jsonl.zst` and `system.jsonl.zst`, the record holds one
/// `lost/attempt-N.jsonl.zst` for every attempt whose tail a segment keeps: work that was done again stays in the
/// history after the segments are collected. A tail two segments keep is written once, each line once by its `seq`.
///
/// # Errors
///
/// The store's errors, [`RunsError::Io`] if a state or segment file cannot be read, and [`RunsError::Json`] if the
/// card or the selection does not serialise.
pub fn publish_run(store: &Store, recipe: &Recipe, parts: RunParts<'_>) -> Result<(Artifact, Outcome), RunsError> {
  produce(store, recipe, Determinism::Recipe, move |dir| {
    let mut entries = Vec::new();

    let card = serde_json::to_vec_pretty(parts.card).map_err(json(CARD))?;
    entries.push(write_file(dir, CARD, &card)?);
    entries.push(write_file(dir, "recipe.toml", parts.recipe_toml.as_bytes())?);

    let selection = serde_json::to_vec_pretty(parts.selection).map_err(json("selection.json"))?;
    entries.push(write_file(dir, "selection.json", &selection)?);

    entries.push(copy(parts.selected, MODEL, dir, SELECTED_MODEL)?);

    if let Some(last) = parts.last {
      for name in LAST {
        entries.push(copy(last, name, dir, &format!("last/{name}"))?);
      }
    }

    for (name, bytes) in parts.files {
      entries.push(write_file(dir, name, bytes)?);
    }

    for stream in [EVENTS, SYSTEM] {
      entries.push(concatenate(parts.segments, stream, dir)?);
    }

    entries.extend(keep_tails(parts.segments, dir)?);

    Ok(entries)
  })
}

/// Copies `from`'s file `name` to `relative` in `dir`.
///
/// # Errors
///
/// [`RunsError::Io`] if it cannot be read or written.
fn copy(from: &Artifact, name: &str, dir: &Path, relative: &str) -> Result<FileEntry, RunsError> {
  let path = from.path(name)?;
  let mut source = File::open(&path).map_err(io(&path))?;
  let mut target = FileWriter::create(dir, relative)?;

  std::io::copy(&mut source, &mut target).map_err(io(&path))?;

  Ok(target.finish()?)
}

/// Writes the stream `name` of every segment, in order, as one compressed file `name` in `dir`.
///
/// # Errors
///
/// [`RunsError::Io`] if a segment's stream cannot be read or the file written.
fn concatenate(segments: &[Artifact], name: &str, dir: &Path) -> Result<FileEntry, RunsError> {
  let mut target = BlobWriter::create(dir, name)?;

  // In chain order: the log is read back in this order.
  for segment in segments {
    let path = segment.path(name)?;
    let mut source = Blob::open(&path)?;

    std::io::copy(&mut source, &mut target).map_err(io(&path))?;
  }

  Ok(target.finish()?)
}

/// Writes, by attempt number, each lost tail some segment of `segments` keeps into `dir` under its own name.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if a tail cannot be read or written.
fn keep_tails(segments: &[Artifact], dir: &Path) -> Result<Vec<FileEntry>, RunsError> {
  // The segments that keep each attempt's tail, in chain order; attempts in ascending order, so the files and their
  // bytes do not depend on who publishes.
  let mut keepers: BTreeMap<u32, Vec<&Artifact>> = BTreeMap::new();

  for segment in segments {
    for (number, _) in kept_tails(segment) {
      keepers.entry(number).or_default().push(segment);
    }
  }

  let keepers: Vec<(u32, Vec<&Artifact>)> = keepers.into_iter().collect();

  // Each tail is its own file, written on the caller's pool; the entries come back in attempt order and the first
  // failure in that order is the one reported.
  let entries: Vec<_> = keepers
    .par_iter()
    .map(|(number, keepers)| {
      let name = lost_path(*number);

      match keepers.as_slice() {
        // One keeper: its frame is copied as it is.
        [keeper] => copy(keeper, &name, dir, &name),
        _ => merge(keepers, &name, dir),
      }
    })
    .collect();

  entries.into_iter().collect()
}

/// The one field of a line a merge reads.
#[derive(Deserialize)]
struct Seq {
  /// The line's sequence number.
  seq: u64,
}

/// Writes the tail `name` that several segments keep, in their order, as one file: each line once, by its `seq`.
///
/// # Errors
///
/// [`RunsError::Io`] if a tail cannot be read or the file written, and [`RunsError::Json`] for a line with no `seq`.
fn merge(keepers: &[&Artifact], name: &str, dir: &Path) -> Result<FileEntry, RunsError> {
  let mut target = BlobWriter::create(dir, name)?;
  let mut seen = BTreeSet::new();
  let mut line = Vec::new();

  for keeper in keepers {
    let path = keeper.path(name)?;
    let mut source = BufReader::new(Blob::open(&path)?);

    loop {
      line.clear();

      if source.read_until(b'\n', &mut line).map_err(io(&path))? == 0 {
        break;
      }

      // A segment's tail holds whole lines only; a line without its newline is not one.
      if line.last() != Some(&b'\n') {
        break;
      }

      let Seq { seq } = serde_json::from_slice(&line).map_err(json(&path))?;

      if seen.insert(seq) {
        target.write_all(&line).map_err(io(&path))?;
      }
    }
  }

  Ok(target.finish()?)
}
