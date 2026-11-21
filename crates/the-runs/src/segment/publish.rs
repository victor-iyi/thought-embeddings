//! Sealing a stretch: the segment's files are prepared in the live folder, moved into the store's staging, and what
//! the store answers is read as the chain's rules say.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use the_store::{Artifact, BlobWriter, Determinism, FileEntry, Key, Outcome, Store, write_file};

use super::chain::Joined;
use super::{EVENTS, Ref, SEGMENT_JSON, SEGMENT_SCHEMA, SYSTEM, SegmentFile, StateRef, lost_path};
use crate::artifacts::{STATE_KIND, StateParams, produce, read_json, segment_recipe};
use crate::error::{RunsError, io};
use crate::journal::{Stretch, read_or_empty, whole_lines};

/// The next segment of the chain, closing `stretch` and naming `state` and `best`.
///
/// `Created` is the rule; `Hit`, `Raced` or `Fetched` holding exactly our files is our own write, and is adopted.
/// With other files: [`RunsError::Superseded`] when the stored segment names our predecessor's output (another
/// writer sealed after the same segment); when it names another, it is a leftover of a chain that is gone, which is
/// set aside (by key and its output) and the segment published again, once. Ordinal 0 names no predecessor and is
/// never a leftover.
///
/// # Errors
///
/// [`RunsError::Superseded`] as above; [`RunsError::Malformed`] when `stretch` is not the one `joined` seals next or
/// a state is not a `train.state`; the store's errors; [`RunsError::Io`] if a stretch file cannot be read.
pub fn publish_segment(
  store: &Store,
  run: &Key,
  joined: &Joined,
  epoch: &str,
  stretch: &Stretch,
  state: Option<&Artifact>,
  best: Option<&Artifact>,
) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = segment_recipe(run, joined.ordinal, joined.previous.map(|previous| previous.key), epoch)?;
  let key = recipe.key();

  if stretch.ordinal != joined.ordinal {
    return Err(malformed(
      key,
      format!(
        "the stretch is for ordinal {}, the attempt seals {}",
        stretch.ordinal, joined.ordinal
      ),
    ));
  }

  let file = SegmentFile {
    schema: SEGMENT_SCHEMA.to_owned(),
    run: *run,
    ordinal: joined.ordinal,
    attempt: joined.attempt.clone(),
    seq: stretch.seq,
    units: stretch.units,
    state: state.map(state_ref).transpose()?,
    best: best.map(state_ref).transpose()?,
    previous: joined.previous,
    why: stretch.why,
    lost: stretch.lost.iter().map(|(number, _)| *number).collect(),
  };

  let Some(live) = stretch.events.parent() else {
    return Err(malformed(key, "the stretch's file has no folder".to_owned()));
  };
  let prepared = live.join(format!("seal-{:06}", joined.ordinal));

  // At most twice: once, and once more after a leftover was set aside.
  for again in [false, true] {
    let entries = prepare(&prepared, stretch, &file)?;
    let from = prepared.clone();
    let moved = entries.clone();

    let (artifact, outcome) = produce(store, &recipe, Determinism::Recipe, move |dir| {
      for entry in &moved {
        settle(&from.join(&entry.path), &dir.join(&entry.path))?;
      }

      Ok(moved)
    })?;

    remove(&prepared)?;

    if outcome == Outcome::Created || artifact.manifest.files == entries {
      return Ok((artifact, outcome));
    }

    let theirs: SegmentFile = read_json(&artifact, SEGMENT_JSON)?;
    let leftover =
      joined.ordinal > 0 && theirs.previous.map(|named| named.output) != joined.previous.map(|ours| ours.output);

    if !leftover || again {
      return Err(RunsError::Superseded {
        ordinal: joined.ordinal,
        key,
        theirs: artifact.manifest.output,
      });
    }

    tracing::info!(%key, ordinal = joined.ordinal, "a leftover of a chain that is gone holds this ordinal; setting it aside");
    store.set_aside(&key, &artifact.manifest.output)?;
  }

  Err(malformed(key, "the publish loop ended without an answer".to_owned()))
}

/// Writes the segment's files into `dir` (emptied first) and returns their entries, sorted by path.
///
/// The events, the system samples and each lost tail are compressed side by side on the caller's pool, each into a
/// file of its own with the same bytes as one after another; the error of the first of them in that order is the one
/// reported, whatever the number of threads.
///
/// # Errors
///
/// [`RunsError::Io`] if a stretch file cannot be read or a file written.
fn prepare(dir: &Path, stretch: &Stretch, file: &SegmentFile) -> Result<Vec<FileEntry>, RunsError> {
  remove(dir)?;
  fs::create_dir_all(dir).map_err(io(dir))?;

  let mut jobs = vec![
    (stretch.events.as_path(), EVENTS.to_owned()),
    (stretch.system.as_path(), SYSTEM.to_owned()),
  ];
  jobs.extend(
    stretch
      .lost
      .iter()
      .map(|(number, path)| (path.as_path(), lost_path(*number))),
  );

  // By index, then the lowest-index error: a `Result` collected straight from a parallel iterator keeps whichever
  // error came first.
  let compressed: Vec<Result<FileEntry, RunsError>> = jobs
    .par_iter()
    .map(|(source, relative)| compress(source, dir, relative))
    .collect();
  let mut entries = compressed.into_iter().collect::<Result<Vec<_>, _>>()?;

  let bytes = serde_json::to_vec_pretty(file).map_err(crate::error::json(dir.join(SEGMENT_JSON)))?;
  entries.push(write_file(dir, SEGMENT_JSON, &bytes)?);

  entries.sort_by(|left, right| left.path.cmp(&right.path));

  Ok(entries)
}

/// Writes the whole lines of `source` as the compressed file `relative` in `dir`.
///
/// # Errors
///
/// [`RunsError::Io`] if `source` cannot be read or the file written.
fn compress(source: &Path, dir: &Path, relative: &str) -> Result<FileEntry, RunsError> {
  let bytes = read_or_empty(source)?;
  let mut blob = BlobWriter::create(dir, relative)?;

  for line in whole_lines(&bytes) {
    blob.write_all(line).map_err(io(source))?;
    blob.write_all(b"\n").map_err(io(source))?;
  }

  Ok(blob.finish()?)
}

/// Moves a prepared file into the staging folder: a rename on the store's file system, a copy otherwise.
///
/// # Errors
///
/// [`RunsError::Io`] if neither works.
fn settle(from: &Path, to: &Path) -> Result<(), RunsError> {
  if let Some(parent) = to.parent() {
    fs::create_dir_all(parent).map_err(io(parent))?;
  }

  if fs::rename(from, to).is_err() {
    fs::copy(from, to).map_err(io(from))?;
  }

  Ok(())
}

/// Removes a prepared folder; already gone counts as done.
///
/// # Errors
///
/// [`RunsError::Io`] if it exists and cannot be removed.
fn remove(dir: &Path) -> Result<(), RunsError> {
  match fs::remove_dir_all(dir) {
    Ok(()) => Ok(()),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
    Err(source) => Err(RunsError::Io {
      path: PathBuf::from(dir),
      source,
    }),
  }
}

/// How a segment names `state`: by key and output hash, with the unit and part its recipe states.
///
/// # Errors
///
/// [`RunsError::Malformed`] when it is not a state.
fn state_ref(state: &Artifact) -> Result<StateRef, RunsError> {
  let manifest = &state.manifest;

  if manifest.recipe.kind != STATE_KIND {
    return Err(RunsError::Malformed {
      key: manifest.key,
      kind: STATE_KIND,
      reason: format!("its kind is {}", manifest.recipe.kind),
    });
  }

  let params: StateParams =
    serde_json::from_value(manifest.recipe.params.clone()).map_err(|error| RunsError::Malformed {
      key: manifest.key,
      kind: STATE_KIND,
      reason: error.to_string(),
    })?;

  Ok(StateRef {
    key: manifest.key,
    output: manifest.output,
    unit: params.unit,
    part: params.part,
  })
}

/// A segment that cannot be written as asked.
fn malformed(key: Key, reason: String) -> RunsError {
  RunsError::Malformed {
    key,
    kind: crate::artifacts::SEGMENT_KIND,
    reason,
  }
}

/// The ref of a published segment.
pub(crate) fn segment_ref(segment: &Artifact) -> Ref {
  Ref {
    key: segment.manifest.key,
    output: segment.manifest.output,
  }
}

#[cfg(test)]
mod tests;
