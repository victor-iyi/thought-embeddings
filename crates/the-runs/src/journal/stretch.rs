//! Stretch files: their names, reading whole lines from them, the closed stretch a seal hands over, and the tail an
//! attempt finds past the head.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::error::{RunsError, io};
use crate::event::{Line, Why};

/// The prefix of an events stretch file.
const EVENTS: &str = "events-";
/// The prefix of a system stretch file.
const SYSTEM: &str = "system-";
/// The prefix of a tail kept as lost work until a segment holds it.
const LOST: &str = "lost-attempt-";
/// The suffix of every stretch file.
const JSONL: &str = ".jsonl";

/// The events file of the stretch that segment `ordinal` will close.
pub(crate) fn events_name(ordinal: u64) -> String {
  format!("{EVENTS}{ordinal:06}{JSONL}")
}

/// The system file of the stretch that segment `ordinal` will close.
pub(crate) fn system_name(ordinal: u64) -> String {
  format!("{SYSTEM}{ordinal:06}{JSONL}")
}

/// The ordinal in the name of a stretch file (`events-000012.jsonl`, `system-000012.jsonl`); `None` for any other name.
pub(crate) fn ordinal_of(path: &Path) -> Option<u64> {
  let stem = path.file_name()?.to_str()?.strip_suffix(JSONL)?;

  stem
    .strip_prefix(EVENTS)
    .or_else(|| stem.strip_prefix(SYSTEM))?
    .parse()
    .ok()
}

/// Creates a new stretch file for appending; it must not exist.
pub(super) fn create_stretch(path: &Path) -> std::io::Result<File> {
  OpenOptions::new().append(true).create_new(true).open(path)
}

/// The whole lines of `bytes`, each without its newline; a torn last line (no newline) is left out.
pub(crate) fn whole_lines(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
  let end = bytes.iter().rposition(|byte| *byte == b'\n').map_or(0, |last| last + 1);

  bytes[..end]
    .split(|byte| *byte == b'\n')
    .filter(|line| !line.is_empty())
}

/// Parses whole lines; a kind this version does not know is skipped.
///
/// # Errors
///
/// [`RunsError::Json`] for a whole line that is not an event, naming `path`.
fn parse_lines(bytes: &[u8], path: &Path) -> Result<Vec<Line>, RunsError> {
  let mut lines = Vec::new();

  for raw in whole_lines(bytes) {
    if let Some(line) = parse_line(raw, path)? {
      lines.push(line);
    }
  }

  Ok(lines)
}

/// Parses one whole line, its newline dropped; `None` for a kind this version does not know.
///
/// # Errors
///
/// [`RunsError::Io`] for a line that is not UTF-8 and [`RunsError::Json`] for one that is not an event, naming `path`.
pub(crate) fn parse_line(raw: &[u8], path: &Path) -> Result<Option<Line>, RunsError> {
  let text = std::str::from_utf8(raw).map_err(|error| RunsError::Io {
    path: path.to_path_buf(),
    source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
  })?;

  Line::parse(text).map_err(crate::error::json(path))
}

/// Parses whole lines of a live folder's file, skipping (with a warning) a whole line that is not an event; a kind this
/// version does not know is skipped too.
///
/// A writer that failed mid-line leaves a fragment; the live folder is read past it, so one bad line costs that line,
/// never the run.
pub(crate) fn parse_lines_skipping(bytes: &[u8], path: &Path) -> Vec<Line> {
  whole_lines(bytes).filter_map(|raw| parse_or_skip(raw, path)).collect()
}

/// One whole line of a live folder's file as an event; `None`, with a warning, when it is not one, and for a kind
/// this version does not know.
fn parse_or_skip(raw: &[u8], path: &Path) -> Option<Line> {
  match parse_line(raw, path) {
    Ok(line) => line,
    Err(error) => {
      tracing::warn!(path = %path.display(), %error, "skipped a journal line that is not an event");

      None
    }
  }
}

/// Reads `path`; empty when it does not exist.
///
/// # Errors
///
/// [`RunsError::Io`] if it exists and cannot be read.
pub(crate) fn read_or_empty(path: &Path) -> Result<Vec<u8>, RunsError> {
  match fs::read(path) {
    Ok(bytes) => Ok(bytes),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
    Err(source) => Err(RunsError::Io {
      path: path.to_path_buf(),
      source,
    }),
  }
}

/// The stretch files in a live folder, sorted by name.
#[derive(Debug, Default)]
pub(crate) struct Files {
  /// `events-*.jsonl`.
  pub(crate) events: Vec<PathBuf>,
  /// `system-*.jsonl`.
  pub(crate) system: Vec<PathBuf>,
  /// `lost-attempt-*.jsonl`, with the attempt each holds the tail of.
  pub(crate) lost: Vec<(u32, PathBuf)>,
}

/// Lists the stretch files of the live folder `dir`; none when it does not exist.
///
/// # Errors
///
/// [`RunsError::Io`] if the folder cannot be listed.
pub(crate) fn list(dir: &Path) -> Result<Files, RunsError> {
  let listing = match fs::read_dir(dir) {
    Ok(listing) => listing,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Files::default()),
    Err(source) => {
      return Err(RunsError::Io {
        path: dir.to_path_buf(),
        source,
      });
    }
  };

  let mut files = Files::default();

  for entry in listing {
    let entry = entry.map_err(io(dir))?;
    let name = entry.file_name();
    let Some(name) = name.to_str() else { continue };
    let Some(stem) = name.strip_suffix(JSONL) else { continue };

    if stem.starts_with(EVENTS) {
      files.events.push(entry.path());
    } else if stem.starts_with(SYSTEM) {
      files.system.push(entry.path());
    } else if let Some(attempt) = stem.strip_prefix(LOST).and_then(|number| number.parse().ok()) {
      files.lost.push((attempt, entry.path()));
    }
  }

  files.events.sort();
  files.system.sort();
  files.lost.sort();

  Ok(files)
}

/// A closed stretch of the journal, ready to be sealed into a segment.
#[derive(Debug)]
pub struct Stretch {
  /// The ordinal of the segment that closes it.
  pub ordinal: u64,
  /// Its events file.
  pub events: PathBuf,
  /// Its system file.
  pub system: PathBuf,
  /// Tails of earlier attempts, kept as lost work in this segment, with the attempt each belongs to.
  pub lost: Vec<(u32, PathBuf)>,
  /// The first and last sequence numbers it holds.
  pub seq: (u64, u64),
  /// The fewest and most units its lines carry.
  pub units: (u64, u64),
  /// Why it was sealed.
  pub why: Why,
}

impl Stretch {
  /// Removes the stretch's files and the tails it held, once its segment is published.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] if a file cannot be removed.
  pub fn discard(self) -> Result<(), RunsError> {
    let files = [self.events, self.system]
      .into_iter()
      .chain(self.lost.into_iter().map(|(_, path)| path));

    for path in files {
      match fs::remove_file(&path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(RunsError::Io { path, source }),
      }
    }

    Ok(())
  }
}

/// Moves what the live folder `dir` holds of earlier attempts out of the way of a new attempt: events past
/// `head_seq` (all of them for an empty chain) are kept as attempt `tail_attempt`'s lost tail, and the stretch
/// files are removed. Returns the lost tails now in the folder.
///
/// A tail kept by a start that crashed before its first seal is kept again, never twice: a line whose `seq` the tail
/// file holds already is not added.
///
/// # Errors
///
/// [`RunsError::Io`] if a file cannot be read, written or removed, and [`RunsError::Json`] for a whole line that is
/// not an event.
pub(crate) fn keep_tail(
  dir: &Path,
  head_seq: Option<u64>,
  tail_attempt: u32,
) -> Result<Vec<(u32, PathBuf)>, RunsError> {
  let files = list(dir)?;
  let mut tail: Vec<u8> = Vec::new();
  let mut kept = BTreeSet::new();

  let target = dir.join(format!("{LOST}{tail_attempt}{JSONL}"));
  let existing = read_or_empty(&target)?;

  for line in parse_lines(&existing, &target)? {
    kept.insert(line.seq);
  }

  tail.extend_from_slice(
    &existing[..existing
      .iter()
      .rposition(|byte| *byte == b'\n')
      .map_or(0, |last| last + 1)],
  );

  let mut added = false;

  // In file order, which is ordinal order: the tail keeps the order it was written in.
  for path in &files.events {
    let bytes = read_or_empty(path)?;

    for raw in whole_lines(&bytes) {
      let text = std::str::from_utf8(raw).ok();
      let Some(Some(line)) = text.map(Line::parse).and_then(Result::ok) else {
        continue;
      };

      if head_seq.is_some_and(|head| line.seq <= head) || !kept.insert(line.seq) {
        continue;
      }

      tail.extend_from_slice(raw);
      tail.push(b'\n');
      added = true;
    }
  }

  if added {
    the_store::write_replacing(&target, &tail, false)?;
  }

  for path in files.events.iter().chain(&files.system) {
    fs::remove_file(path).map_err(io(path))?;
  }

  Ok(list(dir)?.lost)
}
