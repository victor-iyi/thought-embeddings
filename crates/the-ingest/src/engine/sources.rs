//! A unit's artifact from its source files, each read once: looked up by fingerprint when the store knows it, hashed
//! in the pass that reads it when not.

use std::io::Read as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use the_adapter::{IngestError, Job, Source, Unit};
use the_store::{Artifact, Determinism, FileEntry, Key, Outcome, Recipe, SourceState, Store, StoreError};
use tracing::info;

use super::TARGET;
use crate::index::SourceRecord;
use crate::util::box_error;

/// What the store's fingerprint cache says of one file of a unit, from one look at the file's metadata.
enum Seen {
  /// The cache holds the fingerprint of the file as it is now.
  Known(SourceRecord),
  /// It does not. The file must be read to learn its fingerprint: by a hash, or by the parse.
  Lost {
    /// The fingerprint the file most likely has, when something says its bytes did not change.
    expected: Option<Key>,
    /// The file's size now.
    bytes: u64,
  },
}

impl Seen {
  /// The file's record, when its fingerprint is cached.
  const fn known(&self) -> Option<&SourceRecord> {
    match self {
      Self::Known(record) => Some(record),
      Self::Lost { .. } => None,
    }
  }
}

/// Asks a native parse whether it reads its sources by address
/// ([`Native::reads_by_address`](the_adapter::Native::reads_by_address)).
pub(super) type ByAddress<'a> = dyn Fn() -> Result<bool, IngestError> + 'a;

/// What one stage of a unit gives [`from_sources`] beside the unit itself.
#[derive(Clone, Copy)]
pub(super) struct Stage<'a> {
  /// The artifact kind. It names the staging entry while the key is not yet known.
  pub(super) kind: &'a str,
  /// The unit's source records in the last pinned source index, if it had any. They are used only if they name the
  /// unit's files, in the same order.
  pub(super) previous: Option<&'a [SourceRecord]>,
  /// The unit's job: a hash that stands in for the parse checks its cancellation and reports its progress.
  pub(super) job: &'a Job<'a>,
  /// With the option to hash beside the parse on: whether the parse reads by address. `None` leaves the stage as it
  /// is.
  pub(super) beside: Option<&'a ByAddress<'a>>,
}

// A fingerprint is cached under its file's stamp (path, size, times, inode, device), so a folder mounted again,
// copied or restored, a `chmod` or a `touch` loses the fingerprint without changing a byte. Two things can still
// say what the fingerprint most likely is. The cache's own record, when the file's size and modification time are
// the recorded ones and only its change time, inode or device moved. And the last build's index, when the file has
// the size that index recorded.
/// What the cache says of file `at` of a unit, the file at `path`, whose name in the unit is `file`.
///
/// # Arguments
///
/// * `previous` - the unit's source records in the last pinned source index, already matched to its files.
///
/// # Errors
///
/// [`IngestError::Store`] if the file cannot be found or its metadata read.
fn seen(
  store: &Store,
  path: &Path,
  file: &str,
  at: usize,
  previous: Option<&[SourceRecord]>,
) -> Result<Seen, IngestError> {
  let from_index = |bytes: u64| {
    previous
      .and_then(|records| records.get(at))
      .filter(|record| record.bytes == bytes)
      .map(|record| record.blake3)
  };

  Ok(match store.source_state(path)? {
    SourceState::Known { blake3, bytes } => Seen::Known(SourceRecord {
      path: file.to_owned(),
      blake3,
      bytes,
    }),
    SourceState::Stale {
      recorded,
      bytes,
      modified: false,
    } => Seen::Lost {
      expected: Some(recorded),
      bytes,
    },
    SourceState::Stale { bytes, .. } | SourceState::Unseen { bytes } => Seen::Lost {
      expected: from_index(bytes),
      bytes,
    },
  })
}

// Three ways, cheapest first. Every fingerprint cached: the recipe is known and a store hit opens nothing. A
// fingerprint lost although the file most likely holds the bytes it held, and the store holds the artifact those
// bytes give: the file is hashed, which costs one read, where a parse costs that read, the parse and the write of an
// artifact the store already holds. Otherwise the producer reads the sources once, hashing the unknown ones as it
// goes, and the artifact is keyed afterwards.
/// The artifact `produce` makes from a unit's sources, keyed by `recipe` over their fingerprints.
///
/// A source whose fingerprint the store has cached is read without hashing, also when another file of the same unit
/// must be hashed. A source that changes while `produce` reads it fails the unit: nothing is published under a
/// fingerprint that no longer describes the bytes read.
///
/// Returns the artifact, how it was obtained, and the sources' records (path, BLAKE3, size) in the unit's file
/// order.
///
/// # Arguments
///
/// * `stage` - the artifact kind, the unit's last records, its job, and whether to hash beside the parse.
///
/// # Errors
///
/// [`IngestError::Io`] if a source cannot be opened or read, the error of `recipe` or `produce`,
/// [`StoreError::SourceChanged`] (in [`IngestError::Store`]) if a source changed while it was read,
/// [`IngestError::Cancelled`] if the job is cancelled while a source is hashed, or [`IngestError::Store`] if the
/// store fails.
pub(super) fn from_sources(
  store: &Store,
  root: &Path,
  unit: &Unit,
  stage: Stage<'_>,
  recipe: impl Fn(&[SourceRecord]) -> Result<Recipe, IngestError> + Sync,
  produce: impl FnOnce(&mut [Source], &Path) -> Result<Vec<FileEntry>, IngestError> + Send,
) -> Result<(Artifact, Outcome, Vec<SourceRecord>), IngestError> {
  let Stage {
    kind,
    previous,
    job,
    beside,
  } = stage;

  // A record speaks for its own file only: the same files in the same order, or the records are not used.
  let previous = previous.filter(|records| records.iter().map(|record| &record.path).eq(&unit.files));

  // Sequential: a unit has a file or two, each look is a stat and a small read, and units already run side by side.
  let files = unit
    .files
    .iter()
    .enumerate()
    .map(|(at, file)| seen(store, &root.join(file), file, at, previous))
    .collect::<Result<Vec<Seen>, IngestError>>()?;

  let known = if files.iter().all(|file| file.known().is_some()) {
    Some(files.iter().filter_map(Seen::known).cloned().collect())
  } else {
    rehash_unchanged(store, root, unit, &files, &recipe, job)?
  };

  if let Some(records) = known {
    let recipe = recipe(&records)?;

    let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let mut sources = open_sources(store, root, unit, |_| true).map_err(box_error)?;
      let entries = produce(&mut sources, dir).map_err(box_error)?;
      drop(sources);

      for record in &records {
        unchanged(store, root, record).map_err(box_error)?;
      }

      Ok(entries)
    })?;

    return Ok((artifact, outcome, records));
  }

  // Asked only here, where a fingerprint is unknown, and only with the option on.
  let beside = match beside {
    Some(reads_by_address) => reads_by_address()?,
    None => false,
  };

  if beside {
    return hash_beside(store, root, unit, kind, &files, job, &recipe, produce);
  }

  let mut records = Vec::with_capacity(files.len());
  let hint = format!("{kind}/{}", unit.name);

  let (artifact, outcome) = store.create_keyed_after(&hint, Determinism::Exact, |dir| {
    let mut sources = open_sources(store, root, unit, |at| {
      files.get(at).is_some_and(|file| file.known().is_some())
    })
    .map_err(box_error)?;

    let entries = produce(&mut sources, dir).map_err(box_error)?;

    for (source, file) in sources.into_iter().zip(&files) {
      let record = if let Some(record) = file.known() {
        drop(source);
        unchanged(store, root, record).map_err(box_error)?;

        record.clone()
      } else {
        let (path, bytes) = (source.relative().to_owned(), source.len());

        let blake3 = source
          .finish()
          .map_err(box_error)?
          .ok_or("a hashing source returned no fingerprint")?;

        SourceRecord { path, blake3, bytes }
      };

      records.push(record);
    }

    Ok((recipe(&records).map_err(box_error)?, entries))
  })?;

  Ok((artifact, outcome, records))
}

/// The records of a unit that looks unchanged although some fingerprint is no longer cached.
///
/// The files whose fingerprint was lost are hashed here, so the caller can ask the store for the artifact instead of
/// parsing. `None` if nothing says the unit is unchanged.
///
/// A unit looks unchanged when every file whose fingerprint was lost has an expected one, and the store holds the
/// artifact those fingerprints name together with the cached ones. A file that then hashes to other bytes after all
/// is read twice, once here and once by the parse; that case is logged.
///
/// # Arguments
///
/// * `files` - per file of the unit, what the fingerprint cache said of it.
/// * `job` - checked between two pieces of a file, and told the bytes hashed so far.
///
/// # Errors
///
/// [`IngestError::Io`] if a file cannot be read, [`IngestError::Store`] if one cannot be hashed (or changes while it
/// is), [`IngestError::Cancelled`] if the job is cancelled, or the error of `recipe`.
fn rehash_unchanged(
  store: &Store,
  root: &Path,
  unit: &Unit,
  files: &[Seen],
  recipe: &(impl Fn(&[SourceRecord]) -> Result<Recipe, IngestError> + Sync),
  job: &Job<'_>,
) -> Result<Option<Vec<SourceRecord>>, IngestError> {
  let expected: Option<Vec<SourceRecord>> = unit
    .files
    .iter()
    .zip(files)
    .map(|(file, seen)| match seen {
      Seen::Known(record) => Some(record.clone()),
      Seen::Lost { expected, bytes } => expected.map(|blake3| SourceRecord {
        path: file.clone(),
        blake3,
        bytes: *bytes,
      }),
    })
    .collect();

  let Some(expected) = expected else {
    return Ok(None);
  };

  if !store.contains(&recipe(&expected)?.key()) {
    return Ok(None);
  }

  // Each lost fingerprint costs one read of its file; a unit's files are read side by side, and report one total.
  let done = AtomicU64::new(0);

  let hashed: Vec<Result<SourceRecord, IngestError>> = expected
    .par_iter()
    .zip(files)
    .map(|(likely, seen)| {
      if seen.known().is_some() {
        return Ok(likely.clone());
      }

      let (blake3, bytes) = hash(store, &root.join(&likely.path), job, &done)?;

      if blake3 == likely.blake3 {
        info!(target: TARGET, file = %likely.path, "its fingerprint was lost and its bytes are unchanged: hashed, not parsed");
      } else {
        info!(target: TARGET, file = %likely.path, "other bytes than expected: hashed, and the parse reads it once more");
      }

      Ok(SourceRecord {
        path: likely.path.clone(),
        blake3,
        bytes,
      })
    })
    .collect();

  // In file order, so the error reported is the same whichever file failed first.
  hashed.into_iter().collect::<Result<Vec<_>, _>>().map(Some)
}

// One buffer of this size per file being hashed, and several units hash at once: a small piece keeps that sum small.
// It is also the size the store hashes on every core, and a cancellation is seen within one piece.
/// Bytes hashed between two looks at the cancellation flag (1 MiB): the most one hash holds.
const HASH_PIECE: usize = 1 << 20;

// The store's own `fingerprint` reads a file to its end without a look at any flag. Read here a piece at a time,
// the hash stops within one piece of a cancellation, and the progress bar moves as it goes.
/// The fingerprint and the size of the source at `path`, hashed a piece at a time and recorded in the store's cache.
///
/// Each piece is added to `done`, the bytes the unit's hashes read so far, which `job` is told.
///
/// # Errors
///
/// [`IngestError::Cancelled`] if `job` is cancelled, [`IngestError::Io`] if the file cannot be read, and
/// [`IngestError::Store`] if it cannot be opened or its fingerprint recorded, or it changed while it was hashed.
fn hash(store: &Store, path: &Path, job: &Job<'_>, done: &AtomicU64) -> Result<(Key, u64), IngestError> {
  let mut source = store.open_source(path)?;
  let bytes = source.len();

  // No larger than the file: a short file gets a short buffer.
  let mut buffer = vec![0_u8; piece_len(bytes)];

  loop {
    job.check()?;

    let read = match source.read(&mut buffer) {
      Ok(0) => break,
      Ok(read) => read,
      Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(error) => return Err(IngestError::io(path, error)),
    };

    let total = done.fetch_add(read as u64, Ordering::Relaxed) + read as u64;
    job.progress(total);
  }

  Ok((source.finish()?, bytes))
}

/// The length of the buffer a file of `bytes` bytes is hashed through: one piece, or the whole file if it is shorter
/// (and never empty, so a file that grew is still read to its end).
fn piece_len(bytes: u64) -> usize {
  usize::try_from(bytes).map_or(HASH_PIECE, |bytes| bytes.clamp(1, HASH_PIECE))
}

// The parse reads every source plain, by address, while the unknown ones are hashed side by side on the unit's lent
// pool: each file is read once by the hash and once (in part) by the parse, where a hash in the parse's pass reads
// the gaps in order and the parse much of the file again. A plain read checks nothing, so a file rewritten while the
// parse read it is caught by its stamp, taken before the reads and again after, and by its cached fingerprint.
/// [`from_sources`]'s path when the fingerprint of some source is unknown and the parse reads by address: the
/// sources opened plain, and the unknown ones hashed beside the parse.
///
/// # Errors
///
/// As [`from_sources`]; [`StoreError::SourceChanged`] (in [`IngestError::Store`]) if a source was rewritten while
/// it was read.
#[expect(
  clippy::too_many_arguments,
  reason = "the one call site hands over what it already holds; a struct would only rename them"
)]
fn hash_beside(
  store: &Store,
  root: &Path,
  unit: &Unit,
  kind: &str,
  files: &[Seen],
  job: &Job<'_>,
  recipe: &(impl Fn(&[SourceRecord]) -> Result<Recipe, IngestError> + Sync),
  produce: impl FnOnce(&mut [Source], &Path) -> Result<Vec<FileEntry>, IngestError> + Send,
) -> Result<(Artifact, Outcome, Vec<SourceRecord>), IngestError> {
  let hint = format!("{kind}/{}", unit.name);
  let mut records = Vec::with_capacity(files.len());

  let (artifact, outcome) = store.create_keyed_after(&hint, Determinism::Exact, |dir| {
    let unknown: Vec<usize> = (0..files.len()).filter(|&at| files[at].known().is_none()).collect();
    let path = |at: usize| root.join(&unit.files[at]);

    let before = unknown
      .iter()
      .map(|&at| stamp(&path(at)))
      .collect::<Result<Vec<_>, _>>()
      .map_err(box_error)?;

    let mut sources = open_sources(store, root, unit, |_| true).map_err(box_error)?;
    let done = AtomicU64::new(0);

    let (entries, hashed) = rayon::join(
      || produce(&mut sources, dir),
      || {
        unknown
          .par_iter()
          .map(|&at| hash(store, &path(at), job, &done))
          .collect::<Vec<_>>()
      },
    );

    drop(sources);

    let entries = entries.map_err(box_error)?;
    let mut hashed = hashed.into_iter();

    for (at, file) in files.iter().enumerate() {
      let record = if let Some(record) = file.known() {
        record.clone()
      } else {
        let (blake3, bytes) = hashed.next().ok_or("a source was not hashed")?.map_err(box_error)?;

        SourceRecord {
          path: unit.files[at].clone(),
          blake3,
          bytes,
        }
      };

      records.push(record);
    }

    for (&at, before) in unknown.iter().zip(before) {
      if stamp(&path(at)).map_err(box_error)? != before {
        return Err(box_error(IngestError::from(StoreError::SourceChanged(path(at)))));
      }
    }

    for record in &records {
      unchanged(store, root, record).map_err(box_error)?;
    }

    Ok((recipe(&records).map_err(box_error)?, entries))
  })?;

  Ok((artifact, outcome, records))
}

/// A file's size and modification time: what a write changes.
///
/// # Errors
///
/// [`IngestError::Io`] if its metadata cannot be read.
fn stamp(path: &Path) -> Result<(u64, Option<std::time::SystemTime>), IngestError> {
  let meta = std::fs::metadata(path).map_err(|error| IngestError::io(path, error))?;

  Ok((meta.len(), meta.modified().ok()))
}

// The stamp a cached fingerprint is held under covers the file's size, times and inode, so a rewrite between the
// lookup and the end of the read shows as a fingerprint that is no longer cached.
/// Refuses a source that changed since `record`'s fingerprint was looked up.
///
/// # Errors
///
/// [`StoreError::SourceChanged`] (in [`IngestError::Store`]) if the store no longer holds that fingerprint for the
/// file as it is now, [`IngestError::Store`] if the file cannot be found.
fn unchanged(store: &Store, root: &Path, record: &SourceRecord) -> Result<(), IngestError> {
  let path = root.join(&record.path);

  if store.cached_fingerprint(&path)? == Some(record.blake3) {
    return Ok(());
  }

  Err(StoreError::SourceChanged(path).into())
}

/// Opens each of `unit`'s files for one pass; file `at` is hashed as it is read unless `known(at)`.
///
/// # Errors
///
/// [`IngestError::Io`] or [`IngestError::Store`] if a file cannot be opened.
fn open_sources(
  store: &Store,
  root: &Path,
  unit: &Unit,
  known: impl Fn(usize) -> bool,
) -> Result<Vec<Source>, IngestError> {
  unit
    .files
    .iter()
    .enumerate()
    .map(|(at, file)| Source::open(store, root, file, known(at)))
    .collect()
}

#[cfg(test)]
mod tests;
