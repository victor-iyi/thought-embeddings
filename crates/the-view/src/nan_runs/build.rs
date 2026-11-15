//! Building the NaN runs: a large recording's parts scanned into an artifact of its own, and a dataset's artifact
//! laid end to end from those and from the scans of its small recordings.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;
use the_ir::{IrError, RecordingEntry, layout};
use the_store::{Cancel, FileEntry, NpyWriter, Recipe, producer};

use super::scan::{Joined, RANGE_BYTES, RUN, Range, range_runs, ranges};
use super::{NAN_RECORDING_VERSION, NanReport, RUNS, part_run, recording_run};
use crate::epochs::REPORT;
use crate::error::ViewError;
use crate::json::{read_json, write_json};
use crate::produce::produce;
use crate::table::{at, code, open_rows};
use crate::view::View;

/// Rows of a recording's runs copied into the dataset's table at a time.
const COPY_ROWS: usize = 1 << 16;

/// One range of a part file, and the recording it is scanned for.
#[derive(Debug, Clone, Copy)]
struct Job {
  /// What the range's runs are listed under: a recording's position in the dataset index, say.
  owner: usize,
  /// The part file, among the scanner's queued paths.
  path: usize,
  /// The range.
  range: Range,
}

// What is held is bounded by the cores, not by what is scanned: a few ranges per core are read at a time, and their
// runs handed on before the next are read. A stream with a NaN in every row has a run per row.
/// Scans ranges of part files on all cores, in the order they were queued, and joins their runs.
///
/// Ranges of several recordings may be queued together, so recordings smaller than a range are scanned side by side.
/// The runs are the same for any range size and any number of threads: ranges are scanned apart and joined in order.
#[derive(Debug, Default)]
pub(super) struct Scanner {
  /// The part files of the queued ranges.
  paths: Vec<PathBuf>,
  /// The ranges not scanned yet, in order.
  queued: Vec<Job>,
  /// The last run found, which a later range may still extend.
  joined: Joined,
  /// The runs closed by the batch being scanned: scratch, reused.
  closed: Vec<i64>,
  /// Read buffers not in use: a job takes one and gives it back, so at most one per thread is ever made.
  buffers: Mutex<Vec<Vec<u8>>>,
  /// Polled before each batch of ranges and each range.
  cancel: Cancel,
}

impl Scanner {
  /// A scanner that stops, with [`ViewError::Cancelled`], once `cancel` fires.
  pub(super) fn with_cancel(cancel: Cancel) -> Self {
    Self {
      cancel,
      ..Self::default()
    }
  }

  /// Queues every range of `parts`, the part files of one stream in part order, to be listed under `owner`.
  ///
  /// Owners must be queued in rising order. Returns the elements the parts hold.
  ///
  /// # Arguments
  ///
  /// * `range_bytes` - the bytes of a part one job scans.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] or [`ViewError::Store`] if a part cannot be read or does not hold f32.
  pub(super) fn queue(&mut self, owner: usize, parts: &[PathBuf], range_bytes: usize) -> Result<u64, ViewError> {
    let mut elements = 0;

    for (part, path) in parts.iter().enumerate() {
      let (of_part, held) = ranges(part, path, range_bytes)?;
      let index = self.paths.len();

      elements += held;
      self.paths.push(path.clone());

      self.queued.extend(of_part.into_iter().map(|range| Job {
        owner,
        path: index,
        range,
      }));
    }

    Ok(elements)
  }

  /// How many read buffers the scanner holds for its next job to take.
  #[cfg(test)]
  pub(super) fn idle_buffers(&self) -> usize {
    self.buffers.lock().unwrap_or_else(PoisonError::into_inner).len()
  }

  /// Whether enough ranges are queued to keep every core reading.
  pub(super) fn is_full(&self) -> bool {
    self.queued.len() >= batch()
  }

  /// Scans the queued ranges and hands `sink` the runs they close, [`RUN`] values each: owner, part, first element,
  /// length. The last run found is held back, since the next range queued may extend it.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if a part cannot be read; [`ViewError::Cancelled`] once the scanner's token fires; the error of
  /// `sink`.
  pub(super) fn scan(&mut self, sink: &mut dyn FnMut(&[i64]) -> Result<(), ViewError>) -> Result<(), ViewError> {
    let (paths, buffers, cancel) = (&self.paths, &self.buffers, &self.cancel);

    // A buffer outlives its batch and its `scan` call: it is zeroed once, when first made, and then lent from job
    // to job for as long as the scanner lives. The lock is held only to take a buffer and to give it back.
    let lend = || buffers.lock().unwrap_or_else(PoisonError::into_inner).pop();
    let give_back = |buffer| buffers.lock().unwrap_or_else(PoisonError::into_inner).push(buffer);

    for jobs in self.queued.chunks(batch()) {
      cancel.check()?;

      let scanned = jobs
        .par_iter()
        .map(|job| {
          cancel.check()?;

          let mut buffer = lend().unwrap_or_default();
          let runs = range_runs(&paths[job.path], &job.range, &mut buffer);
          give_back(buffer);

          runs
        })
        .collect::<Result<Vec<_>, ViewError>>()?;

      self.closed.clear();

      for (job, runs) in jobs.iter().zip(scanned) {
        for run in runs {
          self.joined.push(job.owner, job.range.part, run, &mut self.closed);
        }
      }

      sink(&self.closed)?;
    }

    self.queued.clear();
    self.paths.clear();

    Ok(())
  }

  /// [`Scanner::scan`], then the last run too: nothing queued later can extend it.
  ///
  /// # Errors
  ///
  /// As [`Scanner::scan`].
  pub(super) fn finish(&mut self, sink: &mut dyn FnMut(&[i64]) -> Result<(), ViewError>) -> Result<(), ViewError> {
    self.scan(sink)?;

    self.closed.clear();
    self.joined.close(&mut self.closed);

    sink(&self.closed)
  }
}

/// Ranges scanned at a time: a few per core.
fn batch() -> usize {
  rayon::current_num_threads().max(1) * 2
}

/// Adds the runs in `rows` ([`RUN`] values each) to the counts of `report`.
fn count(report: &mut NanReport, rows: &[i64]) {
  let (runs, _) = rows.as_chunks::<RUN>();

  report.runs += runs.len() as u64;
  report.nan += runs.iter().map(|run| run[RUN - 1].cast_unsigned()).sum::<u64>();
}

/// Writes the NaN runs of one recording's stream into `dir`, as [`RUNS`] of `(runs, 3)`.
///
/// It returns the table's entry with the recording's counts. Ranges of the parts are scanned on all cores. The runs
/// are the same for any `range_bytes` and any number of threads.
///
/// # Arguments
///
/// * `parts` - the stream's part files, in part order.
/// * `range_bytes` - the bytes of a part one job scans.
/// * `cancel` - polled before each batch of ranges and each range.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Ir`] or [`ViewError::Store`] if a part cannot be read or does not hold f32, or the table cannot be
/// written; [`ViewError::Cancelled`] once `cancel` fires.
pub(super) fn scan_recording(
  parts: &[PathBuf],
  range_bytes: usize,
  cancel: &Cancel,
  dir: &Path,
) -> Result<(FileEntry, NanReport), ViewError> {
  let mut out = NpyWriter::<i64>::create(dir, RUNS, &[recording_run::WIDTH as u64])?;
  let mut scanner = Scanner::with_cancel(cancel.clone());

  let mut report = NanReport {
    has_stream: true,
    elements: scanner.queue(0, parts, range_bytes)?,
    ..NanReport::default()
  };

  let mut rows: Vec<i64> = Vec::new();

  scanner.finish(&mut |closed| {
    count(&mut report, closed);

    // The recording's own table names no owner: every run is its own.
    rows.clear();
    rows.extend(closed.as_chunks::<RUN>().0.iter().flat_map(|run| &run[1..]));

    Ok(out.write(&rows)?)
  })?;

  Ok((out.finish()?, report))
}

// Its own artifact, keyed on nothing but the bytes it reads: a recording that another dataset also lists, or that a
// re-lowering left with the same samples, is found, and a build that was interrupted finds every recording it had
// finished.
/// The folder of the artifact holding the NaN runs of stream `stream` of the recording at `position` in the dataset
/// index, scanned if no store has it.
///
/// # Arguments
///
/// * `hashes` - the content hashes of the stream's part files, in part order: the artifact's key.
///
/// # Errors
///
/// [`ViewError::Ir`] if the recording is not in the store; then as [`scan_recording`] and the store fail.
fn recording_runs(view: &View, stream: &str, position: usize, hashes: &[String]) -> Result<PathBuf, ViewError> {
  let recipe = Recipe::new(
    "view.nan_recording",
    producer!("the-view/nan-recording", NAN_RECORDING_VERSION),
  )
  .params(&hashes)?;

  let (artifact, _) = produce(view.store(), &recipe, |dir| {
    // A miss reads the samples, so it needs the recording itself, verified; the key needed only its manifest.
    let parts = part_files(&recording_dir(view, position)?, stream, hashes.len());
    let (runs, report) = scan_recording(&parts, RANGE_BYTES, view.cancel(), dir)?;
    write_json(dir, REPORT, &report)?;

    Ok(vec![runs])
  })?;

  Ok(artifact.dir)
}

/// Whether the recording `entry` lists has stream `stream` with parts to scan.
fn scanned(entry: &RecordingEntry, stream: &str, hashes: &[String]) -> bool {
  !hashes.is_empty() && entry.streams.iter().any(|summary| summary.name == stream)
}

// Asked of the store every time, also for a recording the view already holds open: the store then checks each file
// against the stamp it took when it last verified it, which costs a `stat` per file. Without that, a part file
// changed since the view opened the recording would be scanned as it is now, and its runs published under a key
// made of the hashes the manifest lists.
/// The folder of the recording at `position` in the dataset index, verified: where its part files are.
///
/// # Errors
///
/// [`ViewError::Ir`] if the recording is not in the store; [`ViewError::Store`] if the store fails.
fn recording_dir(view: &View, position: usize) -> Result<PathBuf, ViewError> {
  let key = view.dataset().index().recordings[position].key;

  let recording = view.store().get(&key)?.ok_or_else(|| {
    let reason = format!("recording {key} is not in the store");
    ViewError::Ir(IrError::invalid(view.dataset().dir(), reason))
  })?;

  Ok(recording.dir)
}

/// The first `parts` part files of stream `stream` of the recording in `dir`, in part order.
fn part_files(dir: &Path, stream: &str, parts: usize) -> Vec<PathBuf> {
  (0..parts)
    .map(|part| dir.join(layout::part_path(stream, part)))
    .collect()
}

// Called before the dataset's key is locked, from the caller's pool: each recording's build then runs on a pool lent
// to it alone, holding that recording's key and no other, so recordings are scanned and published side by side.
// Recordings whose parts hash the same share one build, so no two jobs here wait on one key. The small recordings
// are verified in the same pass, side by side too, so the dataset's producer need not ask for them one at a time.
/// What the dataset's table is written from, per recording of the index, found or built on all cores.
///
/// For a recording with an artifact of its own, that artifact's folder: its NaN runs in `stream`. For a smaller one,
/// the folder of the recording itself, verified. `None` for a recording without the stream.
///
/// # Arguments
///
/// * `parts` - per recording of the index, the content hashes of the stream's part files, in part order.
/// * `own` - per recording of the index, whether its runs are an artifact of their own.
///
/// # Errors
///
/// As [`recording_runs`] and [`recording_dir`].
pub(super) fn prepared(
  view: &View,
  stream: &str,
  parts: &[Vec<String>],
  own: &[bool],
) -> Result<Vec<Option<PathBuf>>, ViewError> {
  let index = view.dataset().index();
  let mut first: HashMap<&[String], usize> = HashMap::new();

  // Per recording with an artifact of its own, the first recording whose parts hash the same: the one that builds
  // their artifact.
  let builder: Vec<Option<usize>> = index
    .recordings
    .iter()
    .zip(parts)
    .zip(own)
    .enumerate()
    .map(|(position, ((entry, hashes), &own))| {
      (own && scanned(entry, stream, hashes)).then(|| *first.entry(hashes.as_slice()).or_insert(position))
    })
    .collect();

  let ready = builder
    .par_iter()
    .enumerate()
    .map(|(position, by)| {
      view.cancel().check()?;

      let (entry, hashes) = (&index.recordings[position], &parts[position]);

      match by {
        Some(by) if *by == position => recording_runs(view, stream, position, hashes).map(Some),
        None if scanned(entry, stream, hashes) => recording_dir(view, position).map(Some),
        _ => Ok(None),
      }
    })
    .collect::<Result<Vec<_>, ViewError>>()?;

  Ok(
    builder
      .iter()
      .zip(&ready)
      .map(|(by, found)| by.map_or_else(|| found.clone(), |by| ready[by].clone()))
      .collect(),
  )
}

/// Appends `rows` (runs of [`RUN`] values each, their owner a recording's position) to the dataset's table, and
/// adds them to their recordings' counts.
///
/// # Errors
///
/// [`ViewError::Store`] if the table cannot be written.
fn append(out: &mut NpyWriter<i64>, reports: &mut [NanReport], rows: &[i64]) -> Result<(), ViewError> {
  for run in rows.as_chunks::<RUN>().0 {
    count(&mut reports[at(run[part_run::RECORDING])], run);
  }

  Ok(out.write(rows)?)
}

/// Writes every recording's NaN runs in `stream` (in index order) into `dir`.
///
/// A recording with an artifact of its own is copied from it. The others are scanned here, their ranges side by
/// side on all cores, a bounded batch at a time.
///
/// # Arguments
///
/// * `parts` - per recording of the index, the content hashes of the stream's part files, in part order.
/// * `own` - per recording of the index, whether its runs are an artifact of their own.
/// * `ready` - what [`prepared`] returned; empty if it did not run.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// As [`recording_runs`]; [`ViewError::Ir`] or [`ViewError::Store`] if a recording is not in the store, a part or a
/// recording's table does not read, or the dataset's table cannot be written.
pub(super) fn write(
  view: &View,
  stream: &str,
  parts: &[Vec<String>],
  own: &[bool],
  ready: &[Option<PathBuf>],
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let index = view.dataset().index();
  let mut out = NpyWriter::<i64>::create(dir, RUNS, &[part_run::WIDTH as u64])?;
  let mut reports = vec![NanReport::default(); index.recordings.len()];
  let mut scanner = Scanner::with_cancel(view.cancel().clone());
  let mut copied: Vec<i64> = Vec::new();

  for (position, ((entry, hashes), &own)) in index.recordings.iter().zip(parts).zip(own).enumerate() {
    view.cancel().check()?;

    if !scanned(entry, stream, hashes) {
      reports[position].has_stream = entry.streams.iter().any(|summary| summary.name == stream);

      continue;
    }

    let ready = ready.get(position).and_then(Option::as_ref);

    if !own {
      // A recording not verified beforehand is asked of the store here, one at a time (one the store must fetch is
      // fetched under its key's lock). It is scanned with its neighbours, once enough ranges wait.
      let recording = match ready {
        Some(recording) => recording.clone(),
        None => recording_dir(view, position)?,
      };

      let files = part_files(&recording, stream, hashes.len());

      reports[position] = NanReport {
        has_stream: true,
        elements: scanner.queue(position, &files, RANGE_BYTES)?,
        ..NanReport::default()
      };

      if scanner.is_full() {
        scanner.scan(&mut |rows| append(&mut out, &mut reports, rows))?;
      }

      continue;
    }

    // The runs of the recordings before this one go first.
    scanner.finish(&mut |rows| append(&mut out, &mut reports, rows))?;

    // A recording not built beforehand is built here, one at a time: this thread holds the dataset's key, and were
    // recordings built side by side under it, a thread waiting on its own scan could take up another recording's
    // and hold two recordings' keys at once.
    let runs = match ready {
      Some(runs) => runs.clone(),
      None => recording_runs(view, stream, position, hashes)?,
    };

    let table = open_rows::<i64, { recording_run::WIDTH }>(&runs, RUNS)?;

    // Copied a bounded number of rows at a time, the recording's position put before each: the dataset's table is
    // never held whole.
    for chunk in table.rows().chunks(COPY_ROWS) {
      copied.clear();

      copied.extend(chunk.iter().flat_map(|run| {
        [
          code(position),
          run[recording_run::PART],
          run[recording_run::FIRST],
          run[recording_run::LEN],
        ]
      }));

      out.write(&copied)?;
    }

    reports[position] = read_json(&runs, REPORT)?;
  }

  scanner.finish(&mut |rows| append(&mut out, &mut reports, rows))?;

  let entries = vec![out.finish()?];
  write_json(dir, REPORT, &reports)?;

  Ok(entries)
}
