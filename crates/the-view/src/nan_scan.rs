//! NaN runs: where a stream's samples are NaN, per part, found once per (dataset, stream) by reading every part file
//! sequentially; every view then answers "which of my samples are NaN" by binary search, never by reading samples.
//!
//! One artifact per (dataset, stream), keyed on the stream's name and the content hash of every part file, recording by
//! recording, holding:
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`RUNS`] | `(runs, 4)` i64 | see [`part_run`]: recording, part, first element, length; sorted, disjoint |
//! | [`REPORT`](crate::REPORT) | JSON | one [`NanReport`] per recording, in index order |
//!
//! A part's elements are its samples row-major (`row * channels + channel`), as the part file stores them.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_ir::{IrError, Recording, layout};
use the_store::{Determinism, FileEntry, Key, Npy, NpyWriter, Outcome, Recipe, producer};

use crate::epochs::{REPORT, at, code};
use crate::error::ViewError;
use crate::view::View;

/// The runs table's file name.
pub const RUNS: &str = "runs.npy";

// Closures hash no source code, so a change to what this module writes must bump this; `tests/masks.rs` pins output.
/// The NaN runs producer's version.
pub const NAN_VERSION: u32 = 1;

// Measured: 1 MiB reads keep the scan at the device's rate (8 MiB were no faster), and a thread per core holds 1 MiB.
/// Bytes read from a part file at a time, per thread.
const BUFFER_BYTES: usize = 1 << 20;

// A block with no NaN (nearly all of them) is skipped by a branch-free test the compiler vectorises; only a block that
// has one is walked element by element.
/// Elements tested at once before walking a block for runs.
const BLOCK: usize = 1024;

/// Columns of the runs table.
pub mod part_run {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The part, in the stream's part order.
  pub const PART: usize = 1;
  /// The run's first element in the part.
  pub const FIRST: usize = 2;
  /// The run's length in elements.
  pub const LEN: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "part", "first", "len"];
}

/// What one recording's stream holds, counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NanReport {
  /// Whether the recording has the stream.
  pub has_stream: bool,
  /// Elements over its parts.
  pub elements: u64,
  /// NaN elements over its parts.
  pub nan: u64,
  /// NaN runs over its parts.
  pub runs: u64,
}

/// Whether an f32's bits are a NaN: all exponent bits set and a nonzero fraction.
///
/// # Arguments
///
/// * `bits` - the value's little-endian bits.
fn is_nan(bits: u32) -> bool {
  bits & 0x7fff_ffff > 0x7f80_0000
}

/// Appends the NaN runs of `values` (elements `offset..`) to `runs`, extending a run left open by the previous call.
///
/// # Arguments
///
/// * `values` - little-endian f32 bytes, a whole number of elements.
/// * `offset` - the first element's index in the part.
/// * `open` - the start of a run reaching the previous call's end, carried to the next.
/// * `runs` - (first, length) runs, in order.
fn scan(values: &[u8], offset: i64, open: &mut Option<i64>, runs: &mut Vec<[i64; 2]>) {
  let (words, _) = values.as_chunks::<4>();

  for (b, block) in words.chunks(BLOCK).enumerate() {
    let base = offset + code(b * BLOCK);

    let any = block
      .iter()
      .fold(false, |any, word| any | is_nan(u32::from_le_bytes(*word)));

    if !any {
      if let Some(start) = open.take() {
        runs.push([start, base - start]);
      }

      continue;
    }

    for (i, word) in block.iter().enumerate() {
      let position = base + code(i);

      match (is_nan(u32::from_le_bytes(*word)), *open) {
        (true, None) => *open = Some(position),
        (false, Some(start)) => {
          runs.push([start, position - start]);
          *open = None;
        }
        _ => {}
      }
    }
  }
}

/// A part file's NaN runs, read sequentially through `buffer`, and its element count.
///
/// # Arguments
///
/// * `path` - the part file.
/// * `buffer` - a reusable read buffer.
///
/// # Errors
///
/// [`ViewError::Store`] if the file is not an NPY array, [`ViewError::Ir`] if it cannot be read.
fn part_runs(path: &Path, buffer: &mut Vec<u8>) -> Result<(Vec<[i64; 2]>, i64), ViewError> {
  // Mapping only parses the header (no page of data is touched): the data is the file's last `bytes` bytes.
  let bytes = Npy::open(path)?.data().len();
  let io = |source| ViewError::Ir(IrError::io(path, source));
  let mut file = File::open(path).map_err(io)?;
  let size = file.metadata().map_err(io)?.len();
  file.seek(SeekFrom::Start(size - bytes as u64)).map_err(io)?;

  buffer.resize(BUFFER_BYTES, 0);

  let (mut runs, mut open, mut read) = (Vec::new(), None, 0_usize);

  while read < bytes {
    let take = (bytes - read).min(BUFFER_BYTES);
    file.read_exact(&mut buffer[..take]).map_err(io)?;
    scan(&buffer[..take], code(read / 4), &mut open, &mut runs);
    read += take;
  }

  let elements = code(bytes / 4);

  if let Some(start) = open {
    runs.push([start, elements - start]);
  }

  Ok((runs, elements))
}

/// Writes every recording's NaN runs in `stream` (in index order) into `dir`, reading parts on all cores.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `stream` - the stream's name.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Ir`] or [`ViewError::Store`] if a part cannot be read or a table written.
fn write(recordings: &[Arc<Recording>], stream: &str, dir: &Path) -> Result<Vec<FileEntry>, ViewError> {
  let parts: Vec<(usize, usize, PathBuf)> = recordings
    .iter()
    .enumerate()
    .filter_map(|(position, recording)| {
      let index = recording.stream_index(stream)?;
      let count = recording.streams()[index].meta.parts.len();

      Some((0..count).map(move |part| (position, part, recording.dir().join(layout::part_path(stream, part)))))
    })
    .flatten()
    .collect();

  let scanned = parts
    .par_iter()
    .map_init(Vec::new, |buffer, (position, part, path)| {
      part_runs(path, buffer).map(|(runs, elements)| (*position, *part, runs, elements))
    })
    .collect::<Result<Vec<_>, _>>()?;

  let mut reports: Vec<NanReport> = recordings
    .iter()
    .map(|recording| NanReport {
      has_stream: recording.stream_index(stream).is_some(),
      ..NanReport::default()
    })
    .collect();

  let mut table: Vec<i64> = Vec::new();

  for (position, part, runs, elements) in scanned {
    let report = &mut reports[position];
    report.elements += elements.cast_unsigned();
    report.runs += runs.len() as u64;

    for [first, len] in runs {
      report.nan += len.cast_unsigned();
      table.extend([code(position), code(part), first, len]);
    }
  }

  let entries = vec![NpyWriter::write_array(
    dir,
    RUNS,
    &[(table.len() / part_run::WIDTH) as u64, part_run::WIDTH as u64],
    &table,
  )?];

  let path = dir.join(REPORT);

  let json = serde_json::to_vec_pretty(&reports).map_err(|source| IrError::Json {
    path: path.clone(),
    source,
  })?;

  std::fs::write(&path, json).map_err(|source| IrError::io(&path, source))?;

  Ok(entries)
}

/// A dataset's NaN runs in one stream: the mapped table and one report per recording.
#[derive(Debug)]
pub struct Nan {
  /// The stream's name.
  stream: String,
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The runs table.
  runs: Npy,
  /// One report per recording.
  reports: Vec<NanReport>,
}

impl Nan {
  /// The stream the runs are in.
  #[must_use]
  pub fn stream(&self) -> &str {
    &self.stream
  }

  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// Every run (see [`part_run`]), sorted by (recording, part, first element).
  #[must_use]
  pub fn runs(&self) -> &[[i64; part_run::WIDTH]] {
    self.runs.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// One report per recording of the dataset, in index order.
  #[must_use]
  pub fn reports(&self) -> &[NanReport] {
    &self.reports
  }

  /// The runs of recording `position`'s part `part` that overlap elements `start..end`, found by binary search.
  ///
  /// # Arguments
  ///
  /// * `position` - the recording's position in the dataset index.
  /// * `part` - the part.
  /// * `start` - the first element.
  /// * `end` - one past the last element.
  #[must_use]
  pub fn overlapping(&self, position: usize, part: usize, start: i64, end: i64) -> &[[i64; part_run::WIDTH]] {
    let runs = self.runs();
    let key = (code(position), code(part));
    let at_part = |row: &[i64; part_run::WIDTH]| (row[part_run::RECORDING], row[part_run::PART]);

    let first = runs.partition_point(|row| {
      at_part(row) < key || (at_part(row) == key && row[part_run::FIRST] + row[part_run::LEN] <= start)
    });

    let end = runs.partition_point(|row| at_part(row) < key || (at_part(row) == key && row[part_run::FIRST] < end));

    runs.get(first..end.max(first)).unwrap_or(&[])
  }

  /// Checks what [`overlapping`](Self::overlapping) relies on: the shape, one report per recording, and runs sorted,
  /// disjoint, non-empty and within each recording's counted elements; on all cores.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if the table has the wrong dtype.
  fn check(&self, dir: &Path, recordings: usize) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));
    self.runs.as_slice::<i64>()?;

    if self.runs.shape().len() != 2 || self.runs.shape()[1] != part_run::WIDTH as u64 {
      return Err(invalid(format!("a runs table of shape {:?}", self.runs.shape())));
    }

    if self.reports.len() != recordings {
      return Err(invalid(format!(
        "{} reports for {recordings} recordings",
        self.reports.len()
      )));
    }

    let runs = self.runs();

    let sorted = runs.par_windows(2).all(|pair| {
      let (a, b) = (pair[0], pair[1]);

      (
        a[part_run::RECORDING],
        a[part_run::PART],
        a[part_run::FIRST] + a[part_run::LEN],
      ) <= (b[part_run::RECORDING], b[part_run::PART], b[part_run::FIRST])
    });

    let inside = runs.par_iter().all(|row| {
      self.reports.get(at(row[part_run::RECORDING])).is_some_and(|report| {
        row[part_run::PART] >= 0
          && row[part_run::FIRST] >= 0
          && row[part_run::LEN] > 0
          && (row[part_run::FIRST] + row[part_run::LEN]).cast_unsigned() <= report.elements
      })
    });

    if !(sorted && inside) {
      return Err(invalid(format!(
        "runs sorted and disjoint {sorted}, within their parts {inside}"
      )));
    }

    Ok(())
  }
}

impl View<'_> {
  /// The NaN runs of `stream` over every recording of the dataset: one store artifact per (dataset, stream), found
  /// by reading each part file once, sequentially, parts on all cores; mapped on every later call.
  ///
  /// # Arguments
  ///
  /// * `stream` - the stream's name.
  ///
  /// # Errors
  ///
  /// As the store and the IR fail.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// the_view::testing::blocks(&store, "blocks")?;
  ///
  /// let nan = the_view::View::open(&store, "blocks")?.nan("eeg")?;
  /// assert_eq!(nan.reports()[0].nan, 10 * 4 + 1 + 100 * 4, "rows 150..160 and 600..700, and one element");
  /// assert_eq!(nan.overlapping(0, 0, 0, 1000).len(), 1, "one run in the first 250 rows");
  /// # Ok(())
  /// # }
  /// ```
  pub fn nan(&self, stream: &str) -> Result<Nan, ViewError> {
    let index = self.dataset().index();
    // Keyed on the part files' content, not the recordings': a recording re-lowered with only its events or extents
    // changed has the same parts, so its NaN runs are found, not scanned again.
    let prefix = format!("streams/{stream}/part-");

    let parts = index
      .recordings
      .par_iter()
      .map(|entry| {
        let artifact = self.store().get(&entry.key)?.ok_or_else(|| {
          let reason = format!("recording {} is not in the store", entry.key);
          ViewError::Ir(IrError::invalid(self.dataset().dir(), reason))
        })?;

        let mut hashes: Vec<(usize, String)> = artifact
          .manifest
          .files
          .iter()
          .filter_map(|file| {
            let part = file.path.strip_prefix(&prefix)?.strip_suffix(".npy")?.parse().ok()?;
            Some((part, file.blake3.to_hex()))
          })
          .collect();

        hashes.sort_unstable();

        Ok(hashes.into_iter().map(|(_, hash)| hash).collect::<Vec<String>>())
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let recipe = Recipe::new("view.nan", producer!("the-view/nan", NAN_VERSION)).params(&(stream, &parts))?;

    let (artifact, outcome) = self
      .store()
      .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        write(&self.every_recording()?, stream, dir).map_err(Into::into)
      })?;

    let path = artifact.dir.join(REPORT);
    let text = std::fs::read(&path).map_err(|source| IrError::io(&path, source))?;
    let reports = serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?;

    let nan = Nan {
      stream: stream.to_owned(),
      key: artifact.key(),
      outcome,
      runs: Npy::open(artifact.dir.join(RUNS))?,
      reports,
    };

    nan.check(&artifact.dir, index.recordings.len())?;

    Ok(nan)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn runs_are_found_across_blocks_and_buffers_and_close_at_the_end() {
    let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let mut values = vec![1.0_f32; 3 * BLOCK];
    values[5] = f32::NAN;
    values[BLOCK - 2..BLOCK + 3].fill(f32::NAN);
    values[3 * BLOCK - 1] = f32::NAN;

    let data = bytes(&values);

    // In one call, and in two that split a run.
    let (mut runs, mut open) = (Vec::new(), None);
    scan(&data, 0, &mut open, &mut runs);

    assert_eq!(
      (runs.as_slice(), open),
      (&[[5, 1], [code(BLOCK) - 2, 5]][..], Some(code(3 * BLOCK) - 1))
    );

    let (mut split, mut open) = (Vec::new(), None);
    scan(&data[..4 * BLOCK], 0, &mut open, &mut split);
    scan(&data[4 * BLOCK..], code(BLOCK), &mut open, &mut split);

    assert_eq!(split, runs);

    assert!(is_nan(f32::NAN.to_bits()) && is_nan((-f32::NAN).to_bits()));
    assert!(!is_nan(f32::INFINITY.to_bits()) && !is_nan(f32::NEG_INFINITY.to_bits()) && !is_nan(0));
  }
}
