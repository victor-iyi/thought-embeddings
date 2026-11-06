//! Reading one file's L2 artifact back: every table mapped, the value blocks decompressed.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use zte_store::{Blob, Npy, NpyDtype};

use super::layout::{self, EEG_CHANNELS, ET_CHANNELS, kind, node, segment, sentence};
use super::report::FileReport;
use crate::error::IngestError;

/// One file's L2 artifact, opened for reading.
#[derive(Debug)]
pub struct L2File {
  dir: PathBuf,
  patterns: Vec<String>,
  nodes: Npy,
  kinds: Npy,
  dims: Npy,
  blocks: Npy,
  blob: Vec<u8>,
  sentences: Npy,
  segments: Npy,
  eeg: Npy,
  eeg_own: Npy,
  et: Npy,
}

#[derive(Deserialize)]
struct SchemaPatterns {
  paths: Vec<PatternName>,
}

#[derive(Deserialize)]
struct PatternName {
  pattern: String,
}

impl L2File {
  /// Opens the artifact in `dir`: maps every table and decompresses the value blocks (the one copy it makes).
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if `schema.json` cannot be read, [`IngestError::Store`]
  /// if a table cannot be mapped or the blob opened, and [`IngestError::Layout`] if the blob is shorter or longer
  /// than its blocks say.
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IngestError> {
    let dir = dir.as_ref();
    let open = |relative: &str| Npy::open(dir.join(relative)).map_err(IngestError::from);
    let schema_path = dir.join(layout::SCHEMA);
    let text = fs::read(&schema_path).map_err(|source| IngestError::io(&schema_path, source))?;
    let schema: SchemaPatterns = serde_json::from_slice(&text).map_err(|source| IngestError::Json {
      path: schema_path,
      source,
    })?;

    let blocks = open(layout::FIELDS_BLOCKS)?;
    let blob = read_blob(dir, &blocks)?;

    Ok(Self {
      dir: dir.to_path_buf(),
      patterns: schema.paths.into_iter().map(|p| p.pattern).collect(),
      nodes: open(layout::FIELDS_INDEX)?,
      kinds: open(layout::FIELDS_KINDS)?,
      dims: open(layout::FIELDS_DIMS)?,
      blocks,
      blob,
      sentences: open(layout::SENTENCES)?,
      segments: open(layout::SEGMENTS)?,
      eeg: open(layout::EEG)?,
      eeg_own: open(layout::EEG_OWN)?,
      et: open(layout::ET)?,
    })
  }

  /// Reads `report.json` from an artifact directory.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if `report.json` cannot be read, [`IngestError::Json`] if it does not parse.
  pub fn report(dir: impl AsRef<Path>) -> Result<FileReport, IngestError> {
    let path = dir.as_ref().join(layout::REPORT);
    let text = fs::read(&path).map_err(|source| IngestError::io(&path, source))?;
    serde_json::from_slice(&text).map_err(|source| IngestError::Json { path, source })
  }

  /// The artifact directory.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// Path patterns, by id.
  #[must_use]
  pub fn patterns(&self) -> &[String] {
    &self.patterns
  }

  /// Fields index rows, one per value in file order.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn nodes(&self) -> Result<&[[u32; node::WIDTH]], IngestError> {
    self.table(&self.nodes, layout::FIELDS_INDEX)
  }

  /// Kind rows, one per value.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn kinds(&self) -> Result<&[[u8; kind::WIDTH]], IngestError> {
    self.table(&self.kinds, layout::FIELDS_KINDS)
  }

  /// Sentence rows.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn sentences(&self) -> Result<&[[u64; sentence::WIDTH]], IngestError> {
    self.table(&self.sentences, layout::SENTENCES)
  }

  /// Segment rows.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn segments(&self) -> Result<&[[i64; segment::WIDTH]], IngestError> {
    self.table(&self.segments, layout::SEGMENTS)
  }

  /// The concatenated dims of every value.
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] if the dims column is not `uint32`.
  pub fn dims(&self) -> Result<&[u32], IngestError> {
    Ok(self.dims.as_slice()?)
  }

  /// The dims of a fields-index row.
  ///
  /// # Errors
  ///
  /// As [`L2File::dims`]; [`IngestError::Layout`] if the row's range lies outside the dims column.
  pub fn dims_of(&self, row: &[u32; node::WIDTH]) -> Result<&[u32], IngestError> {
    let start = row[node::DIMS_START] as usize;
    self
      .dims()?
      .get(start..start.saturating_add(row[node::NDIMS] as usize))
      .ok_or_else(|| self.layout(format!("dims {start}+{} out of range", row[node::NDIMS])))
  }

  /// The bytes of value block `id`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the blocks table is malformed, `id` is out of range, or the block lies
  /// beyond the blob.
  pub fn block(&self, id: u32) -> Result<&[u8], IngestError> {
    let blocks: &[[u64; 2]] = self.table(&self.blocks, layout::FIELDS_BLOCKS)?;
    let [offset, len] = *blocks
      .get(id as usize)
      .ok_or_else(|| self.layout(format!("block {id} out of range")))?;
    let (offset, len) = (to_usize(offset), to_usize(len));
    self
      .blob
      .get(offset..offset.saturating_add(len))
      .ok_or_else(|| self.layout(format!("block {id} ({offset}+{len}) beyond the blob")))
  }

  /// Rows `start..start + rows` of sentence EEG, as little-endian bytes.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg, EEG_CHANNELS, start, rows, layout::EEG)
  }

  /// Rows of own segment EEG, as little-endian bytes.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_own_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg_own, EEG_CHANNELS, start, rows, layout::EEG_OWN)
  }

  /// Rows of eye tracking, as little-endian bytes.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn et_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.et, ET_CHANNELS, start, rows, layout::ET)
  }

  /// An error naming this artifact.
  pub(crate) fn layout(&self, reason: String) -> IngestError {
    IngestError::Layout {
      dir: self.dir.clone(),
      reason,
    }
  }

  fn rows<'a>(
    &'a self,
    npy: &'a Npy,
    width: usize,
    start: u64,
    rows: u64,
    name: &str,
  ) -> Result<&'a [u8], IngestError> {
    let out_of_range = || self.layout(format!("{name} rows {start}+{rows} out of range"));
    let row_bytes = (width * 4) as u64;
    let from = start.checked_mul(row_bytes).ok_or_else(out_of_range)?;
    let to = start
      .checked_add(rows)
      .and_then(|end| end.checked_mul(row_bytes))
      .ok_or_else(out_of_range)?;

    npy.data().get(to_usize(from)..to_usize(to)).ok_or_else(out_of_range)
  }

  fn table<'a, T: NpyDtype, const W: usize>(&self, npy: &'a Npy, name: &str) -> Result<&'a [[T; W]], IngestError>
  where
    [T; W]: bytemuck::Pod,
  {
    if npy.shape().len() != 2 || npy.shape()[1] != W as u64 {
      return Err(self.layout(format!("{name} has shape {:?}, expected (n, {W})", npy.shape())));
    }

    bytemuck::try_cast_slice(npy.as_slice::<T>()?).map_err(|error| self.layout(format!("{name}: {error:?}")))
  }
}

// The blocks table gives the decompressed size, so the blob is read into one allocation of exactly that size: growing
// it by doubling left about one blob of allocator memory behind per file (measured: 101 MB for one digest, 759 MB for
// eight in one process).
fn read_blob(dir: &Path, blocks: &Npy) -> Result<Vec<u8>, IngestError> {
  let layout_error = |reason: String| IngestError::Layout {
    dir: dir.to_path_buf(),
    reason,
  };
  let table: &[u64] = blocks.as_slice()?;
  let size = table
    .as_chunks::<2>()
    .0
    .iter()
    .map(|&[start, len]| start.saturating_add(len))
    .max()
    .unwrap_or(0);
  let path = dir.join(layout::FIELDS_BLOB);
  let mut blob = vec![0; to_usize(size)];
  let mut reader = Blob::open(&path)?;
  reader
    .read_exact(&mut blob)
    .map_err(|source| IngestError::io(&path, source))?;
  if reader.read(&mut [0]).map_err(|source| IngestError::io(&path, source))? != 0 {
    return Err(layout_error(format!(
      "{} holds more than its blocks' {size} bytes",
      layout::FIELDS_BLOB
    )));
  }

  Ok(blob)
}

// Offsets inside one artifact, which is mapped into memory, always fit the address space.
fn to_usize(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}
