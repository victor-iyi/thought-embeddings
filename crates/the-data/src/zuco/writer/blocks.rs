//! Value blocks: every non-sample value's bytes, stored once per zstd frame and found again by their bytes or their
//! hash.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::io::Write as _;
use std::path::Path;

use the_adapter::IngestError;
use the_store::{BlobWriter, StoreError};

use super::L2Writer;
use crate::zuco::dense;
use crate::zuco::layout::{Frame, block};

/// One zstd frame of value blocks being written, with its dedup maps.
pub(super) struct FrameWriter {
  /// The frame's compressed stream.
  pub(super) blob: BlobWriter,
  /// Decompressed bytes written so far: the next block's offset.
  pub(super) len: u64,
  /// Block id of every short block, by its bytes.
  short: HashMap<ShortBlock, u32>,
  /// Block id of every longer block, by the BLAKE3 hash of its bytes.
  long: HashMap<[u8; 32], u32>,
}

impl FrameWriter {
  /// Starts `frame`'s file in `dir`, empty.
  pub(super) fn create(dir: &Path, frame: Frame) -> Result<Self, StoreError> {
    Ok(Self {
      blob: BlobWriter::create(dir, frame.path())?,
      len: 0,
      short: HashMap::new(),
      long: HashMap::new(),
    })
  }
}

// Most blocks are scalars and short texts: comparing at most 64 bytes is as exact as a BLAKE3 key and skips hashing
// them, so only longer blocks are keyed by their hash. Either key partitions blocks the same way (barring a BLAKE3
// collision), so the ids and blob bytes are unchanged.
/// The longest block deduplicated by its bytes rather than by their BLAKE3 hash.
const SHORT_BLOCK: usize = 64;

/// A block of at most [`SHORT_BLOCK`] bytes, kept inline as a map key.
#[derive(Clone, Copy, Eq)]
struct ShortBlock {
  /// Bytes used in `bytes`.
  len: u8,
  /// The block's bytes, then zeros.
  bytes: [u8; SHORT_BLOCK],
}

impl ShortBlock {
  /// The block's bytes.
  fn bytes(&self) -> &[u8] {
    &self.bytes[..usize::from(self.len)]
  }
}

impl PartialEq for ShortBlock {
  fn eq(&self, other: &Self) -> bool {
    self.bytes() == other.bytes()
  }
}

impl Hash for ShortBlock {
  fn hash<H: Hasher>(&self, state: &mut H) {
    self.bytes().hash(state);
  }
}

/// How a block is looked up among the blocks already stored in its frame.
enum BlockKey {
  /// By its bytes: a block of at most [`SHORT_BLOCK`] bytes.
  Short(ShortBlock),
  /// By the BLAKE3 hash of its bytes.
  Long([u8; 32]),
}

impl BlockKey {
  /// The key of a block of `bytes`.
  fn of(bytes: &[u8]) -> Self {
    match u8::try_from(bytes.len()) {
      Ok(len) if bytes.len() <= SHORT_BLOCK => {
        let mut short = ShortBlock {
          len,
          bytes: [0; SHORT_BLOCK],
        };

        short.bytes[..bytes.len()].copy_from_slice(bytes);

        Self::Short(short)
      }
      _ => Self::Long(*blake3::hash(bytes).as_bytes()),
    }
  }
}

impl L2Writer {
  /// Stores `bytes` as a block of `frame`, once per frame: identical bytes in the same frame share one block (a
  /// short block is compared by its bytes, a longer one by their BLAKE3). Returns the block id.
  pub(super) fn block(&mut self, bytes: &[u8], frame: Frame) -> Result<u32, IngestError> {
    self.block_values += 1;
    self.block_bytes += bytes.len() as u64;

    let writer = &mut self.frames[frame as usize];
    // Keyed here, one value at a time: most blocks are scalars and short texts, too small to pay for a hand-off to
    // another thread.
    let key = BlockKey::of(bytes);

    let known = match &key {
      BlockKey::Short(short) => writer.short.get(short),
      BlockKey::Long(hash) => writer.long.get(hash),
    };

    if let Some(&id) = known {
      return Ok(id);
    }

    let id = dense(self.blocks.len());

    writer
      .blob
      .write_all(bytes)
      .map_err(|source| IngestError::io(self.dir.join(frame.path()), source))?;

    let mut row = [0; block::WIDTH];
    row[block::OFFSET] = writer.len;
    row[block::BYTES] = bytes.len() as u64;
    row[block::FRAME] = frame as u64;
    self.blocks.push(row)?;
    writer.len += bytes.len() as u64;

    match key {
      BlockKey::Short(short) => writer.short.insert(short, id),
      BlockKey::Long(hash) => writer.long.insert(hash, id),
    };

    Ok(id)
  }
}

#[cfg(test)]
mod tests {
  use the_adapter::samples::Precision;

  use super::*;
  use crate::support::TestResult;
  use crate::zuco::layout::VARIABLE;

  #[test]
  fn blocks_share_an_id_exactly_when_their_bytes_and_frame_match_on_both_sides_of_the_short_limit() -> TestResult {
    let work = tempfile::tempdir()?;
    let mut writer = L2Writer::create(work.path(), VARIABLE, &[1, 0].into(), &[], Precision::Single)?;
    let short = [7_u8; SHORT_BLOCK];
    let long = [7_u8; SHORT_BLOCK + 1];
    let mut prefix = short;
    prefix[SHORT_BLOCK - 1] = 8;

    let ids = [
      writer.block(&short, Frame::Small)?,
      writer.block(&short, Frame::Small)?,
      writer.block(&short[..1], Frame::Small)?,
      writer.block(&short, Frame::Bulk)?,
      writer.block(&long, Frame::Bulk)?,
      writer.block(&long, Frame::Bulk)?,
      writer.block(&prefix, Frame::Small)?,
      writer.block(&[], Frame::Small)?,
      writer.block(&[], Frame::Small)?,
    ];

    assert_eq!(ids, [0, 0, 1, 2, 3, 3, 4, 5, 5]);

    let report = writer.finish()?.report;

    assert_eq!(
      (report.blocks.values, report.blocks.unique),
      (9, 6),
      "every value counted, each distinct block once"
    );

    assert_eq!(report.blocks.small_unique_bytes, (SHORT_BLOCK + 1 + SHORT_BLOCK) as u64);

    Ok(())
  }
}
