//! Reads value blocks: each zstd frame is decompressed on first use, into one allocation, and kept.

use std::io::ErrorKind;
use std::path::Path;

use the_adapter::IngestError;
use the_store::{Blob, StoreError};

use super::{L2File, to_usize};
use crate::zuco::layout::{Frame, block};

impl L2File {
  /// The bytes of value block `id`, decompressing its frame on first use.
  ///
  /// `id` is a fields-index row's `REF` (or `AUX`, for a complex value's imaginary part) when its source is
  /// [`Source::Block`](crate::zuco::layout::Source::Block).
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if `id` is out of range, the block names an unknown frame or lies beyond it, or the
  /// frame holds more bytes than its blocks; [`IngestError::Store`] or [`IngestError::Io`] if the frame cannot be
  /// read.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::layout::{Source, kind, node};
  /// use the_data::zuco::testing::{parsed, structure, text};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let l2 = parsed(&ZUCO1, &structure(&["content"], vec![vec![text("Hi")]]), work.path())?;
  ///
  /// // The only value stored as a block is the text: two UTF-16 code units.
  /// let stored = l2.nodes().iter().zip(l2.kinds()).find(|(_, kinds)| kinds[kind::SOURCE] == Source::Block as u8);
  /// let (row, _) = stored.ok_or("no block")?;
  /// assert_eq!(l2.block(row[node::REF])?, [b'H', 0, b'i', 0]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn block(&self, id: u32) -> Result<&[u8], IngestError> {
    let row = self
      .blocks()
      .get(id as usize)
      .ok_or_else(|| self.layout(format!("block {id} out of range")))?;

    let frame = Frame::from_code(row[block::FRAME])
      .ok_or_else(|| self.layout(format!("block {id} names frame {}", row[block::FRAME])))?;

    let (offset, len) = (to_usize(row[block::OFFSET]), to_usize(row[block::BYTES]));

    self
      .frame(frame)?
      .get(offset..offset.saturating_add(len))
      .ok_or_else(|| self.layout(format!("block {id} ({offset}+{len}) beyond {}", frame.path())))
  }

  /// Whether `frame` has been decompressed: a reader that never touched one of its blocks leaves it on disk.
  #[must_use]
  pub fn is_inflated(&self, frame: Frame) -> bool {
    self.frames[frame as usize].get().is_some()
  }

  // Threads that meet a frame nobody has read yet each decompress it, and all but one copy is dropped. One such race
  // is harmless; a pool of readers would hold one copy of the frame per thread until the race ends.
  /// Decompresses `frame` now, unless it already is: call it before sharing the artifact between threads that read
  /// the frame's blocks, so the frame is read once and not once per thread.
  ///
  /// # Errors
  ///
  /// As [`block`](Self::block) for a frame that cannot be read or holds more bytes than its blocks.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::layout::Frame;
  /// use the_data::zuco::testing::{one_sentence, parsed};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let l2 = parsed(&ZUCO1, &one_sentence("Hi", 2), work.path())?;
  /// assert!(!l2.is_inflated(Frame::Small));
  ///
  /// l2.inflate(Frame::Small)?;
  /// assert!(l2.is_inflated(Frame::Small) && !l2.is_inflated(Frame::Bulk));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn inflate(&self, frame: Frame) -> Result<(), IngestError> {
    self.frame(frame).map(|_| ())
  }

  /// Whether any block is stored in `frame`: a frame without blocks is never read.
  pub(crate) fn has_blocks(&self, frame: Frame) -> bool {
    self.blocks().iter().any(|row| row[block::FRAME] == frame as u64)
  }

  /// `frame`'s decompressed bytes, read on first use and kept.
  fn frame(&self, frame: Frame) -> Result<&[u8], IngestError> {
    let cell = &self.frames[frame as usize];

    if let Some(bytes) = cell.get() {
      return Ok(bytes);
    }

    // Two threads racing here both read the frame; the loser's copy is dropped.
    let bytes = read_frame(&self.dir, frame, self.blocks())?;

    Ok(cell.get_or_init(|| bytes))
  }
}

// The blocks table gives the decompressed size, so a frame is read into one allocation of exactly that size: growing
// it by doubling left about one blob of allocator memory behind per file (measured: 101 MB for one digest, 759 MB for
// eight in one process).
/// Decompresses `frame` of the artifact in `dir`, checking it holds exactly the bytes its rows of `blocks` cover.
fn read_frame(dir: &Path, frame: Frame, blocks: &[[u64; block::WIDTH]]) -> Result<Vec<u8>, IngestError> {
  let layout_error = |reason: String| IngestError::Layout {
    dir: dir.to_path_buf(),
    reason,
  };

  let size = blocks
    .iter()
    .filter(|row| row[block::FRAME] == frame as u64)
    .map(|row| row[block::OFFSET].saturating_add(row[block::BYTES]))
    .max()
    .unwrap_or(0);

  let path = dir.join(frame.path());

  // The store tells a frame that is too long (invalid data) from one that is too short (an early end).
  Blob::read_exact_len(&path, to_usize(size)).map_err(|error| match error {
    StoreError::Io { source, .. } if source.kind() == ErrorKind::InvalidData => {
      layout_error(format!("{} holds more than its blocks' {size} bytes", frame.path()))
    }
    StoreError::Io { path, source } if source.kind() == ErrorKind::UnexpectedEof => IngestError::io(&path, source),
    other => other.into(),
  })
}
