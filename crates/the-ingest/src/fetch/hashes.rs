//! The two hashes of a download, fed from the same bytes: the SHA-256 the host publishes and the BLAKE3 the store
//! keys the file by.
//!
//! Both can be saved after any whole number of blocks and picked up from there ([`Hashes::saved`],
//! [`Hashes::resume`]), so a download that resumes hashes only the bytes that follow the saved state.

use blake3::hazmat::{ChainingValue, HasherExt as _, Mode, merge_subtrees_non_root, merge_subtrees_root};
use serde::{Deserialize, Serialize};
use sha2::digest::common::hazmat::{SerializableState as _, SerializedState};
use sha2::{Digest, Sha256};
use the_store::Key;

/// Bytes read from the network before they are written and hashed in one piece.
pub(super) const CHUNK: usize = 1 << 20;

// BLAKE3 hashes its input as a binary tree of 1024-byte chunks, and a subtree can be hashed on its own only if it
// starts at a multiple of its own (power of two) size. One block is one such subtree, as large as a piece read from
// the network, so a download hashed piece by piece closes one block per piece.
/// The stretch of a download hashed as one BLAKE3 subtree, in bytes; a saved state covers a whole number of them.
pub(super) const BLOCK: u64 = 1 << 20;

// Measured on 1 GiB in 1 MiB pieces (release, 10-core Mac under a load average near 20, six rounds): BLAKE3 then
// SHA-256 took 1.31-2.00 s, the two side by side 0.81-1.49 s. A join costs more than hashing a few KiB, so small
// pieces (a slow link, the end of a file) stay on one core. Inside a fetch every thread of the pool is a download, so
// the second hash runs on another core only while one of them waits for nothing.
/// The smallest piece whose two hashes run side by side.
pub(super) const JOIN_HASHES: usize = 256 << 10;

/// The format of a saved state; a state of another format is not used.
const SAVED_VERSION: u32 = 1;

// BLAKE3's own incremental hasher keeps a stack of subtree hashes and cannot be saved. This keeps the same stack one
// level up, over blocks instead of chunks, where the public API can hash a subtree and merge two. A block is closed
// only when a byte follows it: a subtree that turns out to be the whole input must be hashed as the root, which
// cannot be undone once it was hashed as an inner node.
/// BLAKE3 of a stream, as a tree over whole blocks whose state between two blocks is a short stack of hashes.
struct Tree {
  /// The size of a block in bytes: a power of two, at least 1024.
  block: u64,
  /// The hashes of the closed subtrees, leftmost (largest) first: one per set bit of `closed`.
  stack: Vec<ChainingValue>,
  /// Whole blocks closed so far.
  closed: u64,
  /// The open block, hashed from offset `closed * block`.
  open: blake3::Hasher,
  /// Bytes in the open block: at most `block`, and more than none whenever a block is closed and a byte followed.
  filled: u64,
}

impl Tree {
  /// A tree that has hashed nothing.
  fn new(block: u64) -> Self {
    Self {
      block,
      stack: Vec::new(),
      closed: 0,
      open: blake3::Hasher::new(),
      filled: 0,
    }
  }

  /// A tree that has hashed `closed` whole blocks, whose subtrees hash to `stack`.
  ///
  /// `None` if the stack is not what that many blocks leave.
  fn resume(block: u64, closed: u64, stack: Vec<ChainingValue>) -> Option<Self> {
    if stack.len() != closed.count_ones() as usize {
      return None;
    }

    Some(Self {
      open: Self::block_at(closed.checked_mul(block)?),
      block,
      stack,
      closed,
      filled: 0,
    })
  }

  /// A hasher for the block that starts at byte `offset` of the stream.
  fn block_at(offset: u64) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.set_input_offset(offset);

    hasher
  }

  /// How many more bytes the open block takes.
  fn room(&self) -> u64 {
    self.block - self.filled
  }

  /// Hashes `piece` into the open block; the caller keeps it within [`Tree::room`].
  fn feed(&mut self, piece: &[u8]) {
    self.open.update(piece);
    self.filled += piece.len() as u64;
  }

  /// Closes the full open block, which a byte is known to follow, and opens the next.
  fn close(&mut self) {
    let mut subtree = self.open.finalize_non_root();
    self.closed += 1;

    // Two subtrees of one size are the children of one parent: after each merge the stack holds one subtree per set
    // bit of the count, as a binary counter holds one digit per power of two.
    let mut count = self.closed;

    while count & 1 == 0 {
      let Some(left) = self.stack.pop() else { break };

      subtree = merge_subtrees_non_root(&left, &subtree, Mode::Hash);
      count >>= 1;
    }

    self.stack.push(subtree);
    self.open = Self::block_at(self.closed * self.block);
    self.filled = 0;
  }

  /// The BLAKE3 of everything fed.
  ///
  /// `None` for a resumed tree of one closed subtree that was fed nothing since: that subtree is then the whole
  /// input, and was hashed as an inner node.
  fn finish(&self) -> Option<blake3::Hash> {
    if self.closed == 0 {
      return Some(self.open.finalize());
    }

    // From the right: the open block if it holds anything, then the stack from its top.
    let open = (self.filled > 0).then(|| self.open.finalize_non_root());
    let mut subtrees = open.into_iter().chain(self.stack.iter().rev().copied()).peekable();
    let mut right = subtrees.next()?;

    loop {
      let left = subtrees.next()?;

      // The last merge joins the two children of the root.
      if subtrees.peek().is_none() {
        return Some(merge_subtrees_root(&left, &right, Mode::Hash));
      }

      right = merge_subtrees_non_root(&left, &right, Mode::Hash);
    }
  }
}

/// The hashes of the first [`Saved::bytes`] bytes of a download: what [`Hashes::resume`] continues from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Saved {
  /// The format of this state.
  version: u32,
  /// The block size the BLAKE3 subtrees were hashed in.
  block: u64,
  /// How many bytes the state covers: a whole number of blocks, and at least one more byte followed them.
  pub(super) bytes: u64,
  /// The SHA-256 state after those bytes.
  sha256: Vec<u8>,
  /// The BLAKE3 hashes of the closed subtrees, leftmost first.
  blake3: Vec<Key>,
}

/// The BLAKE3 and SHA-256 of one download, fed from the same bytes, and how many bytes they cover.
pub(super) struct Hashes {
  /// The fingerprint the store keys the file by.
  blake3: Tree,
  /// The checksum the host publishes.
  sha256: Sha256,
  /// `sha256` as it was at the end of the last closed block: the SHA-256 half of a saved state.
  boundary: Sha256,
  /// Bytes hashed so far: the length of the partial file they describe.
  pub(super) bytes: u64,
}

impl Hashes {
  /// Hashes of no bytes.
  pub(super) fn new() -> Self {
    Self::sized(BLOCK)
  }

  /// Hashes of no bytes, whose BLAKE3 is hashed in blocks of `block` bytes (a power of two, at least 1024).
  pub(super) fn sized(block: u64) -> Self {
    Self {
      blake3: Tree::new(block),
      sha256: Sha256::new(),
      boundary: Sha256::new(),
      bytes: 0,
    }
  }

  /// Feeds `data` to both hashes, side by side on two cores when a piece is large enough to pay for it.
  pub(super) fn update(&mut self, mut data: &[u8]) {
    while !data.is_empty() {
      // A byte follows the full block: it is closed, and the hashes as they are now can be saved.
      if self.blake3.room() == 0 {
        self.blake3.close();
        self.boundary = self.sha256.clone();
      }

      let room = usize::try_from(self.blake3.room()).unwrap_or(usize::MAX);
      let (piece, rest) = data.split_at(data.len().min(room));

      if piece.len() >= JOIN_HASHES {
        let (blake3, sha256) = (&mut self.blake3, &mut self.sha256);
        rayon::join(|| blake3.feed(piece), || sha256.update(piece));
      } else {
        self.blake3.feed(piece);
        self.sha256.update(piece);
      }

      self.bytes += piece.len() as u64;
      data = rest;
    }
  }

  /// How many bytes [`Hashes::saved`] covers now: the blocks closed so far.
  pub(super) fn aligned(&self) -> u64 {
    self.blake3.closed * self.blake3.block
  }

  /// The hashes of the first [`Hashes::aligned`] bytes, to save; `None` before the first block is closed.
  pub(super) fn saved(&self) -> Option<Saved> {
    if self.blake3.closed == 0 {
      return None;
    }

    Some(Saved {
      version: SAVED_VERSION,
      block: self.blake3.block,
      bytes: self.aligned(),
      sha256: self.boundary.serialize().to_vec(),
      blake3: self.blake3.stack.iter().copied().map(Key::from_bytes).collect(),
    })
  }

  /// The hashes `saved` describes, ready for the bytes that follow them.
  ///
  /// `None` if the state is of another format or block size, or does not hold together.
  pub(super) fn resume(saved: &Saved, block: u64) -> Option<Self> {
    if saved.version != SAVED_VERSION || saved.block != block || saved.bytes == 0 || !saved.bytes.is_multiple_of(block)
    {
      return None;
    }

    let stack = saved.blake3.iter().map(|hash| *hash.as_bytes()).collect();
    let state = SerializedState::<Sha256>::try_from(saved.sha256.as_slice()).ok()?;
    let sha256 = Sha256::deserialize(&state).ok()?;

    Some(Self {
      blake3: Tree::resume(block, saved.bytes / block, stack)?,
      boundary: sha256.clone(),
      sha256,
      bytes: saved.bytes,
    })
  }

  /// The BLAKE3 of every byte fed and their SHA-256 in lowercase hexadecimal.
  ///
  /// `None` only for hashes resumed from a saved state and fed nothing since: a state is saved once a byte followed
  /// it, so one that nothing follows describes no file.
  pub(super) fn finish(&self) -> Option<(Key, String)> {
    let blake3 = self.blake3.finish()?;

    Some((Key::from(blake3), hex(&self.sha256.clone().finalize())))
  }
}

/// `bytes` as lowercase hexadecimal, two digits per byte: how a digest is written beside a published checksum.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ingest::fetch::hex(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
/// ```
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
  use std::fmt::Write as _;

  bytes
    .iter()
    .fold(String::with_capacity(bytes.len() * 2), |mut text, b| {
      let _ = write!(text, "{b:02x}");
      text
    })
}
