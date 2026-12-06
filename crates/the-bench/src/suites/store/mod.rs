//! The `store` suite: the content-addressed store, from a hash to a garbage collection.
//!
//! | Benchmarks | What one iteration does |
//! |---|---|
//! | `blake3/*` | hashes a buffer on one core, and on all of them |
//! | `recipe/key/*` | computes a recipe's key, with small and with large parameters |
//! | `cancel/wake` | one cancel wakes 64 threads blocked in `wait()`; it ends when all 64 have returned |
//! | `cancel/child-fanout` | one cancel of a root fires its 1,000 children; every child is seen cancelled |
//! | `get-or-create/hit` | asks for an artifact the store already holds |
//! | `get-or-create/contended` | has every rayon thread ask for one missing artifact at once: one makes it |
//! | `publish/<shape>/plain` | publishes a new artifact whose files the store hashes |
//! | `publish/<shape>/prehashed` | publishes a new artifact whose files were hashed as they were written |
//! | `verify/*` | verifies an artifact by hashing every file, and by trusting its stamp |
//! | `npy/*` | writes an array in large and in small pieces, hashes it again, maps it, reads it |
//! | `blob/*` | writes and reads a zstd frame of random and of compressible bytes |
//! | `fingerprint/*` | fingerprints source files the store has never seen, and ones it has |
//! | `manifest/*` | reads and validates a manifest of one file, and of many |
//! | `scan/*`, `status/*`, `gc/dry-run/*` | walks a store of many small artifacts |
//! | `gc/apply/*` | collects that store for real, removing every artifact no pin reaches |
//! | `tier/*` | the remote tier behind the counting slow tier: a remote hit, a create, many creates, a push, an open, a publish; with the `fixtures` feature |
//! | `tier/create-many/16/publisher-on` | the 16 small creates of `tier/create-many/16` with a background publisher; ends when the 16th create returns |
//! | `tier/create-many/16/publisher-on+flush` | the same, then `flush_uploads`; ends when the flush returns, every upload on the tier |
//!
//! Every publication goes into a scratch store of its own and must come back as `Created`; every hit must come back
//! as `Hit`. So no figure here is a cache hit measured as work, or the other way round.
//!
//! Array and blob writes are not synced: they measure the writer and the page cache. A publication is synced, as
//! the store always does.

mod cancel;
mod files;
mod hashing;
mod publish;
#[cfg(feature = "fixtures")]
mod publisher;
mod sources;
#[cfg(feature = "fixtures")]
mod tier;
mod upkeep;

use the::store::Producer;

use crate::error::BenchError;
use crate::suite::Suite;

/// One mebibyte, in bytes.
const MIB: usize = 1 << 20;

/// One kibibyte, in bytes.
const KIB: usize = 1 << 10;

/// Runs the store suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: the store refuses an operation, or a result is not what the
/// benchmark must measure (a publication that was a hit, say).
pub fn store(suite: &mut Suite) -> Result<(), BenchError> {
  // One buffer for every benchmark that hashes, publishes or compresses random bytes.
  let buffer = suite.bytes(64 * MIB);

  hashing::benchmarks(suite, &buffer)?;
  cancel::benchmarks(suite)?;
  publish::benchmarks(suite, &buffer)?;
  files::benchmarks(suite, &buffer)?;
  sources::benchmarks(suite)?;

  #[cfg(feature = "fixtures")]
  tier::benchmarks(suite, &buffer)?;

  #[cfg(feature = "fixtures")]
  publisher::benchmarks(suite, &buffer)?;

  upkeep::benchmarks(suite)
}

/// The producer of every artifact this suite publishes into its scratch stores.
fn producer() -> Producer {
  the::store::producer!("the-bench/store-suite", 1)
}

// Windows of one shared buffer, spread evenly and moved by an odd step each turn: the files of one artifact differ
// from each other, and from the files of the turn before, without a copy.
/// The bytes of file `file` (of `files`, each `bytes` long) in turn `turn`, cut from `buffer`.
fn window(buffer: &[u8], file: usize, files: usize, bytes: usize, turn: usize) -> &[u8] {
  let bytes = bytes.min(buffer.len());
  let room = buffer.len() - bytes;
  let start = (file * (room / files.max(1)) + turn * 4099) % (room + 1);

  &buffer[start..start + bytes]
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_files_of_an_artifact_differ_from_each_other_and_from_the_turn_before() {
    let buffer = crate::random_bytes(64 * KIB);
    let (files, bytes) = (12, 4 * KIB);

    let mut seen = std::collections::HashSet::new();

    for turn in 0..3 {
      for file in 0..files {
        let piece = window(&buffer, file, files, bytes, turn);

        assert_eq!(piece.len(), bytes);

        assert!(
          seen.insert(piece.to_vec()),
          "turn {turn} file {file} repeats an earlier file"
        );
      }
    }
  }

  #[test]
  fn a_window_never_leaves_its_buffer_however_small_it_is() {
    let buffer = crate::random_bytes(100);

    assert_eq!(window(&buffer, 0, 1, 100, 7), &buffer[..]);

    assert_eq!(
      window(&buffer, 3, 4, 1000, 7).len(),
      100,
      "a file longer than the buffer is the buffer"
    );

    assert_eq!(window(&[], 0, 0, 10, 0), &[] as &[u8]);
  }
}
