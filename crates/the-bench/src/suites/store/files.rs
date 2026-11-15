//! The file writers and readers: `NpyWriter` and `Npy` for arrays, `BlobWriter` and `Blob` for compressed frames.
//!
//! Nothing here is synced to disk: a write is a copy into the page cache, and a read comes back out of it. So these
//! figures are the cost of the writer or reader itself (hashing, compressing, copying), not of the disk.

use std::io::{Read as _, Write as _};
use std::path::PathBuf;

use rayon::prelude::*;
use the::store::{Blob, BlobWriter, Determinism, FileEntry, Key, Npy, NpyWriter, Outcome, Recipe, Verification};

use super::{KIB, MIB};
use crate::error::{BenchError, check, io};
use crate::measure::Bencher;
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::lazily;

/// The array file every array benchmark writes or reads.
const ARRAY: &str = "array.npy";

/// The blob file every blob benchmark writes or reads.
const FRAME: &str = "frame.zst";

/// An array written once, for the benchmarks that read it.
struct Written {
  /// The folder holding the file; removed when this is dropped.
  _dir: tempfile::TempDir,
  /// The file.
  path: PathBuf,
  /// What its writer reported: its size and the hash made while writing.
  entry: FileEntry,
}

/// The file benchmarks: `npy/*` and `blob/*`.
pub(super) fn benchmarks(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  arrays(suite)?;
  blobs(suite, buffer)
}

/// `npy/*`: an array written in pieces, hashed again, mapped and read.
fn arrays(suite: &mut Suite) -> Result<(), BenchError> {
  let total = suite.sized(256 * MIB, 256 * KIB);

  // A call of 256 KiB or more hashes while it writes; a smaller one hashes, then writes. One piece size for each.
  let large = suite.bytes(MIB);
  let small = &large[..large.len().min(64 * KIB)];

  suite.bench("npy/write/1MiB-pieces", |b| write_pieces(b, &large, total))?;
  suite.bench("npy/write/64KiB-pieces", |b| write_pieces(b, small, total))?;

  // One array for the three benchmarks that read, written by whichever runs first.
  let mut written = None;

  // The work a prehashed entry saves at publication: without it the store hashes the finished file again. Measured
  // through the store itself, which verifies by hashing the way it publishes, so this row follows any change there.
  suite.bench("npy/rehash", |b| {
    let scratch = b.scratch();
    let array = lazily(&mut written, || write(scratch, &large, total))?;
    let (store, key) = holding(scratch, array)?;

    b.throughput_bytes(array.entry.bytes);

    b.try_iter(|| {
      let how = store.verify(&key, true)?;
      check(how == Verification::Hashed, "the file is hashed again")?;

      Ok(how)
    })
  })?;

  suite.bench("npy/open", |b| {
    let scratch = b.scratch();
    let array = lazily(&mut written, || write(scratch, &large, total))?;

    b.try_iter(|| Ok(Npy::open(&array.path)?))
  })?;

  suite.bench("npy/read", |b| {
    let scratch = b.scratch();
    let array = lazily(&mut written, || write(scratch, &large, total))?;

    b.throughput_bytes(array.entry.bytes);

    b.try_iter(|| {
      let npy = Npy::open(&array.path)?;
      let sum: u64 = npy.as_slice::<u8>()?.iter().map(|&byte| u64::from(byte)).sum();

      Ok(sum)
    })
  })
}

/// Measures streaming `total` bytes through an `NpyWriter`, `piece` at a time: written and hashed in one pass.
fn write_pieces(b: &mut Bencher<'_>, piece: &[u8], total: usize) -> Result<(), BenchError> {
  let dir = b.scratch_dir()?;
  let pieces = (total / piece.len().max(1)).max(1);

  b.throughput_bytes((pieces * piece.len()) as u64);

  // Each iteration writes the same path again, so the folder never holds more than one array.
  b.try_iter(|| {
    let mut writer = NpyWriter::<u8>::create(dir.path(), ARRAY, &[])?;

    for _ in 0..pieces {
      writer.write(piece)?;
    }

    Ok(writer.finish()?)
  })
}

/// Writes one array of about `total` bytes into a scratch folder, `piece` at a time.
fn write(scratch: &Scratch, piece: &[u8], total: usize) -> Result<Written, BenchError> {
  let dir = scratch.dir()?;
  let mut writer = NpyWriter::<u8>::create(dir.path(), ARRAY, &[])?;

  for _ in 0..(total / piece.len().max(1)).max(1) {
    writer.write(piece)?;
  }

  Ok(Written {
    path: dir.path().join(ARRAY),
    entry: writer.finish()?,
    _dir: dir,
  })
}

/// A scratch store holding `array` as an artifact of one file, published with the entry its writer made, and the
/// artifact's key.
fn holding(scratch: &Scratch, array: &Written) -> Result<(ScratchStore, Key), BenchError> {
  let store = scratch.store()?;
  let recipe =
    Recipe::new("bench.rehash", super::producer()).params(&serde_json::json!({ "bytes": array.entry.bytes }))?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    std::fs::copy(&array.path, dir.join(ARRAY))?;

    Ok(vec![FileEntry {
      path: ARRAY.to_owned(),
      ..array.entry.clone()
    }])
  })?;

  check(outcome == Outcome::Created, "a fresh store holds nothing yet")?;

  check(
    artifact
      .manifest
      .files
      .iter()
      .map(|file| file.blake3)
      .eq([array.entry.blake3]),
    "the store keeps the hash made while writing",
  )?;

  Ok((store, artifact.key()))
}

/// `blob/*`: a zstd frame written and read, of bytes that do not compress and of bytes that do.
fn blobs(suite: &mut Suite, random: &[u8]) -> Result<(), BenchError> {
  for variant in ["random", "compressible"] {
    // Sixteen values per byte: half the entropy of the random bytes, so zstd has something to find.
    let masked: Vec<u8>;

    let data: &[u8] = if variant == "random" {
      random
    } else {
      masked = random.par_iter().map(|byte| byte & 0x0F).collect();
      &masked
    };

    suite.bench(&format!("blob/write/{variant}"), |b| {
      let dir = b.scratch_dir()?;

      b.throughput_bytes(data.len() as u64);

      b.try_iter(|| {
        let mut writer = BlobWriter::create(dir.path(), FRAME)?;
        writer.write_all(data).map_err(io(dir.path()))?;

        Ok(writer.finish()?)
      })
    })?;

    suite.bench(&format!("blob/read/{variant}"), |b| {
      let dir = b.scratch_dir()?;
      let path = dir.path().join(FRAME);

      let mut writer = BlobWriter::create(dir.path(), FRAME)?;
      writer.write_all(data).map_err(io(&path))?;
      writer.finish()?;

      // One buffer for every iteration: the reader is measured, not the allocator.
      let mut back = Vec::with_capacity(data.len());

      b.throughput_bytes(data.len() as u64);

      b.try_iter(|| {
        back.clear();

        Blob::open(&path)?.read_to_end(&mut back).map_err(io(&path))?;

        check(back.len() == data.len(), "the frame gives back every byte written")?;

        Ok(back.len())
      })
    })?;
  }

  Ok(())
}
