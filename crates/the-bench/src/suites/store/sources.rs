//! Source fingerprints: hashing files outside the store once, and knowing them afterwards.
//!
//! A miss reads and hashes every byte, so its figure is a byte rate. A hit reads nothing but the file's metadata and
//! one small cache entry, so its figure is a rate of files. A miss is always measured in a fresh scratch store, which
//! knows no source: a store that had seen the files before would turn the miss into a hit without saying so.

use std::io::BufReader;
use std::path::PathBuf;

use rayon::prelude::*;

use super::{KIB, MIB};
use crate::error::{BenchError, check, io};
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::lazily;

/// How many source files are fingerprinted.
const FILES: usize = 8;

/// The source files, written once for every fingerprint benchmark.
struct Sources {
  /// The folder holding the files; removed when this is dropped.
  _dir: tempfile::TempDir,
  /// The files.
  paths: Vec<PathBuf>,
  /// Their sizes summed, in bytes.
  bytes: u64,
}

/// The fingerprint benchmarks: `fingerprint/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let file_bytes = suite.sized(8 * MIB, 8 * KIB);

  // The files are written by the first of these benchmarks that runs.
  let mut sources = None;

  suite.bench("fingerprint/miss", |b| {
    let scratch = b.scratch();
    let sources = lazily(&mut sources, || write(scratch, file_bytes))?;

    b.throughput_bytes(sources.bytes);

    b.try_iter_with_setup(
      || unseen(scratch, sources),
      |store| {
        for path in &sources.paths {
          store.fingerprint(path)?;
        }

        Ok(store)
      },
    )
  })?;

  suite.bench("fingerprint/miss/parallel", |b| {
    let scratch = b.scratch();
    let sources = lazily(&mut sources, || write(scratch, file_bytes))?;

    b.throughput_bytes(sources.bytes);

    b.try_iter_with_setup(
      || unseen(scratch, sources),
      |store| {
        sources
          .paths
          .par_iter()
          .try_for_each(|path| store.fingerprint(path).map(drop))?;

        Ok(store)
      },
    )
  })?;

  // The path the ingest engine takes: one pass that feeds the parser and the hasher.
  suite.bench("fingerprint/open-source", |b| {
    let scratch = b.scratch();
    let sources = lazily(&mut sources, || write(scratch, file_bytes))?;

    b.throughput_bytes(sources.bytes);

    b.try_iter_with_setup(
      || unseen(scratch, sources),
      |store| {
        for path in &sources.paths {
          let mut reader = BufReader::with_capacity(MIB, store.open_source(path)?);
          std::io::copy(&mut reader, &mut std::io::sink()).map_err(io(path))?;

          reader.into_inner().finish()?;
        }

        Ok(store)
      },
    )
  })?;

  suite.bench("fingerprint/hit", |b| {
    let scratch = b.scratch();
    let sources = lazily(&mut sources, || write(scratch, file_bytes))?;
    let store = scratch.store()?;

    for path in &sources.paths {
      store.fingerprint(path)?;

      check(
        store.cached_fingerprint(path)?.is_some(),
        "a fingerprinted source is known from then on",
      )?;
    }

    b.throughput_items(sources.paths.len() as u64);

    b.try_iter(|| {
      for path in &sources.paths {
        store.fingerprint(path)?;
      }

      Ok(())
    })
  })
}

/// Writes the source files into a scratch folder: [`FILES`] files of `file_bytes` bytes, each with its own bytes.
fn write(scratch: &Scratch, file_bytes: usize) -> Result<Sources, BenchError> {
  let dir = scratch.dir()?;
  let data = crate::random_bytes(FILES * file_bytes);
  let mut paths = Vec::with_capacity(FILES);

  for (index, contents) in data.chunks(file_bytes.max(1)).enumerate() {
    let path = dir.path().join(format!("source-{index:02}.bin"));
    std::fs::write(&path, contents).map_err(io(&path))?;

    paths.push(path);
  }

  Ok(Sources {
    _dir: dir,
    paths,
    bytes: data.len() as u64,
  })
}

/// A fresh scratch store, checked to know none of the sources: whatever it fingerprints next is a miss.
fn unseen(scratch: &Scratch, sources: &Sources) -> Result<ScratchStore, BenchError> {
  let store = scratch.store()?;

  for path in &sources.paths {
    check(
      store.cached_fingerprint(path)?.is_none(),
      "a fresh store has never seen the source",
    )?;
  }

  Ok(store)
}
