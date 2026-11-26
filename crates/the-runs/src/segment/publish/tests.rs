//! A seal compresses its files side by side into the same bytes as one after another, and names the first failure.

use std::fmt::Write as _;
use std::path::Path;

use the_store::Key;

use super::prepare;
use crate::AttemptId;
use crate::event::Why;
use crate::journal::Stretch;
use crate::segment::chain::Attempt;
use crate::segment::{SEGMENT_SCHEMA, SegmentFile};

/// The event lines of the stretch sealed.
const SEAL_LINES: usize = 10_000;

/// The attempts whose lost tails the stretch keeps.
const TAILS: [u32; 2] = [1, 2];

/// A stretch in `dir`: [`SEAL_LINES`] event lines, a few samples and two lost tails.
fn stretch(dir: &Path) -> Result<Stretch, Box<dyn std::error::Error>> {
  let events = dir.join("events.jsonl");
  let system = dir.join("system.jsonl");

  let mut lines = String::new();

  for seq in 0..SEAL_LINES {
    writeln!(
      lines,
      "{{\"seq\":{seq},\"t\":0,\"u\":{seq},\"scalars\":{{\"loss\":{seq}}}}}"
    )?;
  }

  std::fs::write(&events, lines)?;
  std::fs::write(&system, "{\"t\":1}\n{\"t\":2}\n")?;

  let mut lost = Vec::new();

  for number in TAILS {
    let path = dir.join(format!("tail-{number}.jsonl"));
    std::fs::write(&path, format!("{{\"seq\":{number},\"t\":0,\"u\":0}}\n"))?;
    lost.push((number, path));
  }

  Ok(Stretch {
    ordinal: 0,
    events,
    system,
    lost,
    seq: (0, SEAL_LINES as u64 - 1),
    units: (0, SEAL_LINES as u64 - 1),
    why: Why::Cadence,
  })
}

/// The `segment.json` of a stretch of [`SEAL_LINES`] lines.
fn file() -> SegmentFile {
  SegmentFile {
    schema: SEGMENT_SCHEMA.to_owned(),
    run: Key::from(blake3::hash(b"a run")),
    ordinal: 0,
    attempt: Attempt {
      number: 3,
      id: AttemptId::from_bytes([0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
      restored: None,
    },
    seq: (0, SEAL_LINES as u64 - 1),
    units: (0, SEAL_LINES as u64 - 1),
    state: None,
    best: None,
    previous: None,
    why: Why::Cadence,
    lost: TAILS.to_vec(),
  }
}

/// Every file of `dir` with its bytes, by path.
fn files(dir: &Path) -> Result<Vec<(String, Vec<u8>)>, std::io::Error> {
  let mut files = Vec::new();

  for entry in walk(dir)? {
    let name = entry
      .strip_prefix(dir)
      .map_or_else(|_| entry.display().to_string(), |path| path.display().to_string());
    files.push((name, std::fs::read(&entry)?));
  }

  files.sort();

  Ok(files)
}

/// The files under `dir`, at any depth.
fn walk(dir: &Path) -> Result<Vec<std::path::PathBuf>, std::io::Error> {
  let mut found = Vec::new();

  for entry in std::fs::read_dir(dir)? {
    let path = entry?.path();

    if path.is_dir() {
      found.extend(walk(&path)?);
    } else {
      found.push(path);
    }
  }

  Ok(found)
}

#[test]
fn a_parallel_seal_writes_the_same_bytes() -> Result<(), Box<dyn std::error::Error>> {
  let source = tempfile::tempdir()?;
  let stretch = stretch(source.path())?;
  let mut seals = Vec::new();

  for threads in [1, 8] {
    let out = tempfile::tempdir()?;
    let dir = out.path().join("seal");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let entries = pool.install(|| prepare(&dir, &stretch, &file()))?;

    seals.push((entries, files(&dir)?));
  }

  assert_eq!(seals[0], seals[1], "the same entries and bytes on 1 and 8 threads");
  assert_eq!(seals[0].0.len(), 5, "events, system, two tails and segment.json");

  Ok(())
}

#[test]
fn a_failed_compression_reports_the_lowest_file() -> Result<(), Box<dyn std::error::Error>> {
  let source = tempfile::tempdir()?;
  let mut stretch = stretch(source.path())?;

  // A folder where a file should be: it cannot be read. The events come first, the tails after.
  for path in std::iter::once(&stretch.events).chain(stretch.lost.iter().map(|(_, path)| path)) {
    std::fs::remove_file(path)?;
    std::fs::create_dir(path)?;
  }

  stretch.lost.reverse();
  let out = tempfile::tempdir()?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;

  for _ in 0..20 {
    let failed = pool.install(|| prepare(&out.path().join("seal"), &stretch, &file()));

    match failed {
      Err(crate::error::RunsError::Io { path, .. }) => assert_eq!(path, stretch.events),
      other => panic!("expected the events file's failure, got {other:?}"),
    }
  }

  Ok(())
}
