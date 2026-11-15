//! Unit tests of the hashing writers: each gives the plain BLAKE3 of the bytes and passes on exactly those bytes,
//! however the bytes are split, and never holds more than one step.

use proptest::prelude::*;

use super::steps::STEP;
use super::*;
use crate::testing::{TestResult, bytes};

/// A header the size the header-last hasher expects.
fn header() -> [u8; HEADER_LEN] {
  let mut header = [0_u8; HEADER_LEN];
  header[..6].copy_from_slice(b"\x93NUMPY");

  header
}

/// `header ++ body`, as the file holds them.
fn whole(header: &[u8], body: &[u8]) -> Vec<u8> {
  [header, body].concat()
}

#[test]
fn header_last_hash_equals_the_plain_hash_of_the_whole_file_and_the_body_passes_through() -> io::Result<()> {
  let header = header();

  let lengths = [
    0,
    1,
    1023,
    1024,
    1025,
    4095,
    4096,
    4097,
    8192,
    12_288,
    12_289,
    28_672,
    61_440,
    61_441,
    100_000,
    (1 << 21) + 4096 * 3 + 5,
    // Reaches the [8 MiB, 16 MiB) region, where whole multi-step runs hash in place on every core.
    (9 << 20) + 77,
  ];

  for len in lengths {
    let body = bytes(len);

    for step in [1, 7, 1000, 4096, 65_536, 65_537, 1_050_000, usize::MAX] {
      if (step == 1 && len > 20_000) || (step < 4096 && len > 1 << 22) {
        continue;
      }

      let mut hasher = HeaderLastHasher::new();
      let mut written = Vec::with_capacity(len);

      for piece in body.chunks(step.min(len.max(1))) {
        hasher.update_through(piece, &mut written)?;
      }

      let key = hasher.finish(&header, &mut written)?;

      assert_eq!(
        key,
        Key::from(blake3::hash(&whole(&header, &body))),
        "len {len}, step {step}"
      );

      assert!(
        written == body,
        "len {len}, step {step}: the bytes written are the body"
      );
    }
  }

  Ok(())
}

/// A writer that records the size of every write it is given.
#[derive(Default)]
struct Sizes {
  writes: Vec<usize>,
}

impl Write for Sizes {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.writes.push(buf.len());

    Ok(buf.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn small_pieces_reach_the_file_as_whole_regions_and_steps_from_one_bounded_buffer() -> io::Result<()> {
  // 3 MiB and a bit, in 1,000-byte pieces: far below a step, and ending on no boundary.
  let body = bytes((3 << 20) + 500);
  let mut hasher = HeaderLastHasher::new();
  let mut out = Sizes::default();

  for piece in body.chunks(1000) {
    hasher.update_through(piece, &mut out)?;

    assert!(hasher.held_capacity() <= STEP, "the buffer never grows past one step");
  }

  hasher.finish(&header(), &mut out)?;

  // The eight regions below one step (4 KiB doubling to 512 KiB), then whole steps, then what was left.
  let mut expected: Vec<usize> = (0..8).map(|region| HEADER_LEN << region).collect();
  let in_regions: usize = expected.iter().sum();
  let rest = body.len() - in_regions;

  expected.extend(std::iter::repeat_n(STEP, rest / STEP));
  expected.push(rest % STEP);

  assert_eq!(
    out.writes, expected,
    "one write per region or step, never one per piece"
  );

  Ok(())
}

#[test]
fn a_small_file_holds_a_small_buffer() -> io::Result<()> {
  let mut hasher = HeaderLastHasher::new();
  hasher.update_through(&bytes(600), &mut io::sink())?;

  assert_eq!(
    hasher.held_capacity(),
    HEADER_LEN,
    "the first region is 4,096 bytes long"
  );

  Ok(())
}

#[test]
fn an_empty_body_hashes_as_the_header_alone_and_empty_updates_change_nothing() -> io::Result<()> {
  let header = [7_u8; HEADER_LEN];
  let mut written = Vec::new();

  assert_eq!(
    HeaderLastHasher::new().finish(&header, &mut written)?,
    Key::from(blake3::hash(&header))
  );

  let mut hasher = HeaderLastHasher::new();
  hasher.update_through(&[], &mut written)?;
  hasher.update_through(b"x", &mut written)?;
  hasher.update_through(&[], &mut written)?;

  assert_eq!(
    hasher.finish(&header, &mut written)?,
    Key::from(blake3::hash(&whole(&header, b"x")))
  );

  assert_eq!(written, b"x");

  Ok(())
}

/// A writer that takes at most three bytes per call and counts its flushes.
#[derive(Default)]
struct Trickle {
  taken: Vec<u8>,
  flushes: usize,
}

impl Write for Trickle {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    let take = buf.len().min(3);
    self.taken.extend_from_slice(&buf[..take]);

    Ok(take)
  }

  fn flush(&mut self) -> io::Result<()> {
    self.flushes += 1;
    Ok(())
  }
}

#[test]
fn every_byte_hashed_reaches_an_inner_writer_that_takes_a_few_at_a_time() -> io::Result<()> {
  let mut writer = HashingWriter::new(Trickle::default());

  assert_eq!(
    writer.write(b"abcdef")?,
    6,
    "the bytes are held, so all of them are taken"
  );

  assert!(
    writer.inner.taken.is_empty(),
    "nothing is passed on before a step fills"
  );

  writer.flush()?;

  assert_eq!(writer.inner.taken, b"abcdef");

  writer.write_all(b"gh")?;

  let (inner, count, key) = writer.finish()?;

  assert_eq!(inner.taken, b"abcdefgh");

  assert_eq!(
    inner.flushes, 1,
    "flush reaches the inner writer; finish does not flush it"
  );

  assert_eq!(count, 8);
  assert_eq!(key, Key::from(blake3::hash(b"abcdefgh")));

  Ok(())
}

#[test]
fn a_stream_is_passed_on_a_whole_step_at_a_time_and_flushes_do_not_move_the_steps() -> io::Result<()> {
  let data = bytes(3 * STEP + 1234);
  let mut writer = HashingWriter::new(Sizes::default());

  // 100,000-byte pieces, with a flush in the middle of the second step.
  for (index, piece) in data.chunks(100_000).enumerate() {
    writer.write_all(piece)?;

    if index == 12 {
      writer.flush()?;
    }
  }

  let (inner, count, key) = writer.finish()?;
  let flushed = 1_300_000 - STEP;

  assert_eq!(
    inner.writes,
    [STEP, flushed, STEP - flushed, STEP, 1234],
    "after the flush the same step is completed, so the next one starts on a boundary again"
  );

  assert_eq!(count, data.len() as u64);
  assert_eq!(key, Key::from(blake3::hash(&data)));

  Ok(())
}

/// A writer that fails its first write and takes every later one.
#[derive(Default)]
struct FailsOnce {
  failed: bool,
  taken: Vec<u8>,
}

impl Write for FailsOnce {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    if !self.failed {
      self.failed = true;

      return Err(io::Error::other("the disk is full"));
    }

    self.taken.extend_from_slice(buf);

    Ok(buf.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

#[test]
fn after_a_failed_write_nothing_more_is_accepted_and_no_hash_is_returned() {
  let mut writer = HashingWriter::new(FailsOnce::default());

  assert!(writer.write_all(b"held, not yet written").is_ok());
  assert!(writer.flush().is_err(), "the write fails when the bytes are passed on");

  // The inner writer would take these, but the hasher already counted bytes the file never got.
  assert!(writer.write_all(b"more").is_err());
  assert!(writer.flush().is_err());
  assert_eq!(writer.inner.taken, b"");

  assert!(
    writer.finish().is_err(),
    "no entry for a file that is not what was hashed"
  );

  let mut hasher = HeaderLastHasher::new();
  let mut out = FailsOnce::default();

  assert!(hasher.update_through(&bytes(HEADER_LEN), &mut out).is_err());
  assert!(hasher.update_through(b"more", &mut out).is_err());
  assert!(hasher.finish(&header(), &mut out).is_err());
}

#[test]
fn hashing_writer_counts_and_hashes_what_it_passes_on() -> io::Result<()> {
  let mut writer = HashingWriter::new(Vec::new());
  writer.write_all(b"hello ")?;
  writer.write_all(b"world")?;

  let (inner, count, key) = writer.finish()?;

  assert_eq!(inner, b"hello world");
  assert_eq!(count, 11);
  assert_eq!(key, Key::from(blake3::hash(b"hello world")));

  Ok(())
}

#[test]
fn parts_written_as_one_file_hash_as_their_concatenation() -> TestResult {
  let dir = tempfile::tempdir()?;

  // Below and above the size from which hashing and writing overlap; an empty part and no part at all.
  for (name, parts) in [
    ("none", vec![]),
    ("empty", vec![vec![]]),
    ("small", vec![bytes(4096), bytes(10)]),
    ("large", vec![bytes(4096), vec![], bytes((2 << 20) + 3)]),
  ] {
    let path = dir.path().join("made/on/the/way").join(name);
    let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    let (len, key) = write_parts(&path, &slices)?;
    let on_disk = std::fs::read(&path)?;

    assert_eq!(on_disk, parts.concat(), "{name}");

    assert_eq!(
      (len, key),
      (on_disk.len() as u64, Key::from(blake3::hash(&on_disk))),
      "{name}"
    );
  }

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig::with_cases(48))]

  // Any body, cut anywhere: the region and step boundaries a fixed list of sizes can miss.
  #[test]
  fn any_split_of_any_body_gives_the_plain_hash_and_the_same_bytes(
    len in 0_usize..(3 << 20),
    cuts in prop::collection::vec(any::<prop::sample::Index>(), 0..24),
    flush_at in prop::collection::vec(any::<prop::sample::Index>(), 0..4),
  ) {
    let body = bytes(len);
    let header = header();

    let mut cuts: Vec<usize> = cuts.iter().map(|cut| cut.index(len + 1)).collect();
    cuts.extend([0, len]);
    cuts.sort_unstable();

    let flushes: Vec<usize> = flush_at.iter().map(|at| at.index(cuts.len())).collect();

    let mut last = HeaderLastHasher::new();
    let mut last_out = Vec::with_capacity(len);
    let mut front = HashingWriter::new(Vec::with_capacity(len));

    for (index, pair) in cuts.windows(2).enumerate() {
      let piece = &body[pair[0]..pair[1]];

      last.update_through(piece, &mut last_out).map_err(|error| TestCaseError::fail(error.to_string()))?;
      front.write_all(piece).map_err(|error| TestCaseError::fail(error.to_string()))?;

      if flushes.contains(&index) {
        front.flush().map_err(|error| TestCaseError::fail(error.to_string()))?;
      }

      prop_assert!(last.held_capacity() <= STEP);
      prop_assert!(front.steps.capacity() <= STEP);
    }

    let key = last.finish(&header, &mut last_out).map_err(|error| TestCaseError::fail(error.to_string()))?;

    prop_assert_eq!(key, Key::from(blake3::hash(&whole(&header, &body))));
    prop_assert!(last_out == body);

    let (written, count, key) = front.finish().map_err(|error| TestCaseError::fail(error.to_string()))?;

    prop_assert_eq!(count, len as u64);
    prop_assert_eq!(key, Key::from(blake3::hash(&body)));
    prop_assert!(written == body);
  }
}
