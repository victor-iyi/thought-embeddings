//! `add` reads each source byte once, and a cancelled add leaves nothing behind.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};

use the_store::{Cancel, Store};

use super::{add, copy_checked};
use crate::test_support::{TestResult, serial};
use crate::testing;

/// A reader that counts every byte it hands out.
struct Counting<'a, R> {
  /// The bytes.
  inner: R,
  /// How many were read.
  read: &'a AtomicU64,
}

impl<R: Read> Read for Counting<'_, R> {
  fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
    let read = self.inner.read(buffer)?;
    self.read.fetch_add(read as u64, Ordering::Relaxed);

    Ok(read)
  }
}

#[test]
fn add_reads_each_source_byte_once() -> TestResult {
  let _serial = serial();

  // The copy itself: each byte handed out once, and both digests come from that one pass.
  let body: Vec<u8> = (0..3_000_000_u32).map(|n| (n % 251) as u8).collect();
  let read = AtomicU64::new(0);
  let folder = tempfile::tempdir()?;
  let reader = Counting {
    inner: body.as_slice(),
    read: &read,
  };

  let copied = copy_checked(reader, "body".as_ref(), folder.path(), "body.bin", &Cancel::new())?;

  assert_eq!(read.load(Ordering::Relaxed), body.len() as u64);
  assert_eq!(copied.bytes, body.len() as u64);
  assert_eq!(copied.sha256, the_ingest::fetch::sha256_hex(&body));
  assert_eq!(std::fs::read(folder.path().join("body.bin"))?, body);

  // The whole add: the counter grows by the files' bytes exactly, and the store reads nothing back.
  the_store::testing::reads::record()?;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let entry = testing::entry();
  let source = tempfile::tempdir()?;
  testing::write_files(source.path())?;

  let before = testing::source_bytes_read();

  assert!(add(&store, &entry, source.path(), &Cancel::new())?.complete());

  assert_eq!(testing::source_bytes_read() - before, entry.source.total_bytes());

  let stored = the_store::testing::reads::under(root.path());

  assert!(stored.is_empty(), "the store read nothing: {stored:?}");

  // A second add finds every file present and reads nothing at all.
  let again = testing::source_bytes_read();

  assert!(add(&store, &entry, source.path(), &Cancel::new())?.complete());
  assert_eq!(testing::source_bytes_read(), again);

  Ok(())
}

#[test]
fn a_cancelled_add_publishes_nothing_and_leaves_no_scratch() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let entry = testing::entry();
  let source = tempfile::tempdir()?;
  testing::write_files(source.path())?;

  let cancel = Cancel::new();
  cancel.cancel();

  assert!(add(&store, &entry, source.path(), &cancel).is_err_and(|error| error.is_cancelled()));

  // An add that stops at its last file, after three copies: none is published, and their folder is gone.
  let weights = source.path().join("model.safetensors");
  let length = std::fs::metadata(&weights)?.len();
  std::fs::write(&weights, vec![0_u8; usize::try_from(length)?])?;

  assert!(matches!(
    add(&store, &entry, source.path(), &Cancel::new()),
    Err(crate::HubError::Checksum { .. })
  ));

  // A cancel that fires during the copy: the copy fails, and the scratch folder goes with it.
  let reader = std::io::repeat(7).take(4 << 20);
  let folder = crate::scratch::Scratch::new(&store)?;
  let fired = Cancel::new();
  let stopper = fired.clone();
  let stopping = StopAfter {
    inner: reader,
    left: 1 << 20,
    cancel: &stopper,
  };

  assert!(
    copy_checked(stopping, "x".as_ref(), folder.path(), "x.bin", &fired).is_err_and(|error| error.is_cancelled())
  );

  drop(folder);

  assert!(store.keys()?.is_empty(), "nothing was published");

  let downloads = store.local(the_store::areas::DOWNLOADS)?;

  assert_eq!(std::fs::read_dir(downloads)?.count(), 0, "no scratch folder is left");

  Ok(())
}

/// A reader that fires `cancel` once it has handed out `left` bytes.
struct StopAfter<'a, R> {
  /// The bytes.
  inner: R,
  /// Bytes before the cancel fires.
  left: u64,
  /// What fires.
  cancel: &'a Cancel,
}

impl<R: Read> Read for StopAfter<'_, R> {
  fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
    let read = self.inner.read(buffer)?;
    self.left = self.left.saturating_sub(read as u64);

    if self.left == 0 {
      self.cancel.cancel();
    }

    Ok(read)
  }
}
