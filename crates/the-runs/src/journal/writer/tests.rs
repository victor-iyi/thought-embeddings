//! The writer writes what is queued in few calls, whole lines in order, and never across a rotate.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};

use the_store::Key;

use super::{Message, Writer};
use crate::journal::QUEUE_LINES;
use crate::journal::stretch::{create_stretch, events_name, system_name};

/// The lines queued before the writer starts.
const BURST: usize = 1_000;

/// A writer of the stretch files of ordinal 0 in `dir`, and its count of write calls.
fn writer(dir: &Path) -> Result<(Writer, Arc<AtomicUsize>), std::io::Error> {
  let writes = Arc::new(AtomicUsize::new(0));

  Ok((
    Writer {
      run: Key::from(blake3::hash(b"a run")),
      dir: dir.to_path_buf(),
      events: create_stretch(&dir.join(events_name(0)))?,
      system: create_stretch(&dir.join(system_name(0)))?,
      failure: Arc::new(Mutex::new(None)),
      writes: Arc::clone(&writes),
    },
    writes,
  ))
}

/// Line `index`, newline included.
fn line(index: usize) -> Vec<u8> {
  format!("{{\"line\":{index}}}\n").into_bytes()
}

#[test]
fn a_burst_is_written_in_few_calls_and_reads_back_whole() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let (writer, calls) = writer(dir.path())?;
  let (queue, receiver) = sync_channel(QUEUE_LINES);

  // Every line is queued before the writer takes the first: the queue holds the writer back.
  for index in 0..BURST {
    queue.send(Message::Event(line(index)))?;
  }

  queue.send(Message::Stop)?;
  writer.drain(&receiver);

  let expected: Vec<u8> = (0..BURST).flat_map(line).collect();

  assert_eq!(
    std::fs::read(dir.path().join(events_name(0)))?,
    expected,
    "each line once, in order"
  );
  assert!(
    calls.load(Ordering::Relaxed) < 10,
    "{} write calls",
    calls.load(Ordering::Relaxed)
  );

  Ok(())
}

#[test]
fn a_rotate_is_never_crossed_by_a_batch() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let (writer, _) = writer(dir.path())?;
  let (queue, receiver) = sync_channel(QUEUE_LINES);
  let (done, rotated) = sync_channel(1);

  queue.send(Message::Event(line(0)))?;
  queue.send(Message::Event(line(1)))?;
  queue.send(Message::Rotate { ordinal: 1, done })?;
  queue.send(Message::Event(line(2)))?;
  queue.send(Message::System(line(3)))?;
  queue.send(Message::Event(line(4)))?;
  queue.send(Message::Stop)?;
  writer.drain(&receiver);

  assert_eq!(rotated.recv()?, Ok(()));
  assert_eq!(
    std::fs::read(dir.path().join(events_name(0)))?,
    [line(0), line(1)].concat()
  );
  assert_eq!(
    std::fs::read(dir.path().join(events_name(1)))?,
    [line(2), line(4)].concat()
  );
  assert_eq!(std::fs::read(dir.path().join(system_name(1)))?, line(3));

  Ok(())
}
