//! A reader sees only whole lines while a writer appends, a torn tail is left alone, sealed plus live equals the
//! whole, sequence numbers stay dense across attempts, a lost tail lands under `lost/`, and finishing a run changes
//! no line of its history: the record keeps every lost tail, once.

mod common;

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Duration;

use the_runs::event::{Event, Why};
use the_runs::live::{self, State};
use the_runs::pins::{self, Pin};
use the_runs::reader::Source;
use the_runs::segment::chain::{self, Sides};
use the_runs::segment::lost_path;
use the_runs::testing::{self, Attempt, Synthetic};
use the_runs::{RunReader, RunsError};
use the_store::{Artifact, Blob, GcOptions, Key, Store, StoreError};

use common::{
  Attempting, Checked, EPOCH, child_root, ready_then_wait, run_key, seal, spawn_child, start, status, work,
};

/// The sequence numbers the reader yields, in order.
fn seqs(reader: &RunReader) -> Vec<u64> {
  reader.lines().iter().map(|line| line.line.seq).collect()
}

/// Attempt 1 of `run`: seals a segment at unit 10, then writes the tail 11 and 12 and stops writing.
fn crash_after_a_tail(store: &Store, run: &Key) -> Result<Attempting, Box<dyn std::error::Error>> {
  let mut attempt = start(store, store, run)?;

  work(&mut attempt, 10)?;
  seal(store, &mut attempt, 10)?;
  work(&mut attempt, 11)?;
  work(&mut attempt, 12)?;
  attempt.sink.flush()?;

  Ok(attempt)
}

/// Attempt 2 after a crash: restores unit 10, keeps the tail as lost work in its first segment, and checks it.
fn the_tail_lands_under_lost(store: &Store, run: &Key) -> Checked {
  let mut attempt = start(store, store, run)?;

  assert_eq!(attempt.joined.attempt.restored.map(|parent| parent.unit), Some(10));
  assert_eq!(attempt.joined.lost_units, 2, "12 done, 10 restored");

  work(&mut attempt, 11)?;
  let segment = seal(store, &mut attempt, 11)?.segment;

  assert!(
    segment.manifest.files.iter().any(|file| file.path == lost_path(1)),
    "the tail is kept under lost/"
  );

  let reader = RunReader::open(store, run, EPOCH)?;
  let lost: Vec<_> = reader
    .lines()
    .iter()
    .filter(|line| line.lost)
    .map(|line| line.line.u)
    .collect();
  // The tail begins with the `sealed` line the seal at unit 10 wrote.
  assert_eq!(lost, [10, 11, 12], "the tail is marked lost");

  Ok(())
}

#[test]
fn a_reader_sees_only_whole_lines_while_a_writer_appends() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("append")?;
  let mut attempt = start(&store, &store, &run)?;

  let writer = std::thread::spawn(move || -> Result<Attempting, RunsError> {
    for unit in 0..3000 {
      work(&mut attempt, unit)?;
    }

    attempt.sink.flush()?;
    Ok(attempt)
  });

  let mut reads = 0;

  while !writer.is_finished() || reads == 0 {
    let read = seqs(&RunReader::open(&store, &run, EPOCH)?);
    let dense: Vec<u64> = (0..read.len() as u64).collect();

    assert_eq!(read, dense, "only whole lines, in order");
    reads += 1;
  }

  writer.join().map_err(|_| "the writer panicked")??;
  assert_eq!(
    seqs(&RunReader::open(&store, &run, EPOCH)?).len(),
    3001,
    "the `open` line, then 3000"
  );
  Ok(())
}

#[test]
fn a_torn_tail_is_left_alone() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("torn")?;
  let mut attempt = start(&store, &store, &run)?;

  for unit in 0..3 {
    work(&mut attempt, unit)?;
  }
  attempt.sink.flush()?;

  let file = attempt.live.dir().join("events-000000.jsonl");
  let torn = br#"{"k":"note","seq":4,"t":1.0"#;
  std::fs::OpenOptions::new().append(true).open(&file)?.write_all(torn)?;

  let reader = RunReader::open(&store, &run, EPOCH)?;

  assert_eq!(seqs(&reader), [0, 1, 2, 3], "the `open` line, then three");
  assert!(
    std::fs::read(&file)?.ends_with(torn),
    "the torn bytes stay where they are"
  );
  Ok(())
}

#[test]
fn sealed_plus_live_equals_the_whole() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("whole")?;
  let mut attempt = start(&store, &store, &run)?;

  for unit in 0..4 {
    work(&mut attempt, unit)?;
  }
  let segment = seal(&store, &mut attempt, 4)?.segment;

  for unit in 5..8 {
    work(&mut attempt, unit)?;
  }
  attempt.sink.flush()?;

  let reader = RunReader::open(&store, &run, EPOCH)?;
  let sources: Vec<_> = reader.lines().iter().map(|line| line.source).collect();

  // The segment holds the `open` line, four units and the state line; the journal the `sealed` line and three units.
  assert_eq!(seqs(&reader), (0..10).collect::<Vec<_>>());
  assert_eq!(sources[..6], [Source::Artifact(segment.manifest.key); 6]);
  assert_eq!(sources[6..], [Source::Journal; 4]);
  assert!(reader.lines().iter().all(|line| !line.lost));
  Ok(())
}

#[test]
fn sequence_numbers_stay_dense_across_attempts() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("dense")?;

  let mut first = start(&store, &store, &run)?;
  for unit in [1, 2] {
    work(&mut first, unit)?;
    seal(&store, &mut first, unit)?;
  }
  first.sink.close()?;
  drop(first.live);

  let mut second = start(&store, &store, &run)?;
  assert_eq!((second.joined.attempt.number, second.joined.lost_units), (2, 0));

  work(&mut second, 3)?;
  seal(&store, &mut second, 3)?;

  let reader = RunReader::open(&store, &run, EPOCH)?;
  let kept: Vec<u64> = reader
    .lines()
    .iter()
    .filter(|line| !line.lost)
    .map(|line| line.line.seq)
    .collect();
  let lost: Vec<_> = reader.lines().iter().filter(|line| line.lost).collect();

  assert_eq!(kept, (0..kept.len() as u64).collect::<Vec<_>>());
  assert_eq!(chain::read(&store, &run, EPOCH, Sides::Local)?.links.len(), 3);

  // The first attempt ended after a cadence seal: its `sealed` line is the one tail the second keeps as lost.
  assert_eq!(lost.len(), 1);
  assert!(matches!(lost[0].line.event, Event::Sealed { ordinal: 1, .. }));
  Ok(())
}

#[test]
fn a_lost_tail_lands_under_lost() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("tail")?;

  // A crash: the attempt stops writing, its lock goes with it.
  drop(crash_after_a_tail(&store, &run)?);

  the_tail_lands_under_lost(&store, &run)
}

#[test]
fn a_killed_holder_leaves_a_stale_run_whose_tail_lands_under_lost() -> Checked {
  let run = run_key("killed")?;

  if let Some(root) = child_root() {
    let store = Store::open(Path::new(&root))?;
    let attempt = crash_after_a_tail(&store, &run)?;
    attempt.live.write_status(&status(State::Running, 12, 0))?;
    ready_then_wait()?;

    return Ok(());
  }

  let root = tempfile::tempdir()?;
  let (mut child, ready) = spawn_child(
    "a_killed_holder_leaves_a_stale_run_whose_tail_lands_under_lost",
    root.path(),
  )?;
  assert!(ready, "the child wrote its tail");

  let store = Store::open(root.path())?;
  assert_eq!(
    live::observe(&store, &run)?.map(|seen| seen.state),
    Some(State::Running),
    "live while held"
  );

  child.kill()?;
  child.wait()?;

  assert_eq!(
    live::observe(&store, &run)?.map(|seen| seen.state),
    Some(State::Stale),
    "stale once killed"
  );

  the_tail_lands_under_lost(&store, &run)
}

/// One line as a reading gives it: `seq`, attempt, lost, and the line's bytes.
type Read = (u64, u32, bool, String);

/// Every line of `run` as [`RunReader`] reads it now.
fn history(store: &Store, run: &Key) -> Result<Vec<Read>, Box<dyn std::error::Error>> {
  let reader = RunReader::open(store, run, testing::EPOCH)?;
  let mut lines = Vec::with_capacity(reader.lines().len());

  for line in reader.lines() {
    lines.push((
      line.line.seq,
      line.attempt,
      line.lost,
      String::from_utf8(line.line.encode()?)?,
    ));
  }

  Ok(lines)
}

/// Finishes `attempt`, reading its run just before and just after, and checks that the finish changed no line read
/// before it. Returns the reading before.
///
/// The finish adds exactly two lines, both past the finishing attempt's last line read before: the `end` line, then
/// the `state` line of the last seal (the seal of an end writes no `sealed` line). Every other line keeps its `seq`,
/// attempt, lost flag and bytes, kept tails included. A kept tail may hold `seq` numbers past that last line: the
/// attempt that keeps it numbers its own lines again from the head.
fn finish_changes_nothing_read_before(
  store: &Store,
  attempt: Attempt,
) -> Result<Vec<Read>, Box<dyn std::error::Error>> {
  let run = attempt.run();
  let before = history(store, &run)?;

  attempt.finish()?;
  let after = history(store, &run)?;

  assert!(
    store.get(&run)?.is_some(),
    "the record is published, so the second reading reads it"
  );

  let last = before
    .iter()
    .filter(|line| !line.2)
    .map(|line| line.0)
    .max()
    .ok_or("no line before")?;
  let (added, kept): (Vec<Read>, Vec<Read>) = after.into_iter().partition(|line| !line.2 && line.0 > last);

  assert_eq!(kept, before, "the finish changes no line read before it");

  let added: Vec<&str> = added.iter().map(|line| line.3.as_str()).collect();
  assert_eq!(added.len(), 2, "{added:?}");
  assert!(added[0].contains(r#""k":"end""#), "{added:?}");
  assert!(added[1].contains(r#""k":"state""#), "{added:?}");

  Ok(before)
}

/// The `seq` numbers of the lines of `artifact`'s compressed file `name`, in order.
fn seqs_of(artifact: &Artifact, name: &str) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
  let mut seqs = Vec::new();

  for row in BufReader::new(Blob::open(artifact.path(name)?)?).lines() {
    if let Some(line) = the_runs::event::Line::parse(&row?)? {
      seqs.push(line.seq);
    }
  }

  Ok(seqs)
}

#[test]
fn finishing_a_run_after_a_crash_tail_changes_no_line_read_before() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // Attempt 1 crashed after a cadence seal: its `sealed` line is the tail attempt 2 keeps.
  let mut attempt = Attempt::start(&store, &Synthetic::default())?;
  attempt.work(2)?;
  let run = attempt.run();

  let before = finish_changes_nothing_read_before(&store, attempt)?;
  let record = store.get(&run)?.ok_or("the record")?;

  assert!(
    before.iter().any(|line| line.1 == 1 && line.2),
    "attempt 1's tail reads lost before the finish"
  );
  assert_eq!(seqs_of(&record, &lost_path(1))?.len(), 1, "the record keeps the tail");

  Ok(())
}

#[test]
fn finishing_a_run_whose_middle_attempt_sealed_nothing_changes_no_line_read_before() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic::default();

  // Attempt 2 works and crashes before its first seal; attempt 3 keeps its tail, `resume` line included.
  let mut attempt = Attempt::start(&store, &spec)?;
  attempt.work(3)?;
  drop(attempt);

  let mut attempt = Attempt::resume(&store, &spec)?;
  attempt.work(2)?;
  let run = attempt.run();

  let before = finish_changes_nothing_read_before(&store, attempt)?;
  let second: Vec<&Read> = before.iter().filter(|line| line.1 == 2).collect();

  assert!(!second.is_empty() && second.iter().all(|line| line.2), "{second:?}");
  assert!(
    second.iter().any(|line| line.3.contains(r#""k":"resume""#)),
    "attempt 2's `resume` line is kept"
  );

  let record = store.get(&run)?.ok_or("the record")?;
  assert_eq!(seqs_of(&record, &lost_path(2))?.len(), second.len());

  // Segments are collected once a run is finished: the record alone reads the same, kept tails included.
  let finished = history(&store, &run)?;
  collect_all_but_the_record(&store, &run)?;

  assert_eq!(
    history(&store, &run)?,
    finished,
    "a reading after collection is the reading before it"
  );

  Ok(())
}

/// Clears every pin of the finished `run` but its record's and collects the store, then checks that no segment of
/// the run is left.
fn collect_all_but_the_record(store: &Store, run: &Key) -> Checked {
  let segments: Vec<Key> = chain::read(store, run, testing::EPOCH, Sides::Local)?
    .links
    .iter()
    .map(|link| link.key)
    .collect();
  assert!(!segments.is_empty(), "the chain is read before collection");

  for (name, _) in pins::of_run(store, run)? {
    if name != Pin::Record.name(run) {
      store.unpin(&name)?;
    }
  }

  store.gc(GcOptions {
    apply: true,
    min_age: Duration::ZERO,
    ..GcOptions::default()
  })?;

  assert!(store.contains(run), "the record stays");
  assert!(
    segments.iter().all(|segment| !store.contains(segment)),
    "every segment is collected"
  );

  Ok(())
}

#[test]
fn finishing_a_run_with_segments_past_the_restored_state_changes_no_line_read_before() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    stepped_back: true,
    ..Synthetic::default()
  };

  // Attempt 1's last segment names no state; attempt 2 does its work again from the state before and crashes after
  // a cadence seal; attempt 3 finishes.
  let mut attempt = Attempt::start(&store, &spec)?;
  attempt.work(1)?;

  let before = finish_changes_nothing_read_before(&store, attempt)?;

  assert!(
    before.iter().any(|line| line.1 == 1 && line.2),
    "attempt 1's segment past the restored state reads lost"
  );

  Ok(())
}

#[test]
fn a_tail_two_segments_keep_is_one_tail_in_the_record_and_in_every_reading() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic::default();

  // Attempt 2 seals, keeping attempt 1's tail, and crashes before it removes the tail from its live folder: put back
  // here, so attempt 3 keeps the same tail again.
  let mut attempt = Attempt::start(&store, &spec)?;
  let dir = attempt.live().dir().to_path_buf();
  let mut tails = Vec::new();

  for entry in std::fs::read_dir(&dir)? {
    let path = entry?.path();

    if path
      .file_name()
      .and_then(|name| name.to_str())
      .is_some_and(|name| name.contains("lost"))
    {
      tails.push((path.clone(), std::fs::read(&path)?));
    }
  }
  assert_eq!(tails.len(), 1, "the live folder holds attempt 1's tail");

  attempt.seal(Why::Cadence)?;
  for (path, bytes) in &tails {
    std::fs::write(path, bytes)?;
  }
  drop(attempt);

  let mut attempt = Attempt::resume(&store, &spec)?;
  attempt.work(1)?;
  let run = attempt.run();

  let before = finish_changes_nothing_read_before(&store, attempt)?;
  let links = chain::read(&store, &run, testing::EPOCH, Sides::Local)?.links;
  let keepers: Vec<Artifact> = links
    .iter()
    .filter(|link| link.segment.as_ref().is_some_and(|file| file.lost.contains(&1)))
    .map(|link| {
      store.get(&link.key)?.ok_or_else(|| StoreError::Producer {
        key: link.key,
        source: "a keeper is gone".into(),
      })
    })
    .collect::<Result<_, _>>()?;

  assert_eq!(keepers.len(), 2, "two segments keep attempt 1's tail");
  assert_eq!(
    seqs_of(&keepers[0], &lost_path(1))?,
    seqs_of(&keepers[1], &lost_path(1))?
  );

  let record = store.get(&run)?.ok_or("the record")?;
  let kept = seqs_of(&record, &lost_path(1))?;
  let once: BTreeSet<u64> = kept.iter().copied().collect();

  assert_eq!(
    kept,
    seqs_of(&keepers[0], &lost_path(1))?,
    "the record holds the tail once"
  );
  assert_eq!(once.len(), kept.len(), "each line once");

  let read: Vec<u64> = before
    .iter()
    .filter(|line| line.1 == 1 && line.2)
    .map(|line| line.0)
    .collect();
  assert_eq!(read, kept, "the reader yields the tail once before the finish too");

  Ok(())
}

#[test]
fn a_journal_line_that_is_not_an_event_is_skipped_by_the_reader_and_by_the_next_start() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_key("corrupt")?;
  let mut attempt = start(&store, &store, &run)?;

  for unit in 0..3 {
    work(&mut attempt, unit)?;
  }
  attempt.sink.flush()?;

  // What a short write followed by the next queued line leaves: one whole line that is not JSON.
  let dir = attempt.live.dir().to_path_buf();
  let events = dir.join("events-000000.jsonl");
  std::fs::OpenOptions::new()
    .append(true)
    .open(&events)?
    .write_all(b"{\"k\":\"note\",\"seq\":4,\"t\"{\"k\":\"note\",\"seq\":5}\n")?;
  std::fs::OpenOptions::new()
    .append(true)
    .create(true)
    .open(dir.join("system-000000.jsonl"))?
    .write_all(b"{\"t\":1.0,\n")?;

  let reader = RunReader::open(&store, &run, EPOCH)?;
  assert_eq!(
    seqs(&reader),
    [0, 1, 2, 3],
    "the `open` line, then three; the bad line is skipped"
  );
  assert!(reader.system().is_empty(), "the bad sample is skipped");

  // A crash, then the next start reads past the bad line and keeps the tail.
  drop(attempt);
  let mut next = start(&store, &store, &run)?;
  assert_eq!(next.joined.attempt.number, 2);

  work(&mut next, 3)?;
  next.sink.flush()?;
  assert!(!RunReader::open(&store, &run, EPOCH)?.lines().is_empty());
  Ok(())
}
