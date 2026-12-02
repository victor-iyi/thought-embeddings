//! The tails' promises: which journals are tailed, what a stream gets of a run (its open stretch, then each new line
//! once, a torn line only once whole), that kept columns miss no line, that a batch takes each lock once, that a tail
//! renders messages only for a run a stream carries (and for one that opened since it was planned), and that
//! the scan thread is its own and stops at once.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use the_runs::event::{Event, Line, ScalarName, Why};
use the_runs::reader;
use the_runs::testing::{Attempt, Synthetic};
use the_store::{Key, Store};

use super::{Tail, Tailer, plan_tails, poll_tail, poll_tails, read_tail};
use crate::api::{Columns, RunColumns};
use crate::http::Shared;
use crate::stream::hub::{Hub, Message, Queue};
use crate::stream::{counts, line_of};

/// What every test returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

/// Any error a helper meets.
type Failure = Box<dyn std::error::Error>;

/// Lines of the batch whose locks are counted.
const BATCH_LINES: u64 = 1_000;

/// A live synthetic run, told apart by `seed`, and its store's local side.
fn live(seed: u64) -> Result<(tempfile::TempDir, Store, Attempt), Failure> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let attempt = Attempt::start(
    &store,
    &Synthetic {
      seed,
      ..Synthetic::default()
    },
  )?;
  let local = store.without_tier();

  Ok((root, local, attempt))
}

/// Every message queued for `receiver` now, as (`seq`, text, source) of its lines, read back from each line's body.
fn drained(receiver: &mut Queue) -> Vec<(u64, Arc<str>, reader::Source)> {
  let mut lines = Vec::new();

  while let Ok(message) = receiver.try_recv() {
    if let Message::Line { seq, body, .. } = message
      && let Some((text, source)) = parts(&body)
    {
      lines.push((seq, text, source));
    }
  }

  lines
}

/// A line's text and where it was read, from its `line` message's body: `event: line`, then one `data:` field.
fn parts(body: &[u8]) -> Option<(Arc<str>, reader::Source)> {
  /// The fields of a `line` message's data that the tests read.
  #[derive(serde::Deserialize)]
  struct Data<'a> {
    /// Where the line was read.
    source: serde_json::Value,
    /// The line, as the journal wrote it.
    #[serde(borrow)]
    line: &'a serde_json::value::RawValue,
  }

  let data = std::str::from_utf8(body)
    .ok()?
    .strip_prefix("event: line\ndata: ")?
    .strip_suffix("\n\n")?;
  let data: Data<'_> = serde_json::from_str(data).ok()?;
  let source = match data.source["artifact"].as_str() {
    Some(key) => reader::Source::Artifact(key.parse().ok()?),
    None => reader::Source::Journal,
  };

  Some((Arc::from(data.line.get()), source))
}

/// The non-lost lines of `run`'s reader now, by `seq`.
fn read_seqs(store: &Store, run: &Key) -> Result<Vec<u64>, Failure> {
  Ok(
    the_runs::open(store, &run.to_hex())?
      .lines()
      .iter()
      .filter(|line| !line.lost)
      .map(|line| line.line.seq)
      .collect(),
  )
}

/// The events stretch files of `run`'s live folder, sorted; none when it has no live folder.
fn stretch_files(store: &Store, run: &Key) -> Vec<std::path::PathBuf> {
  let Ok(dir) = the_runs::live::folder(store, run) else {
    return Vec::new();
  };
  let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).map_or_default(|listing| {
    listing
      .flatten()
      .map(|entry| entry.path())
      .filter(|path| {
        let named = path
          .file_name()
          .and_then(|name| name.to_str())
          .is_some_and(|name| name.starts_with("events-"));

        named && path.extension().is_some_and(|extension| extension == "jsonl")
      })
      .collect()
  });
  files.sort();

  files
}

/// The raw lines of `run`'s live events stretch files, by `seq`.
fn journal_bytes(store: &Store, run: &Key) -> Result<BTreeMap<u64, String>, Failure> {
  let mut raw = BTreeMap::new();

  for path in stretch_files(store, run) {
    for text in std::fs::read_to_string(&path)?.lines() {
      if let Some(line) = line_of(text) {
        raw.insert(line.seq, text.to_owned());
      }
    }
  }

  Ok(raw)
}

#[test]
fn a_follower_tail_sends_the_open_stretch_then_each_new_line_once() -> Checked {
  let (_root, store, mut attempt) = live(1801)?;
  let run = attempt.run();
  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let hub = Hub::new(1 << 12, usize::MAX);
  let (_, mut receiver) = hub.subscribe(BTreeSet::from([run])).ok_or("subscribed")?;
  let mut tail = Tail::default();
  let mut sent = Vec::new();

  poll_tail(&store, &columns, &hub, &run, &mut tail, true);
  let first = drained(&mut receiver);
  assert!(
    first.iter().all(|(_, _, source)| *source == reader::Source::Journal),
    "the first batch sends the open stretch alone"
  );
  sent.extend(first);

  // The trainer writes, seals, writes; the tail polls between, and once only after a write and a seal.
  attempt.work(5)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  attempt.seal(Why::Cadence)?;
  attempt.work(3)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  attempt.work(2)?;
  attempt.seal(Why::Cadence)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  attempt.work(4)?;
  let raw = journal_bytes(&store, &run)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  sent.extend(drained(&mut receiver));

  let seqs: Vec<u64> = sent.iter().map(|(seq, _, _)| *seq).collect();
  let from = seqs.first().copied().ok_or("lines were sent")?;
  let expected: Vec<u64> = read_seqs(&store, &run)?
    .into_iter()
    .filter(|seq| *seq >= from)
    .collect();

  assert_eq!(seqs, expected, "every line from the open stretch on, once, in order");

  // What is sent is what the journal holds, byte for byte.
  for (seq, text, _) in &sent {
    if let Some(raw) = raw.get(seq) {
      assert_eq!(&**text, raw.as_str(), "line {seq} as the journal holds it");
    }
  }

  assert!(
    sent.iter().any(|(seq, _, _)| raw.contains_key(seq)),
    "lines were compared"
  );

  Ok(())
}

#[test]
fn tails_polled_side_by_side_send_what_one_after_another_sends() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempts = [1821, 1822, 1823].map(|seed| {
    Attempt::start(
      &store,
      &Synthetic {
        seed,
        ..Synthetic::default()
      },
    )
  });
  let local = store.without_tier();
  let runs: Vec<Key> = attempts
    .iter()
    .map(|attempt| attempt.as_ref().map(Attempt::run).map_err(ToString::to_string))
    .collect::<Result<_, _>>()?;

  // Two of everything: one side polled at once, the other one run after another.
  let sides = [(), ()].map(|()| {
    let hub = Hub::new(1 << 12, usize::MAX);
    let receivers: Vec<_> = runs
      .iter()
      .filter_map(|run| hub.subscribe(BTreeSet::from([*run])).map(|(_, receiver)| receiver))
      .collect();

    (
      Mutex::new(Columns::new(4, usize::MAX)),
      hub,
      receivers,
      HashMap::<Key, Tail>::new(),
    )
  });
  let [
    (columns, hub, mut together, mut tails),
    (alone_columns, alone_hub, mut apart, mut alone),
  ] = sides;

  for tick in 0..3_u64 {
    for attempt in attempts.iter_mut().flatten() {
      attempt.work(2 + tick)?;
    }

    for run in &runs {
      tails.entry(*run).or_default();
      alone.entry(*run).or_default();
    }

    poll_tails(&local, &columns, &hub, &mut tails, tick == 0);

    for run in &runs {
      if let Some(tail) = alone.get_mut(run) {
        poll_tail(&local, &alone_columns, &alone_hub, run, tail, tick == 0);
      }
    }
  }

  for (side, other) in together.iter_mut().zip(&mut apart) {
    let (side, other) = (drained(side), drained(other));

    assert!(!side.is_empty(), "lines were sent");
    assert_eq!(side, other, "the same lines, bytes and sources, in the same order");
  }

  Ok(())
}

#[test]
fn a_torn_last_line_is_streamed_only_once_it_is_whole() -> Checked {
  let (_root, store, mut attempt) = live(1811)?;
  let run = attempt.run();
  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let hub = Hub::new(1 << 12, usize::MAX);
  let (_, mut receiver) = hub.subscribe(BTreeSet::from([run])).ok_or("subscribed")?;
  let mut tail = Tail::default();

  attempt.work(2)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, true);
  let _ = drained(&mut receiver);

  // The next line, written in two parts the way a writer cut short leaves it.
  let seq = attempt.last_seq() + 1;
  let line = Line {
    seq,
    t: 0.0,
    u: attempt.unit() + 1,
    event: Event::Scalars {
      epoch: None,
      v: BTreeMap::from([(ScalarName::new("loss/total")?, 1.0)]),
    },
  };
  let bytes = line.encode()?;
  let (head, rest) = bytes.split_at(bytes.len() / 2);
  let path = stretch_files(&store, &run)
    .into_iter()
    .last()
    .ok_or("an open stretch")?;
  let mut file = std::fs::OpenOptions::new().append(true).open(&path)?;

  file.write_all(head)?;
  file.flush()?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  assert!(drained(&mut receiver).is_empty(), "a torn line is not sent");

  file.write_all(rest)?;
  file.flush()?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);

  let sent = drained(&mut receiver);
  let whole = String::from_utf8(bytes[..bytes.len() - 1].to_vec())?;

  assert_eq!(sent.len(), 1, "the whole line, once");
  assert_eq!((sent[0].0, &*sent[0].1), (seq, whole.as_str()));

  Ok(())
}

#[test]
fn a_stream_tail_starts_at_the_open_stretch_and_a_kept_columns_tail_at_their_generation() -> Checked {
  let [streamed, kept, sealed, running, gone] = [1, 2, 3, 4, 5].map(|byte| Key::from_bytes([byte; 32]));
  let mut columns = Columns::new(8, usize::MAX);

  for (run, is_sealed) in [(streamed, false), (kept, false), (sealed, true), (running, false)] {
    let _ = columns.insert(run, RunColumns::default().with_sealed(is_sealed));
  }

  let mut tails = HashMap::from([
    (
      running,
      Tail {
        generation: Some(90),
        ..Tail::default()
      },
    ),
    (gone, Tail::default()),
  ]);
  plan_tails(&mut tails, &BTreeSet::from([streamed]), &columns);

  let mut planned: Vec<Key> = tails.keys().copied().collect();
  planned.sort();
  assert_eq!(
    planned,
    [streamed, kept, running],
    "the sealed run and the run no one wants are not tailed"
  );
  assert_eq!(
    tails[&running].generation,
    Some(90),
    "a tail already running stays as it is"
  );
  assert!(
    tails[&kept].follower.is_none(),
    "a new tail opens its follower when first polled"
  );

  // A run with a sealed segment and an open stretch, streamed and with its columns kept.
  let (_root, store, mut attempt) = live(1821)?;
  let run = attempt.run();
  attempt.work(3)?;
  attempt.seal(Why::Cadence)?;
  attempt.work(4)?;

  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let _ = crate::locked(&columns).insert(run, RunColumns::default().with_sealed(false));
  let generation = crate::locked(&columns)
    .growing_one(&run)
    .map(|growing| growing.generation);
  let hub = Hub::new(1 << 12, usize::MAX);
  let (_, mut receiver) = hub.subscribe(BTreeSet::from([run])).ok_or("subscribed")?;
  let mut tail = Tail::default();

  poll_tail(&store, &columns, &hub, &run, &mut tail, true);

  let sent: Vec<u64> = drained(&mut receiver).into_iter().map(|(seq, _, _)| seq).collect();
  let open: Vec<u64> = the_runs::open(&store, &run.to_hex())?
    .lines()
    .iter()
    .filter(|line| !line.lost && line.source == reader::Source::Journal)
    .map(|line| line.line.seq)
    .collect();

  assert_eq!(sent, open, "a stream's tail starts at the open stretch's start");
  assert!(
    open.len() >= 4,
    "the open stretch holds the four lines after the seal at least"
  );
  assert_eq!(
    tail.generation, generation,
    "a kept-columns tail starts caught up with their insert"
  );

  Ok(())
}

/// The `seq` of each `loss/total` point `run`'s kept columns hold.
fn kept_seqs(columns: &Mutex<Columns>, run: &Key) -> Result<Vec<u64>, Failure> {
  Ok(
    crate::locked(columns)
      .read(run)
      .ok_or("the columns are kept")?
      .series("loss/total")
      .iter()
      .map(|point| point.seq)
      .collect(),
  )
}

/// The `seq` of each line of `run` that is not lost and holds `loss/total`.
fn loss_seqs(store: &Store, run: &Key) -> Result<Vec<u64>, Failure> {
  Ok(
    the_runs::open(store, &run.to_hex())?
      .lines()
      .iter()
      .filter(|line| !line.lost)
      .filter(|line| match &line.line.event {
        Event::Scalars { v, .. } => v.keys().any(|name| name.as_str() == "loss/total"),
        _ => false,
      })
      .map(|line| line.line.seq)
      .collect(),
  )
}

#[test]
fn kept_columns_miss_no_line_written_while_they_were_built() -> Checked {
  let (_root, store, mut attempt) = live(1831)?;
  let run = attempt.run();
  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let hub = Hub::new(16, usize::MAX);
  let mut tail = Tail::default();

  // A stream's tail reads the first lines; no columns are kept yet.
  attempt.work(5)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, true);

  // A series request reads the run; while it builds, the tail reads on past it, and no columns take those lines.
  let built = RunColumns::from_lines(the_runs::open(&store, &run.to_hex())?.lines());
  attempt.work(3)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  let _ = crate::locked(&columns).insert(run, built.with_sealed(false));

  // The tail's next poll catches up with the columns kept since, with one read; then it goes on from there.
  attempt.work(2)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  assert_eq!(
    kept_seqs(&columns, &run)?,
    loss_seqs(&store, &run)?,
    "every line once, in order"
  );

  attempt.seal(Why::Cadence)?;
  attempt.work(2)?;
  poll_tail(&store, &columns, &hub, &run, &mut tail, false);
  assert_eq!(
    kept_seqs(&columns, &run)?,
    loss_seqs(&store, &run)?,
    "and on past a seal"
  );

  Ok(())
}

#[test]
fn a_batch_takes_each_lock_once() -> Checked {
  let (_root, store, mut attempt) = live(1841)?;
  let run = attempt.run();
  attempt.work(BATCH_LINES)?;

  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let _ = crate::locked(&columns).insert(run, RunColumns::default().with_sealed(false));
  let hub = Hub::new(1 << 12, usize::MAX);
  let (_, mut receiver) = hub.subscribe(BTreeSet::from([run])).ok_or("subscribed")?;
  let mut tail = Tail::default();

  poll_tail(&store, &columns, &hub, &run, &mut tail, true);

  let sent = drained(&mut receiver);

  assert!(sent.len() as u64 >= BATCH_LINES, "{} lines in one poll", sent.len());
  assert_eq!(
    counts::locks_of(&run),
    (1, 1),
    "one columns lock and one hub lock for the batch"
  );

  Ok(())
}

#[test]
fn a_tail_that_only_keeps_columns_renders_no_message() -> Checked {
  let (_root, store, mut attempt) = live(1851)?;
  let run = attempt.run();
  attempt.work(5)?;

  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let _ = crate::locked(&columns).insert(run, RunColumns::default().with_sealed(false));
  let mut tails = HashMap::new();

  plan_tails(&mut tails, &BTreeSet::new(), &crate::locked(&columns));
  let tail = tails.get_mut(&run).ok_or("the kept run is tailed")?;
  let polled = read_tail(&store, &run, tail, true).ok_or("polled")?;

  assert!(!polled.lines.is_empty(), "the batch holds the run's lines");
  assert!(
    polled.messages.is_none(),
    "no stream carried the run, so no line was rendered"
  );
  assert_eq!(
    polled.notes.len(),
    polled.lines.len(),
    "every line was noted off the lock"
  );

  Ok(())
}

#[test]
fn a_tail_renders_for_a_stream_that_opened_since_it_was_planned() -> Checked {
  let (_root, store, mut attempt) = live(1861)?;
  let run = attempt.run();
  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let _ = crate::locked(&columns).insert(run, RunColumns::default().with_sealed(false));
  let hub = Hub::new(1 << 12, usize::MAX);
  let mut tails = HashMap::new();

  plan_tails(&mut tails, &BTreeSet::new(), &crate::locked(&columns));
  let tail = tails.get_mut(&run).ok_or("the kept run is tailed")?;
  poll_tail(&store, &columns, &hub, &run, tail, true);

  // A stream opens between two scans: the next poll renders its lines under the hub's lock, and the one after it
  // renders them off the lock.
  let (_, mut receiver) = hub.subscribe(BTreeSet::from([run])).ok_or("subscribed")?;
  attempt.work(3)?;
  poll_tail(&store, &columns, &hub, &run, tail, false);
  let late = drained(&mut receiver);

  attempt.work(2)?;
  let ahead = read_tail(&store, &run, tail, false).ok_or("polled")?;

  assert!(!late.is_empty(), "the stream is sent the lines written after it opened");
  assert!(
    ahead.messages.is_some_and(|messages| !messages.is_empty()),
    "rendered off the lock from then on"
  );

  Ok(())
}

/// What a server over a scratch store shares, with no listener behind it.
fn shared() -> Result<(tempfile::TempDir, Arc<Shared>), Failure> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = crate::http::DashOptions {
    port: 0,
    registry: Some(the_hub::testing::registry()),
    ..crate::http::DashOptions::default()
  };
  let host = crate::http::HostInfo::default();
  let shared = crate::http::shared(&store, host, &options, SocketAddr::from(([127, 0, 0, 1], 0)))?;

  Ok((root, Arc::new(shared)))
}

#[test]
fn stop_returns_at_once_while_the_scan_waits_its_tick() -> Checked {
  let (_root, shared) = shared()?;
  let tailer = Tailer::with_tick(Arc::clone(&shared), Duration::from_secs(10))?;
  std::thread::sleep(Duration::from_millis(100));

  let started = Instant::now();
  tailer.stop()?;

  assert!(
    started.elapsed() < Duration::from_secs(1),
    "stopped in {:?}",
    started.elapsed()
  );

  Ok(())
}

#[test]
fn the_scan_runs_on_its_own_named_thread() -> Checked {
  let (_root, shared) = shared()?;
  let (_, _receiver) = shared.hub.subscribe(BTreeSet::new()).ok_or("subscribed")?;
  let tailer = Tailer::with_tick(Arc::clone(&shared), Duration::from_millis(10))?;

  let deadline = Instant::now() + Duration::from_secs(10);

  while shared.hub.scanned().is_none() && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(10));
  }

  tailer.stop()?;

  let scanned = shared.hub.scanned().ok_or("a scan was published")?;
  assert_eq!(scanned.scan, 0, "the first scan");
  assert!(scanned.summaries.is_empty() && scanned.rows.is_empty() && !scanned.now.is_empty());

  let threads = counts::scan_threads(shared.store.root());
  assert!(!threads.is_empty(), "the scans ran");
  assert!(
    threads.iter().all(|name| name == "the-dash-scan"),
    "on the scan thread alone: {threads:?}"
  );

  Ok(())
}
