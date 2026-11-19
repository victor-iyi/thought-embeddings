//! The tailer: one thread that reads four times a second the journals some stream carries or whose run, still without
//! a record, has its columns kept (a listing and a size per stretch file, and a read from the last offset to the last
//! whole line when it grew), scans the run list once a second while a stream is open, and lists the tier's claims on
//! their own timer.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use the_runs::list::RunSummary;
use the_store::{Key, Store};

use super::hub::Hub;
use super::{Message, StreamError};
use crate::api::{Columns, Growing, Plans, Row, now_message, settle};
use crate::error::DashError;
use crate::http::Shared;

/// How often the open journals are read.
const TICK: Duration = Duration::from_millis(250);

/// How many ticks between two scans of the run list: once a second.
const SCAN_EVERY: u64 = 4;

/// The most bytes read from one stretch file in one tick; the rest waits for the next.
const READ_LIMIT: u64 = 64 << 20;

/// The bytes read at a time when looking back from a file's end for its last line break.
const BACK_CHUNK: u64 = 4096;

/// The run list as the 1 Hz scan reads it: [`the_runs::list()`], which reads pins, live folders and one small JSON per
/// run, walks no chain, reads no tier manifest and lists no claim.
///
/// # Errors
///
/// The errors of [`the_runs::list()`].
pub(super) fn scan(store: &Store) -> Result<Vec<RunSummary>, DashError> {
  Ok(the_runs::list(store)?)
}

/// Where the tailer is in one run's journal: the offset read up to, by stretch file. A run first tailed for a stream
/// is read from the start of its open stretch, and the stream drops what it sent already; one tailed only for its kept
/// columns starts where the columns' read ended.
#[derive(Debug, Default)]
struct Tail {
  /// The offset read up to, by stretch file.
  offsets: BTreeMap<PathBuf, u64>,
  /// The insert of the run's kept columns this tail has caught up with; `None` while none is kept.
  columns: Option<u64>,
}

impl Tail {
  /// Catches up with `growing`, the run's kept columns if any: columns kept since the last read were built while
  /// this tail read on, and the lines it read then were dropped, so it reads again from where their read ended (each
  /// file the read did not see from its start). The columns drop by `seq` what they hold, and a stream what it sent.
  fn catch_up(&mut self, growing: Option<Growing<'_>>) {
    let Some(growing) = growing else {
      self.columns = None;
      return;
    };

    if self.columns == Some(growing.generation) {
      return;
    }

    for (path, offset) in &mut self.offsets {
      *offset = (*offset).min(growing.tail_from.get(path).copied().unwrap_or(0));
    }

    self.columns = Some(growing.generation);
  }
}

/// What the tailer remembers from one scan to the next.
#[derive(Debug, Default)]
struct Scanned {
  /// Each run's row as it was last sent.
  rows: HashMap<Key, String>,
  /// The `now` data as it was last sent.
  now: String,
  /// The plans read so far.
  plans: Plans,
}

/// The tailer's thread.
#[derive(Debug)]
pub(crate) struct Tailer {
  /// Set to stop it.
  stop: Arc<AtomicBool>,
  /// The thread.
  thread: Option<JoinHandle<()>>,
}

impl Tailer {
  /// Starts the tailer over `shared`; it holds `shared` weakly and leaves when the server is gone or stops.
  ///
  /// # Errors
  ///
  /// [`StreamError::Tailer`] when the thread cannot start.
  pub(crate) fn start(shared: Arc<Shared>) -> Result<Self, StreamError> {
    let stop = Arc::new(AtomicBool::new(false));
    let weak = Arc::downgrade(&shared);
    drop(shared);

    let thread = {
      let stop = Arc::clone(&stop);

      std::thread::Builder::new()
        .name("the-dash-tailer".to_owned())
        .spawn(move || run(&weak, &stop))
        .map_err(|error| StreamError::Tailer(error.to_string()))?
    };

    Ok(Self {
      stop,
      thread: Some(thread),
    })
  }

  /// Stops the tailer and waits for it.
  ///
  /// # Errors
  ///
  /// [`StreamError::Tailer`] when its thread panicked.
  pub(crate) fn stop(mut self) -> Result<(), StreamError> {
    self.stop.store(true, Ordering::SeqCst);

    match self.thread.take() {
      Some(thread) => thread
        .join()
        .map_err(|_| StreamError::Tailer("its thread panicked".to_owned())),
      None => Ok(()),
    }
  }
}

impl Drop for Tailer {
  fn drop(&mut self) {
    self.stop.store(true, Ordering::SeqCst);
  }
}

/// The tailer's loop.
fn run(shared: &Weak<Shared>, stop: &AtomicBool) {
  let mut tails: HashMap<Key, Tail> = HashMap::new();
  let mut scanned = Scanned::default();
  let mut tick: u64 = 0;

  while !stop.load(Ordering::SeqCst) {
    let Some(shared) = shared.upgrade() else { return };

    if shared.stopping.load(Ordering::SeqCst) {
      return;
    }

    if tick.is_multiple_of(SCAN_EVERY) {
      // With no stream open nobody reads the messages: the latest kept stay, and the first scan after a stream
      // opens sends what changed since them, which is what that stream was sent first.
      if shared.hub.subscribed()
        && let Err(error) = scan_and_send(&shared, &mut scanned)
      {
        tracing::warn!(%error, "the scan of the run list failed");
      }

      let streamed = shared.hub.wanted();

      plan_tails(&mut tails, streamed, &crate::locked(&shared.columns));
    }

    // Each open run in turn: a stat per stretch file, and a read only when one grew.
    for (run, tail) in &mut tails {
      read_new(&shared.store, &shared.columns, &shared.hub, run, tail);
    }

    // The claims' own timer: a listing at most once per period, apart from the scan.
    shared.claims.poll(Instant::now());

    drop(shared);
    tick += 1;
    std::thread::sleep(TICK);
  }
}

/// Keeps the tails of the journals a line must reach, a stream that carries its run (`streamed`) or kept `columns` of
/// a run with no record yet, and starts the missing ones: a stream's from the start of the open stretch, one only for
/// kept columns where their read ended. A tail already running stays where it is.
fn plan_tails(tails: &mut HashMap<Key, Tail>, streamed: BTreeSet<Key>, columns: &Columns) {
  let mut wanted: HashMap<Key, Tail> = streamed.into_iter().map(|run| (run, Tail::default())).collect();

  for (run, growing) in columns.growing() {
    if wanted.contains_key(run) {
      continue;
    }

    // Only a new tail needs its start, and starts caught up: one already running catches up as it reads.
    let tail = if tails.contains_key(run) {
      Tail::default()
    } else {
      Tail {
        offsets: growing.tail_from.clone(),
        columns: Some(growing.generation),
      }
    };

    wanted.insert(*run, tail);
  }

  tails.retain(|run, _| wanted.contains_key(run));

  for (run, tail) in wanted {
    tails.entry(run).or_insert(tail);
  }
}

/// The events stretch files of `run`'s live folder, sorted; none when it has no live folder.
fn stretch_files(store: &Store, run: &Key) -> Vec<PathBuf> {
  let Ok(dir) = the_runs::live::folder(store, run) else {
    return Vec::new();
  };
  let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map_or_default(|listing| {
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

/// Where each events stretch file of `run`'s live folder ends its whole lines now: taken before a read of the run's
/// journal, it is where a tail starts that reads nothing twice and misses no line.
pub(crate) fn stretch_ends(store: &Store, run: &Key) -> BTreeMap<PathBuf, u64> {
  stretch_files(store, run)
    .into_iter()
    .filter_map(|path| whole_end(&path).ok().map(|end| (path, end)))
    .collect()
}

/// The offset just past the last line break of `path`: a line still being written is left to the tail.
fn whole_end(path: &Path) -> std::io::Result<u64> {
  let mut file = File::open(path)?;
  let mut end = file.metadata()?.len();
  let mut chunk = Vec::new();

  // Lines end with their break, so this is nearly always one read of the file's last bytes.
  while end > 0 {
    let take = end.min(BACK_CHUNK);
    let start = end - take;
    file.seek(SeekFrom::Start(start))?;
    chunk.clear();
    (&mut file).take(take).read_to_end(&mut chunk)?;

    if let Some(last) = chunk.iter().rposition(|byte| *byte == b'\n') {
      return Ok(start + last as u64 + 1);
    }

    end = start;
  }

  Ok(0)
}

/// Reads what `run`'s stretch files gained since the last tick, adds each whole line to the run's kept columns, and
/// sends it to the streams that carry the run.
fn read_new(store: &Store, columns: &Mutex<Columns>, hub: &Hub, run: &Key, tail: &mut Tail) {
  tail.catch_up(crate::locked(columns).growing_one(run));

  let files = stretch_files(store, run);

  tail.offsets.retain(|path, _| files.contains(path));

  for path in files {
    let Ok(length) = std::fs::metadata(&path).map(|metadata| metadata.len()) else {
      continue;
    };
    let offset = tail.offsets.entry(path.clone()).or_insert(0);

    if length < *offset {
      *offset = 0;
    }

    if length == *offset {
      continue;
    }

    let Ok(bytes) = read_from(&path, *offset, (length - *offset).min(READ_LIMIT)) else {
      continue;
    };
    let whole = bytes.iter().rposition(|byte| *byte == b'\n').map_or(0, |last| last + 1);
    *offset += whole as u64;

    for raw in bytes[..whole]
      .split(|byte| *byte == b'\n')
      .filter(|raw| !raw.is_empty())
    {
      let Ok(text) = std::str::from_utf8(raw) else { continue };
      let Some(line) = super::line_of(text) else { continue };

      // Columns kept under another insert since the catch-up are left alone: the next read catches up with them.
      if let Some(generation) = tail.columns {
        crate::locked(columns).extend_kept(run, generation, &line);
      }

      hub.send(
        Some(run),
        &Message::Line {
          run: *run,
          seq: line.seq,
          text: Arc::from(text),
        },
      );
    }
  }
}

/// `count` bytes of `path` from `offset`.
fn read_from(path: &std::path::Path, offset: u64, count: u64) -> std::io::Result<Vec<u8>> {
  let mut file = File::open(path)?;
  file.seek(SeekFrom::Start(offset))?;

  let mut bytes = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
  file.take(count).read_to_end(&mut bytes)?;

  Ok(bytes)
}

/// Scans the run list once and sends what changed as `runs` and `now` messages.
///
/// # Errors
///
/// The errors of [`scan`] and of reading a plan or a pin.
fn scan_and_send(shared: &Shared, scanned: &mut Scanned) -> Result<(), DashError> {
  let mut summaries = scan(&shared.store)?;
  settle(shared, &mut summaries);

  // Each run's row is built once, for its own message and for the `now` data.
  let built: HashMap<Key, Row> = summaries
    .iter()
    .map(|summary| Ok((summary.key, Row::of(&shared.store, summary.clone())?)))
    .collect::<Result<_, DashError>>()?;
  let row_of = |summary: &RunSummary| {
    built
      .get(&summary.key)
      .cloned()
      .map_or_else(|| Row::of(&shared.store, summary.clone()), Ok)
  };
  let now = serde_json::to_string(&now_message(
    &shared.store,
    &mut scanned.plans,
    &summaries,
    shared.disk.as_ref(),
    Some(&shared.claims),
    row_of,
  )?)
  .map_err(the_runs::RunsError::Encode)?;

  let mut rows: HashMap<Key, String> = HashMap::with_capacity(summaries.len());
  let mut order = Vec::with_capacity(summaries.len());

  for summary in &summaries {
    let key = summary.key;
    let row = built
      .get(&key)
      .map(serde_json::to_string)
      .transpose()
      .map_err(the_runs::RunsError::Encode)?;
    order.push(key);
    rows.insert(key, row.unwrap_or_default());
  }

  let changed: Vec<&str> = order
    .iter()
    .filter(|key| scanned.rows.get(*key) != rows.get(*key))
    .filter_map(|key| rows.get(key).map(String::as_str))
    .collect();
  let removed: Vec<String> = scanned
    .rows
    .keys()
    .filter(|key| !rows.contains_key(*key))
    .map(|key| format!("\"{key}\""))
    .collect();

  if !changed.is_empty() || !removed.is_empty() {
    let message = format!(
      r#"{{"changed":[{}],"removed":[{}]}}"#,
      changed.join(","),
      removed.join(",")
    );
    shared.hub.send(None, &Message::Runs(Arc::from(message)));
  }

  if now != scanned.now {
    shared.hub.send(None, &Message::Now(Arc::from(now.as_str())));
  }

  let whole: Vec<&str> = order
    .iter()
    .filter_map(|key| rows.get(key).map(String::as_str))
    .collect();
  shared.hub.keep_latest(
    Arc::from(format!(r#"{{"changed":[{}],"removed":[]}}"#, whole.join(","))),
    Arc::from(now.as_str()),
  );

  scanned.rows = rows;
  scanned.now = now;

  Ok(())
}

#[cfg(test)]
mod tests;
