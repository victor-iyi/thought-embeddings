//! One job as the page sees it: its id, its state, the view the API and the stream send, and the ring that keeps the
//! newest of its output.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use the_store::{Closed, Id, Key};

use super::Kind;
use super::action::Group;

/// A job's id: `j` and a number, unique within one server's life.
///
/// # Examples
///
/// ```
/// use the_dash::ops::JobId;
///
/// let id: JobId = "j7".parse()?;
///
/// assert_eq!(id, "j7");
/// assert!("7".parse::<JobId>().is_err());
/// # Ok::<(), the_store::InvalidId>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
#[id(validate = job_id)]
pub struct JobId(String);

impl JobId {
  /// The id of the `n`th job.
  pub(crate) fn nth(n: u64) -> Self {
    Self(format!("j{n}"))
  }
}

/// Checks that `text` is `j` and a number.
fn job_id(text: &str) -> Result<(), &'static str> {
  match text.strip_prefix('j') {
    Some(digits) if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) => Ok(()),
    _ => Err("a job's id is `j` and a number"),
  }
}

/// Where a job is in its life.
///
/// # Examples
///
/// ```
/// use the_dash::ops::JobState;
///
/// assert!(JobState::Cancelled.finished());
/// assert!(!JobState::Paused.finished());
/// assert_eq!(JobState::Succeeded.to_string(), "succeeded");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
  /// Waiting for a slot.
  Queued,
  /// Its process runs.
  Running,
  /// Its process, or the run it trains, is paused.
  Paused,
  /// It exited with status 0.
  Succeeded,
  /// It exited otherwise, or did not start.
  Failed,
  /// It was cancelled before it ended on its own.
  Cancelled,
}

impl JobState {
  /// Whether the job has ended.
  ///
  /// # Examples
  ///
  /// Shown on [`JobState`].
  #[must_use]
  pub const fn finished(self) -> bool {
    matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
  }

  /// Whether the job holds a slot: its process runs, paused or not.
  pub(crate) const fn active(self) -> bool {
    matches!(self, Self::Running | Self::Paused)
  }
}

/// A job as the API and the stream send it.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct JobView {
  /// Its id.
  pub(crate) id: JobId,
  /// Its kind.
  pub(crate) kind: Kind,
  /// Its group.
  pub(crate) group: Group,
  /// What the page shows.
  pub(crate) label: String,
  /// The command, as a person would type it.
  pub(crate) argv: Vec<String>,
  /// Its state.
  pub(crate) state: JobState,
  /// Its process id while it runs.
  pub(crate) pid: Option<u32>,
  /// When it started, 0 before.
  pub(crate) started_unix_ms: u64,
  /// When it ended.
  pub(crate) ended_unix_ms: Option<u64>,
  /// Its exit status, when it exited with one.
  pub(crate) exit_code: Option<i32>,
  /// The run it trains, once known.
  pub(crate) run: Option<Key>,
  /// The milliseconds it has spent paused, the current pause included.
  pub(crate) paused_ms: u64,
  /// The bytes of output it has written.
  pub(crate) log_bytes: u64,
}

/// A read of a job's output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct LogRead {
  /// The offset of the first byte returned.
  pub(crate) from: u64,
  /// The offset past the last byte returned.
  pub(crate) to: u64,
  /// The bytes, as text.
  pub(crate) text: String,
  /// The offset of the oldest byte still held.
  pub(crate) dropped_before: u64,
}

/// The newest bytes of a job's output, at most a fixed number, with the offset of each from the first byte written.
#[derive(Debug)]
pub(crate) struct Ring {
  /// The bytes held.
  bytes: VecDeque<u8>,
  /// The bytes written before the oldest held.
  dropped: u64,
  /// The most bytes held.
  capacity: usize,
}

impl Ring {
  /// An empty ring of `capacity` bytes, at least one.
  pub(crate) fn new(capacity: usize) -> Self {
    Self {
      bytes: VecDeque::new(),
      dropped: 0,
      capacity: capacity.max(1),
    }
  }

  /// Appends `chunk`, letting go of the oldest bytes past the capacity.
  pub(crate) fn push(&mut self, chunk: &[u8]) {
    let kept = &chunk[chunk.len().saturating_sub(self.capacity)..];
    let over = (self.bytes.len() + kept.len()).saturating_sub(self.capacity);

    self.bytes.drain(..over);
    self.dropped += (over + chunk.len() - kept.len()) as u64;
    self.bytes.extend(kept);
  }

  /// The offset past the newest byte.
  pub(crate) fn end(&self) -> u64 {
    self.dropped + self.bytes.len() as u64
  }

  /// The offset of the oldest byte held.
  pub(crate) const fn start(&self) -> u64 {
    self.dropped
  }

  /// At most `max` bytes from offset `from` (moved up to the oldest held), cut before a character split at the end.
  pub(crate) fn read(&self, from: u64, max: usize) -> (u64, u64, String) {
    let from = from.clamp(self.dropped, self.end());
    let skip = usize::try_from(from - self.dropped).unwrap_or(usize::MAX);
    let end = skip.saturating_add(max).min(self.bytes.len());

    // The ring is at most two slices: copy the asked range out of each, once.
    let (front, back) = self.bytes.as_slices();
    let mut bytes = Vec::with_capacity(end.saturating_sub(skip));

    if skip < front.len() {
      bytes.extend_from_slice(&front[skip..end.min(front.len())]);
    }

    if end > front.len() {
      bytes.extend_from_slice(&back[skip.saturating_sub(front.len())..end - front.len()]);
    }

    bytes.truncate(whole_characters(&bytes));
    let to = from + bytes.len() as u64;
    let text = String::from_utf8(bytes).unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());

    (from, to, text)
  }

  /// Gives back the memory the ring holds past its bytes, once no byte is added: a finished job's.
  pub(crate) fn shrink(&mut self) {
    self.bytes.shrink_to_fit();
  }
}

// A read that stops inside a character would send half of it now and half next time, each replaced; stopping before
// it sends the character whole with the next read. Bytes that are not UTF-8 at all are sent as they are, replaced.
/// How many of `bytes` to send: all, but for a character the end cuts in two.
fn whole_characters(bytes: &[u8]) -> usize {
  match std::str::from_utf8(bytes) {
    Err(error) if error.error_len().is_none() && error.valid_up_to() > 0 => error.valid_up_to(),
    _ => bytes.len(),
  }
}

/// The run a training command names in `line`: `run=KEY` in its log, or `hit NAME (KEY)` and `finished NAME (KEY)`
/// in its report.
pub(crate) fn run_named(line: &str) -> Option<Key> {
  let line = line.trim_end();
  let keyed = line.find("run=").map(|at| &line[at + "run=".len()..]).and_then(|rest| {
    let end = rest
      .find(|character: char| !character.is_ascii_hexdigit())
      .unwrap_or(rest.len());

    (end == KEY_HEX).then(|| &rest[..end])
  });
  let reported = || {
    let reports = line.starts_with("hit ") || line.starts_with("finished ");
    let inner = line.strip_suffix(')')?;
    let hex = inner.get(inner.len().checked_sub(KEY_HEX)?..)?;

    (reports && inner[..inner.len() - KEY_HEX].ends_with('(')).then_some(hex)
  };

  keyed.or_else(reported)?.parse().ok()
}

/// The hex characters of a key.
const KEY_HEX: usize = 64;

#[cfg(test)]
mod tests {
  use super::{JobId, Ring, run_named};

  #[test]
  fn a_ring_keeps_the_newest_bytes_and_counts_the_ones_it_let_go() {
    let mut ring = Ring::new(8);

    ring.push(b"hello ");
    ring.push(b"world");

    assert_eq!((ring.start(), ring.end()), (3, 11));
    assert_eq!(
      ring.read(0, 100),
      (3, 11, "lo world".to_owned()),
      "a read before the oldest starts there"
    );
    assert_eq!(ring.read(6, 2), (6, 8, "wo".to_owned()));

    ring.push(b"0123456789ab");

    assert_eq!(
      (ring.start(), ring.end()),
      (15, 23),
      "a chunk past the capacity keeps its own tail"
    );
    assert_eq!(ring.read(23, 10).2, "", "nothing past the end");
  }

  #[test]
  fn a_read_never_cuts_a_character_in_two() {
    let mut ring = Ring::new(64);
    ring.push("é!".as_bytes());

    assert_eq!(
      ring.read(0, 1),
      (0, 1, "\u{fffd}".to_owned()),
      "one byte alone is no character"
    );
    assert_eq!(ring.read(0, 2), (0, 2, "é".to_owned()));

    ring.push(&[b'a', 0xc3]);

    assert_eq!(
      ring.read(3, 10),
      (3, 4, "a".to_owned()),
      "the half character waits for its other half"
    );
  }

  #[test]
  fn a_run_is_read_from_the_log_line_or_the_report_that_names_it() {
    let key = "209c86e463b434dd6d851cb62c481f03cd437447ca3f2b40208fa9111a2f2cd5";

    for line in [
      format!("  0.2s  INFO the_train::lifecycle::attempt: train run started run={key} attempt=1"),
      format!("hit demo/base/demo/loso/S2/1 ({key})\n"),
      format!("finished demo/base/demo/loso/S2/1 ({key})"),
    ] {
      assert_eq!(run_named(&line).map(|run| run.to_hex()), Some(key.to_owned()), "{line}");
    }

    for line in [
      format!("INFO the_text::targets: text targets model=tiny-bert key={key}"),
      format!("run=({key}0)"),
      "run 209c86e463b434dd (demo/base/demo/loso/S2/1)".to_owned(),
      format!("held out ({key})"),
    ] {
      assert_eq!(run_named(&line), None, "{line}");
    }
  }

  #[test]
  fn job_ids_count_from_the_server_start() {
    assert_eq!(JobId::nth(7), "j7");
    assert!("jx".parse::<JobId>().is_err());
  }
}
