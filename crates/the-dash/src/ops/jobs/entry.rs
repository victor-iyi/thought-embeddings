//! One job of the list: its view, its output ring, how it was paused, and the run it trains as its output names it.

use the_store::Cancel;

use super::PausedBy;
use crate::ops::job::{JobState, JobView, Ring, run_named};

/// One job.
#[derive(Debug)]
pub(super) struct Entry {
  /// What the API sends, but the log's size.
  pub(super) view: JobView,
  /// The arguments after the binary and its `--store`.
  pub(super) args: Vec<String>,
  /// Its output.
  pub(super) log: Ring,
  /// The offset of output already announced on the stream.
  pub(super) sent: u64,
  /// How it was paused.
  pub(super) paused_by: Option<PausedBy>,
  /// Whether a cancel was asked.
  pub(super) cancel_asked: bool,
  /// Fired to kill its process.
  pub(super) kill: Cancel,
  /// The end of its output past the last full line, while the run it trains is looked for in it.
  pub(super) carry: Vec<u8>,
  /// The slots of its kind it takes, at most all of them.
  pub(super) slots: usize,
  /// When its current pause began.
  pub(super) paused_since: Option<u64>,
  /// When a control of the job last took effect: a read of its run begun before then is older than the job.
  pub(super) controlled: Option<std::time::Instant>,
}

impl Entry {
  /// The view, with the log's size and the current pause.
  pub(super) fn view(&self) -> JobView {
    let pausing = self
      .paused_since
      .map_or(0, |since| the_store::now_unix_ms().saturating_sub(since));

    JobView {
      log_bytes: self.log.end(),
      paused_ms: self.view.paused_ms + pausing,
      ..self.view.clone()
    }
  }

  /// Pauses it, `by` its run or a signal, if it runs.
  pub(super) fn pause(&mut self, by: PausedBy) {
    if self.view.state.active() {
      self.paused_by = Some(by);
      self.view.state = JobState::Paused;
      self.paused_since.get_or_insert_with(the_store::now_unix_ms);
    }
  }

  /// Resumes it, if it is paused, adding the pause to its time paused.
  pub(super) fn unpause(&mut self) {
    if self.view.state.active() {
      self.view.state = JobState::Running;
    }

    self.paused_by = None;

    if let Some(since) = self.paused_since.take() {
      self.view.paused_ms += the_store::now_unix_ms().saturating_sub(since);
    }
  }

  /// Looks for the run it trains in `bytes`, its newest output, line by line; whether it was found now.
  pub(super) fn learn_run(&mut self, bytes: &[u8]) -> bool {
    if self.view.run.is_some() || !self.view.kind.trains_one_run() {
      return false;
    }

    self.carry.extend_from_slice(bytes);
    let whole = self
      .carry
      .iter()
      .rposition(|&byte| byte == b'\n')
      .map_or(0, |at| at + 1);
    let run = String::from_utf8_lossy(&self.carry[..whole])
      .lines()
      .find_map(run_named);
    self.carry.drain(..whole);

    // A line longer than any that names a run is no use: let it go rather than hold it.
    if self.carry.len() > RUN_LINE {
      self.carry.clear();
    }

    if run.is_some() {
      self.view.run = run;
      self.carry = Vec::new();
    }

    run.is_some()
  }
}

/// The longest line of output the run is looked for in.
const RUN_LINE: usize = 4 << 10;
