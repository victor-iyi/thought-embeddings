//! Resampling a frame's recordings as a pipeline: one recording computes while the one before it publishes.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::Scope;

use crate::error::ViewError;
use crate::resample::{Ratio, Resampled};
use crate::view::View;

/// One recording to resample: its position in the index, its stream and the ratio to the frame's rate.
#[derive(Debug, Clone, Copy)]
pub(super) struct Job {
  /// The recording's position in the dataset index.
  pub(super) position: usize,
  /// The stream's index in the recording.
  pub(super) stream: usize,
  /// The ratio from its rate to the frame's.
  pub(super) ratio: Ratio,
  /// The low-pass cutoff in Hz applied with it, when it filters more than the ratio needs.
  pub(super) lowpass_hz: Option<f64>,
}

/// How a frame's recordings that need it are resampled: each job's artifact, in job order.
pub(super) type Resampler = fn(&View, &[Job]) -> Result<Vec<Arc<Resampled>>, ViewError>;

// A resampling build is parallel inside and holds one bounded batch, so two computing side by side would double the
// memory for no gain; its publish needs no core. So recording `k + 1` starts once `k` has computed its samples and
// `k - 1` has returned: at most one computes and two are in flight. Each start is spawned by whichever of its two
// events comes last, so no job ever waits on another.
/// The recordings of one frame, resampled in order with each publish overlapping the next build.
struct Pipeline<'a> {
  /// The view that resamples them.
  view: &'a View,
  /// The recordings, in source order.
  jobs: &'a [Job],
  /// Each recording's result, once it returned.
  results: Vec<OnceLock<Result<Arc<Resampled>, ViewError>>>,
  /// Whether each recording's samples were reported computed.
  computed: Vec<AtomicBool>,
  /// Each recording's start events still awaited: its predecessor computed, and the one before that returned.
  gates: Vec<AtomicU8>,
  /// Set when a recording failed: no recording starts after it.
  failed: AtomicBool,
}

impl<'a> Pipeline<'a> {
  /// The pipeline over `jobs`, nothing started.
  fn new(view: &'a View, jobs: &'a [Job]) -> Self {
    let gates = (0..jobs.len())
      .map(|k| {
        AtomicU8::new(match k {
          0 => 0,
          1 => 1,
          _ => 2,
        })
      })
      .collect();

    Self {
      view,
      jobs,
      results: (0..jobs.len()).map(|_| OnceLock::new()).collect(),
      computed: (0..jobs.len()).map(|_| AtomicBool::new(false)).collect(),
      gates,
      failed: AtomicBool::new(false),
    }
  }

  /// Spawns recording `k` into `scope`, unless a recording failed or the view's token fired.
  fn start<'s>(&'s self, scope: &Scope<'s>, k: usize) {
    if self.failed.load(Ordering::SeqCst) || self.view.cancel().is_cancelled() {
      return;
    }

    scope.spawn(move |scope| self.run(scope, k));
  }

  /// Resamples recording `k`, then hands on its two start events.
  fn run<'s>(&'s self, scope: &Scope<'s>, k: usize) {
    let job = self.jobs[k];
    let result = self
      .view
      .resampled(job.position, job.stream, (job.ratio, job.lowpass_hz), &|| {
        self.computed(scope, k);
      });

    if result.is_err() {
      self.failed.store(true, Ordering::SeqCst);
    }

    // Each job sets its own result once; a second set cannot happen.
    let _ = self.results[k].set(result);

    // A failed build never reported computed: this releases its successor's gate, which then finds `failed` set.
    self.computed(scope, k);
    self.release(scope, k + 2);
  }

  /// Recording `k`'s samples are computed: the first report releases recording `k + 1`'s gate.
  fn computed<'s>(&'s self, scope: &Scope<'s>, k: usize) {
    if !self.computed[k].swap(true, Ordering::SeqCst) {
      self.release(scope, k + 1);
    }
  }

  /// One of recording `next`'s start events happened: the last of them starts it.
  fn release<'s>(&'s self, scope: &Scope<'s>, next: usize) {
    if let Some(gate) = self.gates.get(next)
      && gate.fetch_sub(1, Ordering::SeqCst) == 1
    {
      self.start(scope, next);
    }
  }
}

/// Each of `jobs` resampled by `view`, in order: one computing at a time, its publish overlapping the next build.
///
/// # Errors
///
/// The error of the lowest job that failed, after which no later job starts; [`ViewError::Cancelled`] once the
/// view's token fires.
pub(super) fn resample(view: &View, jobs: &[Job]) -> Result<Vec<Arc<Resampled>>, ViewError> {
  let pipeline = Pipeline::new(view, jobs);

  if !jobs.is_empty() {
    rayon::scope(|scope| pipeline.start(scope, 0));
  }

  // Jobs start in order and none starts after a failure, so the first job without a success is the lowest that
  // failed; one never started without a failure before it was stopped by the token.
  pipeline
    .results
    .into_iter()
    .map(|result| result.into_inner().unwrap_or(Err(ViewError::Cancelled)))
    .collect()
}

/// Each of `jobs` resampled by `view`, one after another: what the pipeline must equal.
///
/// # Errors
///
/// The error of the first job that fails.
#[cfg(test)]
pub(super) fn one_by_one(view: &View, jobs: &[Job]) -> Result<Vec<Arc<Resampled>>, ViewError> {
  jobs
    .iter()
    .map(|job| view.resampled(job.position, job.stream, (job.ratio, job.lowpass_hz), &|| ()))
    .collect()
}
