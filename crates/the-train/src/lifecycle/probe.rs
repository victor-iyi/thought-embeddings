//! The device probe's thread: one sample a second into a small bounded queue, which the loop drains into the run's
//! system stream between slices.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use the_runs::journal::EventSink;
use the_runs::probe::{Probe, SystemSample};

// A loop that stalls longer than this many seconds loses the newest samples; the sampler counts them, and the loop
// writes the count into the run's events as the `system/dropped` counter.
/// The most samples that wait for the loop.
const WAITING: usize = 8;

/// How often the probe is read.
const EVERY: Duration = Duration::from_secs(1);

/// The probe's thread and the queue it fills.
#[derive(Debug)]
pub(super) struct Sampler {
  /// The samples.
  samples: Receiver<SystemSample>,
  /// Dropped to stop the thread: its wait ends at once.
  stop: Option<SyncSender<()>>,
  /// The thread, joined on drop.
  thread: Option<JoinHandle<()>>,
  /// Samples the full queue turned away.
  dropped: Arc<AtomicU64>,
  /// The drops, the sampler's and the journal's, last written to the run's events.
  reported: u64,
}

impl Sampler {
  /// Starts sampling `probe`; `None` when the thread cannot start, and the run goes on without samples.
  pub(super) fn start(mut probe: Box<dyn Probe>) -> Option<Self> {
    let (sender, samples) = sync_channel(WAITING);
    let (stop, stopped) = sync_channel::<()>(0);
    let dropped = Arc::new(AtomicU64::new(0));
    let counting = Arc::clone(&dropped);

    // The thread sleeps until the next sample is due or the stop channel closes, whichever is first.
    let thread = std::thread::Builder::new().name("the-probe".to_owned()).spawn(move || {
      let mut next = Instant::now();

      loop {
        match stopped.recv_timeout(next.saturating_duration_since(Instant::now())) {
          Err(RecvTimeoutError::Timeout) => {}
          Ok(()) | Err(RecvTimeoutError::Disconnected) => return,
        }

        next += EVERY;

        match sender.try_send(probe.sample()) {
          Ok(()) => {}
          Err(TrySendError::Full(_)) => {
            counting.fetch_add(1, Ordering::Relaxed);
          }
          Err(TrySendError::Disconnected(_)) => return,
        }
      }
    });

    match thread {
      Ok(thread) => Some(Self {
        samples,
        stop: Some(stop),
        thread: Some(thread),
        dropped,
        reported: 0,
      }),
      Err(error) => {
        tracing::warn!(%error, "the probe's thread did not start; the run has no system samples");
        None
      }
    }
  }

  /// Hands every waiting sample to `sink`'s system stream; returns the samples dropped so far, the sampler's and the
  /// journal's together, when that count grew since the last call.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  pub(super) fn drain(&mut self, sink: &EventSink) -> Result<Option<u64>, the_runs::RunsError> {
    for sample in self.samples.try_iter() {
      sink.system(&sample)?;
    }

    let dropped = self.dropped.load(Ordering::Relaxed) + sink.dropped();

    if dropped == self.reported {
      return Ok(None);
    }

    self.reported = dropped;

    Ok(Some(dropped))
  }
}

impl Drop for Sampler {
  fn drop(&mut self) {
    drop(self.stop.take());

    if let Some(thread) = self.thread.take()
      && thread.join().is_err()
    {
      tracing::warn!("the probe's thread panicked");
    }
  }
}
