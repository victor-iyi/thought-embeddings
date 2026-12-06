//! The ring of training scalars: device scalars queued step by step, each step's read issued when it is queued and
//! resolved once it is old enough, so a read never waits for the step the device is still computing.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use burn::tensor::{Tensor, TensorData};
use the_compute::Backend;
use the_store::wait::park_on;

/// The total loss.
pub const LOSS_TOTAL: &str = "loss/total";
/// The EEG-to-text term.
pub const LOSS_E2T: &str = "loss/e2t";
/// The text-to-EEG term.
pub const LOSS_T2E: &str = "loss/t2e";
/// The variance term, unweighted.
pub const LOSS_VAR: &str = "loss/var";
/// The covariance term, unweighted.
pub const LOSS_COV: &str = "loss/cov";
/// The logit scale.
pub const SCALE: &str = "scale";
/// The learning rate of the update.
pub const LR: &str = "lr";
/// The global gradient norm before clipping.
pub const GRAD_NORM: &str = "grad/norm";
/// Real readings in the batch.
pub const BATCH_ANCHORS: &str = "batch/anchors";
/// Anchors whose band held too few candidates.
pub const BATCH_SHORT_BAND: &str = "batch/short_band";

/// Every scalar a step records: a closed set. No retrieval-like number is among them.
pub const SCALARS: [&str; 10] = [
  LOSS_TOTAL,
  LOSS_E2T,
  LOSS_T2E,
  LOSS_VAR,
  LOSS_COV,
  SCALE,
  LR,
  GRAD_NORM,
  BATCH_ANCHORS,
  BATCH_SHORT_BAND,
];

/// How often the ring waited on the device: the sync points of training, by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncPoints {
  /// Reads that waited for the newest step: every full drain, and a full ring that had nothing older to resolve.
  pub full: u64,
  /// Waits that resolved older entries only, the last updates left queued: one per lagged drain.
  pub lagged: u64,
  /// Lagged waits whose reads were not all done when first polled.
  pub pending: u64,
}

/// Updates a lagged drain leaves queued on every backend, until a measurement shows one stalls on it.
pub(crate) const DEFAULT_LAG: usize = 2;

// Every backend takes the default until a measurement on its devices shows a lagged read stalls there.
/// Updates a lagged drain leaves queued on `backend`'s devices.
pub(crate) const fn lag_for(_backend: Backend) -> usize {
  DEFAULT_LAG
}

/// Every step's scalars since the last drain, oldest first, each with its update.
pub type Scalars = Vec<(u64, BTreeMap<&'static str, f64>)>;

/// The future of a device read, its error kept as text.
type ReadFuture = Pin<Box<dyn Future<Output = Result<TensorData, String>> + Send>>;

/// A device read issued early: Burn's read future, polled once, or its result once ready.
pub(crate) struct IssuedRead {
  /// The future while it runs; its result once it is done.
  state: ReadState,
  /// Whether the first poll, at issue, found the read done.
  first_poll_ready: bool,
}

/// Where an issued read stands.
enum ReadState {
  /// Still running.
  Running(ReadFuture),
  /// Done.
  Done(Result<TensorData, String>),
}

impl IssuedRead {
  /// Issues the read of `tensor`: Burn's read future, polled once with a waker that does nothing, so the read is
  /// submitted now and never waited for here.
  pub(crate) fn issue<const D: usize>(tensor: Tensor<D>) -> Self {
    // Burn's read future is many kilobytes on some backends; boxed on its own, the wrapper that turns its error into
    // text stays a pointer and a few bytes, instead of carrying the whole read inline.
    let read = Box::pin(tensor.into_data_async());
    let mut future: ReadFuture = Box::pin(async move { read.await.map_err(|error| error.to_string()) });
    let mut context = Context::from_waker(Waker::noop());

    match future.as_mut().poll(&mut context) {
      Poll::Ready(result) => Self {
        state: ReadState::Done(result),
        first_poll_ready: true,
      },
      Poll::Pending => Self {
        state: ReadState::Running(future),
        first_poll_ready: false,
      },
    }
  }

  /// Whether the read was done at its first poll, when it was issued.
  #[cfg_attr(
    not(feature = "testing"),
    expect(dead_code, reason = "only the testing read probe asks it")
  )]
  pub(crate) const fn first_poll_ready(&self) -> bool {
    self.first_poll_ready
  }

  /// The read's data, or its error's text; waits for it when it is still running.
  pub(crate) fn into_result(self) -> Result<TensorData, String> {
    match self.state {
      ReadState::Done(result) => result,
      ReadState::Running(future) => park_on(future),
    }
  }

  /// Polls a running read once with `context`; true once it is done.
  fn poll(&mut self, context: &mut Context<'_>) -> bool {
    match &mut self.state {
      ReadState::Done(_) => true,
      ReadState::Running(future) => match future.as_mut().poll(context) {
        Poll::Ready(result) => {
          self.state = ReadState::Done(result);

          true
        }
        Poll::Pending => false,
      },
    }
  }
}

impl std::fmt::Debug for IssuedRead {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("IssuedRead")
      .field("done", &matches!(self.state, ReadState::Done(_)))
      .field("first_poll_ready", &self.first_poll_ready)
      .finish()
  }
}

/// Resolves every unfinished read of `reads` in one [`park_on`] (one sync point); returns whether any was still
/// pending when first polled there.
pub(crate) fn resolve_all(reads: &mut [IssuedRead]) -> bool {
  /// Polls every unfinished read, by position, until all are done.
  struct Join<'a> {
    /// The reads.
    reads: &'a mut [IssuedRead],
    /// Whether a poll has run yet.
    polled: bool,
    /// Whether the first poll left a read unfinished.
    pending: bool,
  }

  impl Future for Join<'_> {
    type Output = bool;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<bool> {
      let mut done = true;

      for read in self.reads.iter_mut() {
        done &= read.poll(context);
      }

      if !self.polled {
        self.polled = true;
        self.pending = !done;
      }

      if done { Poll::Ready(self.pending) } else { Poll::Pending }
    }
  }

  park_on(Join {
    reads,
    polled: false,
    pending: false,
  })
}

/// One step's scalars: some still on the device, some known on the host.
#[derive(Debug, Default)]
pub(super) struct Entry {
  /// The update the step belongs to.
  pub(super) update: u64,
  /// Device scalars, `[1]` each, detached from any graph.
  pub(super) device: Vec<(&'static str, Tensor<1>)>,
  /// Host values.
  pub(super) host: Vec<(&'static str, f64)>,
}

/// A queued step: its read issued, its host values kept.
#[derive(Debug)]
struct Queued {
  /// The update the step belongs to.
  update: u64,
  /// The names of its device scalars, in the read's order.
  names: Vec<&'static str>,
  /// The read of its device scalars, one tensor; `None` when it has none.
  read: Option<IssuedRead>,
  /// Host values.
  host: Vec<(&'static str, f64)>,
}

/// Steps' scalars, each step's read issued when it is queued and resolved at a drain.
///
/// At most `capacity` steps wait on the device. When one more arrives, the waiting steps old enough to resolve are
/// read first, or every waiting step when none is: that read is the back-pressure that keeps the step thread at most
/// `capacity` steps ahead of the last read. Values read that way wait on the host for the next drain, up to
/// `HOST_STEPS` times `capacity` steps; older ones are dropped and counted, so a caller that never drains cannot grow
/// memory without bound.
#[derive(Debug)]
pub(super) struct Ring {
  /// The most steps waiting on the device.
  capacity: usize,
  /// Updates a lagged resolution leaves queued, the newest included; 0 resolves every step.
  lag: usize,
  /// Steps waiting on the device, oldest first.
  waiting: VecDeque<Queued>,
  /// The newest update queued.
  newest: Option<u64>,
  /// Steps read to the host and not yet drained.
  read: VecDeque<(u64, BTreeMap<&'static str, f64>)>,
  /// Steps dropped from `read` before a drain took them.
  dropped: u64,
  /// The first read that failed, reported at the next drain.
  failed: Option<String>,
  /// The sync points so far.
  sync: SyncPoints,
}

/// How many rings' worth of read steps may wait on the host for a drain.
const HOST_STEPS: usize = 8;

impl Ring {
  /// An empty ring of `capacity` steps (at least 1) that resolves every step when full.
  pub(super) fn new(capacity: usize) -> Self {
    let capacity = capacity.max(1);

    Self {
      capacity,
      lag: 0,
      waiting: VecDeque::with_capacity(capacity),
      newest: None,
      read: VecDeque::new(),
      dropped: 0,
      failed: None,
      sync: SyncPoints::default(),
    }
  }

  /// Sets the updates a full ring leaves queued.
  pub(super) const fn set_lag(&mut self, lag: usize) {
    self.lag = lag;
  }

  /// Queues one step's scalars and issues their read; resolves the waiting ones first when the ring is full.
  pub(super) fn push(&mut self, entry: Entry) {
    if self.waiting.len() >= self.capacity && !self.resolve(self.lag) {
      self.resolve(0);
    }

    let (names, scalars): (Vec<&'static str>, Vec<Tensor<1>>) = entry.device.into_iter().unzip();
    let read = (!scalars.is_empty()).then(|| IssuedRead::issue(Tensor::cat(scalars, 0)));

    self.newest = Some(self.newest.map_or(entry.update, |newest| newest.max(entry.update)));
    self.waiting.push_back(Queued {
      update: entry.update,
      names,
      read,
      host: entry.host,
    });
  }

  /// Steps dropped because no drain took them in time.
  pub(super) const fn dropped(&self) -> u64 {
    self.dropped
  }

  /// The sync points so far.
  #[cfg(feature = "testing")]
  pub(super) const fn sync_points(&self) -> SyncPoints {
    self.sync
  }

  /// Every step's scalars since the last drain, oldest first: one wait on the device for all waiting steps.
  pub(super) fn drain(&mut self) -> Result<Scalars, String> {
    self.drain_lagged(0)
  }

  /// Every step's scalars since the last drain that is at least `lag` updates older than the newest, oldest first:
  /// one wait on the device for all of them, the newer steps left queued. At `lag` 0 this is [`drain`](Self::drain).
  pub(super) fn drain_lagged(&mut self, lag: usize) -> Result<Scalars, String> {
    self.resolve(lag);

    if let Some(error) = self.failed.take() {
      self.read.clear();

      return Err(error);
    }

    Ok(self.read.drain(..).collect())
  }

  /// Resolves every waiting step at least `lag` updates older than the newest, in one wait, and moves them to `read`;
  /// false when none is. A wait at `lag` 0 counts as full, any other as lagged.
  fn resolve(&mut self, lag: usize) -> bool {
    let newest = self.newest.unwrap_or(0);
    let old_enough = self
      .waiting
      .iter()
      .take_while(|queued| queued.update.saturating_add(lag as u64) <= newest)
      .count();

    if old_enough == 0 {
      return false;
    }

    let mut steps: Vec<Queued> = self.waiting.drain(..old_enough).collect();
    let mut reads: Vec<IssuedRead> = steps.iter_mut().filter_map(|queued| queued.read.take()).collect();
    let pending = resolve_all(&mut reads);

    if lag == 0 {
      self.sync.full += 1;
    } else {
      self.sync.lagged += 1;
      self.sync.pending += u64::from(pending);
    }

    let mut reads = reads.into_iter();

    for queued in steps {
      let mut row: BTreeMap<&'static str, f64> = queued.host.into_iter().collect();

      if !queued.names.is_empty() {
        let values = reads
          .next()
          .ok_or_else(|| "a step's read went missing".to_owned())
          .and_then(IssuedRead::into_result)
          .and_then(|data| {
            data
              .convert::<f32>()
              .try_into_vec::<f32>()
              .map_err(|error| error.to_string())
          });

        match values {
          Ok(values) => {
            let mut values = values.into_iter();

            for name in queued.names {
              row.insert(name, values.next().map_or(f64::NAN, f64::from));
            }
          }
          Err(error) => {
            self.failed.get_or_insert(error);
            continue;
          }
        }
      }

      self.read.push_back((queued.update, row));
    }

    while self.read.len() > HOST_STEPS * self.capacity {
      self.read.pop_front();
      self.dropped += 1;
    }

    true
  }
}

#[cfg(test)]
impl Ring {
  /// Queues a step of update `update` whose read failed with `reason`, as a device read can.
  pub(super) fn push_failed(&mut self, update: u64, reason: &str) {
    self.newest = Some(self.newest.map_or(update, |newest| newest.max(update)));
    self.waiting.push_back(Queued {
      update,
      names: vec![LOSS_TOTAL],
      read: Some(IssuedRead {
        state: ReadState::Done(Err(reason.to_owned())),
        first_poll_ready: true,
      }),
      host: Vec::new(),
    });
  }
}
