//! The ring of training scalars: device scalars queued step by step and read to the host in one transaction.

use std::collections::{BTreeMap, VecDeque};

use burn::tensor::Tensor;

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

/// Every step's scalars since the last drain, oldest first, each with its update.
pub type Scalars = Vec<(u64, BTreeMap<&'static str, f64>)>;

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

/// Steps' scalars, read once per drain.
///
/// At most `capacity` steps wait on the device. When one more arrives, every waiting step is read first, in one
/// transaction: that read is the back-pressure that keeps the step thread at most `capacity` steps ahead of the last
/// read. Values read that way wait on the host for the next drain, up to `HOST_STEPS` times `capacity` steps; older
/// ones are dropped and counted, so a caller that never drains cannot grow memory without bound.
#[derive(Debug)]
pub(super) struct Ring {
  /// The most steps waiting on the device.
  capacity: usize,
  /// Steps waiting on the device, oldest first.
  waiting: VecDeque<Entry>,
  /// Steps read to the host and not yet drained.
  read: VecDeque<(u64, BTreeMap<&'static str, f64>)>,
  /// Steps dropped from `read` before a drain took them.
  dropped: u64,
  /// The first read that failed, reported at the next drain.
  failed: Option<String>,
}

/// How many rings' worth of read steps may wait on the host for a drain.
const HOST_STEPS: usize = 8;

impl Ring {
  /// An empty ring of `capacity` steps (at least 1).
  pub(super) fn new(capacity: usize) -> Self {
    let capacity = capacity.max(1);

    Self {
      capacity,
      waiting: VecDeque::with_capacity(capacity),
      read: VecDeque::new(),
      dropped: 0,
      failed: None,
    }
  }

  /// Queues one step's scalars; reads the waiting ones first when the ring is full.
  pub(super) fn push(&mut self, entry: Entry) {
    if self.waiting.len() >= self.capacity {
      self.read_waiting();
    }

    self.waiting.push_back(entry);
  }

  /// Steps dropped because no drain took them in time.
  pub(super) const fn dropped(&self) -> u64 {
    self.dropped
  }

  /// Every step's scalars since the last drain, oldest first: one read of the device for all waiting steps.
  pub(super) fn drain(&mut self) -> Result<Scalars, String> {
    self.read_waiting();

    if let Some(error) = self.failed.take() {
      self.read.clear();

      return Err(error);
    }

    Ok(self.read.drain(..).collect())
  }

  /// Reads every waiting step's device scalars in one transaction and moves the steps to `read`.
  fn read_waiting(&mut self) {
    if self.waiting.is_empty() {
      return;
    }

    let scalars: Vec<Tensor<1>> = self
      .waiting
      .iter()
      .flat_map(|entry| entry.device.iter().map(|(_, value)| value.clone()))
      .collect();
    let values: Vec<f32> = if scalars.is_empty() {
      Vec::new()
    } else {
      match Tensor::cat(scalars, 0)
        .try_into_data()
        .map(|data| data.convert::<f32>().try_into_vec::<f32>())
      {
        Ok(Ok(values)) => values,
        Ok(Err(error)) => return self.fail(&error),
        Err(error) => return self.fail(&error),
      }
    };

    let mut values = values.into_iter();

    for entry in self.waiting.drain(..) {
      let mut row: BTreeMap<&'static str, f64> = entry.host.into_iter().collect();

      for (name, _) in entry.device {
        row.insert(name, values.next().map_or(f64::NAN, f64::from));
      }

      self.read.push_back((entry.update, row));
    }

    while self.read.len() > HOST_STEPS * self.capacity {
      self.read.pop_front();
      self.dropped += 1;
    }
  }

  /// Records a failed read and lets the waiting steps go.
  fn fail(&mut self, error: &dyn std::fmt::Display) {
    self.failed.get_or_insert_with(|| error.to_string());
    self.waiting.clear();
  }
}
