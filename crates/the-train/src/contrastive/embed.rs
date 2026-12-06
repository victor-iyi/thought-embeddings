//! Readings through the model with dropout off, a batch at a time, back on the host: what validation and the
//! held-out evaluation score.

use std::collections::VecDeque;

use burn::tensor::Tensor;
use the_compute::Compute;
use the_nn::batch::{DeviceBatch, FitOp};
use the_nn::model::{Mode, Model};
use the_nn::windowed::WindowedBatch;
use the_store::Cancel;

use super::ContrastiveError;
use super::state::count_reads;
use super::words::Pick;
use crate::error::TrainError;
use crate::feed::windowed::{WindowedHost, slot_rows};
use crate::feed::{Feed, FeedError, Ladder, StepPlan};
use crate::optim::ring::{IssuedRead, resolve_all};

/// How a batch reaches the model: the encoder's packed tiles, or the windowed model's fixed windows.
pub(crate) struct Layout<'a> {
  /// The windowed model's window and its buffers; `None` for the encoder.
  pub windowed: Option<&'a mut (usize, WindowedHost)>,
  /// The tile shapes, which also round the windowed model's word axis.
  pub ladder: &'a Ladder,
  /// The run's seed.
  pub seed: u64,
  /// The device.
  pub compute: &'a Compute,
  /// Whether a reading is a word (`view.unit = "word"`): embedded from its own slot, and named by its epoch row.
  pub words: bool,
}

/// The sentence vectors `[B, d_e]` of one step in `mode`: `batch` itself for the encoder, the step's fixed windows for
/// the windowed model, which reads no batch: the windows the feed's worker laid out for `plan` when it did, else laid
/// out here from the plan, the same bytes either way.
///
/// # Errors
///
/// [`FeedError::Batch`] for the encoder with no batch; the errors of the windowed layout.
///
/// # Examples
///
/// The test `a_windowed_run_steps_alike_with_its_windows_laid_out_ahead_or_here` in `contrastive::embed::tests`
/// trains through it both ways and compares the weights.
pub(crate) fn encode(
  model: &Model,
  feed: &Feed,
  (batch, plan): (Option<&DeviceBatch>, &StepPlan),
  fit: &FitOp,
  layout: &mut Layout<'_>,
  mode: Mode,
) -> Result<Tensor<2>, TrainError> {
  match layout.windowed {
    None => {
      let batch = batch.ok_or_else(|| FeedError::Batch("the encoder reads a packed step, not a plan".to_owned()))?;

      Ok(model.encode(batch, fit, mode))
    }
    Some(_) => Ok(model.encode(&windows(feed, plan, layout)?, fit, mode)),
  }
}

/// The step's fixed windows: those the feed's worker laid out for `plan` when it did, else laid out here.
///
/// # Errors
///
/// [`FeedError::Batch`] for the encoder, which reads no windows; the errors of the windowed layout.
fn windows(feed: &Feed, plan: &StepPlan, layout: &mut Layout<'_>) -> Result<WindowedBatch, TrainError> {
  let Some((window, host)) = layout.windowed.as_deref_mut() else {
    return Err(FeedError::Batch("the encoder reads a packed step, not windows".to_owned()).into());
  };

  if let Some(fixed) = feed.laid_out(plan, *window, layout.ladder, layout.seed) {
    return Ok(fixed);
  }

  host.build(feed.source(), plan, *window, layout.ladder)?;

  Ok(host.upload(plan, layout.seed, layout.compute))
}

/// The word vectors `[B * L, d_e]` of one step in `mode`, every slot of every reading of `plan`, and each slot's epoch
/// row ([`UNSET`](the_view::UNSET) for a slot that holds no epoch): what a word-level step scores, slot by slot.
///
/// # Errors
///
/// [`FeedError::Batch`] for a model that is not windowed; the errors of the windowed layout.
///
/// # Examples
///
/// The test `a_word_level_run_learns_one_target_per_word` in `contrastive::words::tests` trains through it.
pub(crate) fn encode_slots(
  model: &Model,
  feed: &Feed,
  plan: &StepPlan,
  fit: &FitOp,
  layout: &mut Layout<'_>,
  mode: Mode,
) -> Result<(Tensor<2>, Vec<u32>), TrainError> {
  let fixed = windows(feed, plan, layout)?;
  let mut chosen = Vec::new();

  slot_rows(feed.source().frame(), &plan.units, fixed.words, &mut chosen)?;

  Ok((per_word(model, &fixed, fit, mode)?, chosen))
}

/// `[B * L, d_e]`: the vector of every word slot of `fixed`.
///
/// # Errors
///
/// [`FeedError::Batch`] for a model that is not windowed.
fn per_word(model: &Model, fixed: &WindowedBatch, fit: &FitOp, mode: Mode) -> Result<Tensor<2>, TrainError> {
  let Model::Windowed(windowed) = model else {
    return Err(FeedError::Batch("word readings need the windowed model, which decodes each word".to_owned()).into());
  };
  let z = windowed.encode_words(fixed, fit, mode);
  let [rows, words, dim] = z.dims();

  Ok(z.reshape([rows * words, dim]))
}

/// The vectors of `units`, `rows` readings a batch, dropout off, as `units.len()` rows of f32 in that order.
///
/// # Errors
///
/// [`TrainError::Cancelled`] when `cancel` fires between two batches; the feed's errors for a unit it does not hold;
/// [`ContrastiveError::Read`] when a vector cannot be read back.
pub(crate) fn embed_units(
  model: &Model,
  feed: &mut Feed,
  fit: &FitOp,
  layout: &mut Layout<'_>,
  units: &[u32],
  rows: usize,
  cancel: &Cancel,
) -> Result<Vec<f32>, TrainError> {
  queue_units(model, feed, fit, layout, units, rows, cancel)?.resolve()
}

/// [`embed_units`] with the last group's read still on the device: every batch queued, every group but the last
/// read back, each once the group after it was queued.
///
/// # Errors
///
/// As [`embed_units`].
pub(crate) fn queue_units(
  model: &Model,
  feed: &mut Feed,
  fit: &FitOp,
  layout: &mut Layout<'_>,
  units: &[u32],
  rows: usize,
  cancel: &Cancel,
) -> Result<QueuedEmbedding, TrainError> {
  let rows = rows.max(1);
  let mut queued = QueuedEmbedding {
    values: Vec::new(),
    groups: VecDeque::with_capacity(GROUPS_ON_DEVICE + 1),
    total: units.len(),
    words: None,
  };

  // Word readings are epoch rows: their sentences are embedded, and each reading picked out of its own slot.
  let (mut pick, sentences) = if layout.words {
    let (pick, sentences) = Pick::of(feed.source().frame(), units)?;

    (Some(pick), sentences)
  } else {
    (None, Vec::new())
  };
  let embedded = if pick.is_some() { &sentences[..] } else { units };

  // Each batch is made on the feed's pool while the one before it is encoded: the encoder's packed in tiles, the
  // windowed model's laid out in its fixed windows.
  let ahead = !serial();
  let queued_all = queue_batches(
    model,
    feed,
    fit,
    layout,
    (embedded, pick.as_mut()),
    rows,
    ahead,
    cancel,
    &mut queued,
  );

  // Every pack job is joined before the feed's pool goes back to the caller, whatever the loop's outcome.
  let joined = if ahead { feed.forget_ahead() } else { Ok(()) };

  queued_all?;
  joined?;
  queued.words = pick.map(|pick| (pick, units.to_vec()));
  queued.resolve_past(1)?;

  Ok(queued)
}

/// Queues every batch of `units` into `queued`, `rows` readings a batch, issuing each group's read once its last
/// batch is queued; with `ahead`, each batch is packed (or laid out in windows) on the feed's pool while the one
/// before it is encoded, and uploaded on this thread.
///
/// # Errors
///
/// As [`embed_units`].
///
/// # Examples
///
/// [`queue_units`] runs it; the test `windowed_rows_laid_out_ahead_equal_the_rows_laid_out_here` in
/// `contrastive::embed::tests` holds its windowed rows to the serial ones.
#[expect(
  clippy::too_many_arguments,
  reason = "the loop of `queue_units`, which owns the outcome of its pack jobs"
)]
fn queue_batches(
  model: &Model,
  feed: &mut Feed,
  fit: &FitOp,
  layout: &mut Layout<'_>,
  (units, mut pick): (&[u32], Option<&mut Pick>),
  rows: usize,
  ahead: bool,
  cancel: &Cancel,
  queued: &mut QueuedEmbedding,
) -> Result<(), TrainError> {
  let depth = if serial() { 1 } else { GROUPS_ON_DEVICE };
  let mut parts = Vec::with_capacity(READ_EVERY);
  let mut pending = 0;
  let mut chunks = units.chunks(rows).peekable();
  let window = layout.windowed.as_ref().map(|windowed| windowed.0);
  let ladder = layout.ladder;

  if ahead && let Some(first) = chunks.peek() {
    start_ahead(feed, first, window, ladder)?;
  }

  // In order on the one device thread: each batch queues device work and its rows follow the units' order. Rows stay
  // on the device and are read back `READ_EVERY` batches at a time; a group's read is issued as soon as its last
  // batch is queued and waited for only once the next group is queued too, so the device is never idle while the
  // host waits, and holds at most `GROUPS_ON_DEVICE` groups of the output.
  while let Some(chunk) = chunks.next() {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let (z, plan) = if ahead && window.is_some() {
      let (fixed, plan) = feed.take_windows_ahead(layout.seed)?;

      // The next batch is laid out on the pool while this one is encoded; its upload waits for its turn.
      if let Some(next) = chunks.peek() {
        start_ahead(feed, next, window, ladder)?;
      }

      let z = match pick.as_deref_mut() {
        Some(pick) => {
          let all = per_word(model, &fixed, fit, Mode::Evaluate)?;

          pick.select(feed.source().frame(), &plan.units, fixed.words, all)?
        }
        None => Some(model.encode(&fixed, fit, Mode::Evaluate)),
      };

      (z, plan)
    } else if let Some(pick) = pick.as_deref_mut() {
      let plan = feed.plan_of(chunk)?;
      let (all, _) = encode_slots(model, feed, &plan, fit, layout, Mode::Evaluate)?;
      let words = all.dims()[0] / plan.rows().max(1);

      (pick.select(feed.source().frame(), &plan.units, words, all)?, plan)
    } else {
      let (batch, plan) = if ahead {
        let (batch, plan) = feed.take_ahead()?;

        // The next batch is planned and packed on the pool while this one is encoded; its upload waits for its turn.
        if let Some(next) = chunks.peek() {
          start_ahead(feed, next, window, ladder)?;
        }

        (Some(batch), plan)
      } else if layout.windowed.is_some() {
        (None, feed.plan_of(chunk)?)
      } else {
        let (batch, plan) = feed.batch_of(chunk)?;

        (Some(batch), plan)
      };

      (
        Some(encode(
          model,
          feed,
          (batch.as_ref(), &plan),
          fit,
          layout,
          Mode::Evaluate,
        )?),
        plan,
      )
    };

    if let Some(z) = z {
      let [padded, dim] = z.dims();
      // A sentence batch is padded past its readings; a word pick holds only the readings it picked.
      let real = if pick.is_some() { padded } else { chunk.len() };

      parts.push(if padded == real { z } else { z.slice([0..real, 0..dim]) });
      pending += real;
    }

    feed.recycle(plan);

    if parts.len() == READ_EVERY {
      queued.issue(&mut parts, pending);
      pending = 0;
      queued.resolve_past(depth - 1)?;
    }
  }

  queued.issue(&mut parts, pending);

  Ok(())
}

/// Starts making the batch of `units` on the feed's pool: laid out in fixed windows of `window` samples (the word axis
/// rounded by `ladder`) for the windowed model, packed in tiles for the encoder.
///
/// # Errors
///
/// As [`Feed::pack_ahead`].
fn start_ahead(feed: &mut Feed, units: &[u32], window: Option<usize>, ladder: &Ladder) -> Result<(), TrainError> {
  match window {
    Some(window) => feed.pack_windows_ahead(units, window, ladder),
    None => feed.pack_ahead(units),
  }
}

/// Batches whose rows are read back to the host together: one group.
const READ_EVERY: usize = 16;

/// Groups whose reads may be on the device at once: the newest, queued, and the one before it, still being read.
const GROUPS_ON_DEVICE: usize = 2;

#[cfg(test)]
thread_local! {
  /// Whether embeddings made on this thread read each group back before the next is queued.
  static SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `run` with every embedding on this thread reading each group back at once, as a serial reference.
#[cfg(test)]
pub(crate) fn serially<T>(run: impl FnOnce() -> T) -> T {
  /// Puts the overlap back when dropped.
  struct Restore;

  impl Drop for Restore {
    fn drop(&mut self) {
      SERIAL.set(false);
    }
  }

  SERIAL.set(true);
  let _restore = Restore;

  run()
}

/// Whether a test asked this thread for the serial path.
fn serial() -> bool {
  #[cfg(test)]
  let serial = SERIAL.get();
  #[cfg(not(test))]
  let serial = false;

  serial
}

/// An embedding whose last group's read is still on the device: the rows read so far, in the units' order, and the
/// reads issued after them.
pub struct QueuedEmbedding {
  /// The rows read back so far.
  values: Vec<f32>,
  /// The groups issued and not yet read, oldest first: each read and its rows.
  groups: VecDeque<(IssuedRead, usize)>,
  /// The rows of the whole embedding.
  total: usize,
  /// For word readings, the pick that made the rows and the epoch rows asked for, in the order asked: the rows are
  /// laid out in that order once read.
  words: Option<(Pick, Vec<u32>)>,
}

impl std::fmt::Debug for QueuedEmbedding {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("QueuedEmbedding")
      .field("values", &self.values.len())
      .field("groups", &self.groups.len())
      .field("total", &self.total)
      .field("words", &self.words.as_ref().map(|(_, rows)| rows.len()))
      .finish()
  }
}

impl QueuedEmbedding {
  /// Resolves the last read on the calling thread (the step thread) and returns every row, in the units' order.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Read`] when a vector cannot be read back.
  pub fn resolve(mut self) -> Result<Vec<f32>, TrainError> {
    self.resolve_past(0)?;

    match &self.words {
      Some((pick, rows)) => pick.arrange(rows, &self.values),
      None => Ok(self.values),
    }
  }

  /// Issues the read of `parts` (`rows` rows in all) as one group, behind the groups already issued.
  fn issue(&mut self, parts: &mut Vec<Tensor<2>>, rows: usize) {
    if parts.is_empty() {
      return;
    }

    let read = IssuedRead::issue(Tensor::cat(std::mem::take(parts), 0));

    self.groups.push_back((read, rows));
  }

  /// Reads back the oldest groups until at most `keep` stay on the device, one wait each.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Read`] when a vector cannot be read back.
  fn resolve_past(&mut self, keep: usize) -> Result<(), TrainError> {
    while self.groups.len() > keep {
      let Some((read, rows)) = self.groups.pop_front() else {
        break;
      };
      let mut reads = [read];

      resolve_all(&mut reads);
      count_reads(1);

      let [read] = reads;
      let data = read.into_result().map_err(ContrastiveError::Read)?;
      let values = data
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|error| ContrastiveError::Read(format!("{error:?}")))?;

      if self.values.is_empty() {
        self.values.reserve_exact((values.len() / rows.max(1)) * self.total);
      }

      self.values.extend(values);
    }

    Ok(())
  }
}

#[cfg(test)]
mod tests;
