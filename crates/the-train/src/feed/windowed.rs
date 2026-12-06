//! The layout the windowed model reads: one fixed window per word slot of each sentence, from the same packed epochs
//! as the tiles. [`WindowedHost`] states what each slot holds.

use burn::tensor::{Tensor, TensorData};
use rayon::prelude::*;
use the_compute::Compute;
use the_nn::dropout::{MaskSource, upload_keys};
use the_nn::windowed::WindowedBatch;
use the_view::UNSET;

use super::assemble::{bools, roles_allowed};
use super::host::{PackBuffer, zeroed};
use super::ladder::Ladder;
use super::plan::StepPlan;
use super::{FeedError, FeedSource, to_usize};
use crate::error::TrainError;
use crate::guard::{GuardError, TrainFrame};

/// One step in the windowed layout, on the host: the tables and the packing buffer kept from step to step, the
/// samples and their validity made afresh each step (they move to the device).
///
/// Each window is copied out of its packed epoch: the packing buffer holds every chosen epoch whole, so a
/// ring slot keeps at least as many bytes there as in its windows, and `capacity` counts both.
///
/// Slot `j` of reading `b` is window `b * L + j`: the first `window` samples of the first epoch of word `j` in the
/// reading (a longer epoch cut, a shorter one padded with zeros), a zero window for a word that was not fixated and
/// for every slot past the sentence's end. Nothing masks time, so each epoch's length reaches the model (under a view
/// of each fixation's own length, its gaze duration); `valid` only keeps the zeros zero through the fit.
///
/// # Examples
///
/// The test `the_fixed_window_layout_holds_one_window_per_word_slot` in `tests/feed/layout.rs` builds one from a
/// plan and checks every slot against the packed epoch it holds.
#[derive(Clone, Debug, Default)]
pub struct WindowedHost {
  /// `[B * L, window, C]` samples, the fit not applied.
  pub samples: Vec<f32>,
  /// `[B * L, window]`: true where a sample is a recorded one.
  pub valid: Vec<bool>,
  /// `[B * L]`: each window's class.
  pub class: Vec<u16>,
  /// `[B * L]`: each window's dropout row id, its epoch row; [`UNSET`] for a zero window.
  pub window_keys: Vec<u32>,
  /// `[B, L]`: 1 where the slot holds a word of the reading's sentence.
  pub slots: Vec<u8>,
  /// `[B, L]`: 1 where that word was fixated.
  pub fixated: Vec<u8>,
  /// Readings, `B`.
  pub rows: usize,
  /// Word slots per reading, `L`.
  pub words: usize,
  /// Samples per window.
  pub window: usize,
  /// Channels, `C`.
  pub channels: usize,
  /// The packing buffer the windows are copied from.
  batch: PackBuffer,
  /// `[B * L]`: each slot's epoch row, [`UNSET`] for none; scratch kept from step to step.
  chosen: Vec<u32>,
  /// The epochs packed, in slot order; scratch kept from step to step.
  packed: Vec<u32>,
  /// `[B * L]`: each slot's place among the packed epochs, [`UNSET`] for a zero window; scratch.
  at: Vec<u32>,
  /// What the layout was last built from: the plan's units and update, and the word step.
  built: Built,
  /// Whether a layout is built and waits for its upload.
  ready: bool,
}

/// What a [`WindowedHost`] was laid out from: enough to tell that a plan's layout would be the same bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Built {
  /// The plan's units, in order.
  units: Vec<u32>,
  /// The plan's update.
  update: u64,
  /// The ladder's word step, which rounds the word axis.
  word_step: u32,
}

/// Fills `chosen` with the epoch row of every word slot of the readings `units`, `words` slots a reading: slot `j` of
/// reading `b` (at `b * words + j`) holds the first member of the reading on word `j`, and [`UNSET`] where no
/// member is on that word, past the sentence's end, and in a padding reading.
///
/// It is the one rule the windowed layout lays windows by, so a caller that reads the model's per-word vectors
/// finds each epoch's slot by it.
///
/// # Errors
///
/// [`FeedError::Windowed`] for a member with no word index.
///
/// # Examples
///
/// The test `a_word_readings_vector_is_its_own_slot_of_its_sentence` in `contrastive::words::tests` embeds word
/// readings through it and holds each to its slot of the sentence's per-word vectors.
pub(crate) fn slot_rows(
  frame: &TrainFrame,
  units: &[u32],
  words: usize,
  chosen: &mut Vec<u32>,
) -> Result<(), TrainError> {
  let view = frame.frame();

  chosen.clear();
  chosen.resize(units.len() * words, UNSET);

  for (reading, &unit) in units.iter().enumerate().filter(|(_, unit)| **unit != UNSET) {
    for &row in frame.members(unit) {
      let slot = view.word_index(row).ok_or_else(|| {
        FeedError::Windowed(format!(
          "epoch {row} has no word index: the layout needs each epoch's word"
        ))
      })? as usize;

      if slot < words && chosen[reading * words + slot] == UNSET {
        chosen[reading * words + slot] = row;
      }
    }
  }

  Ok(())
}

impl WindowedHost {
  /// Lays out the readings of `plan` from `source`: `window` samples a window, the word axis rounded up by `ladder`.
  ///
  /// # Errors
  ///
  /// [`FeedError::Windowed`] for a reading without words (a trial: the layout is tied to words) or an epoch with no
  /// word index; [`GuardError::Role`] for a unit that is not a training or validation unit; [`FeedError::Role`] for
  /// a packed epoch outside those roles; the errors of [`Frame::pack`](the_view::Frame::pack).
  ///
  /// # Examples
  ///
  /// The test `the_fixed_window_layout_holds_one_window_per_word_slot` in `tests/feed/layout.rs` lays out every
  /// batch of an epoch and checks each slot; `trials are refused by the windowed layout` in the same test.
  pub fn build(
    &mut self,
    source: &FeedSource,
    plan: &StepPlan,
    window: usize,
    ladder: &Ladder,
  ) -> Result<(), TrainError> {
    self.lay_out(source.frame(), &source.class_of, plan, window, ladder)
  }

  /// [`build`](Self::build) from the frame and the class of each epoch row, as a feed's worker or pool job holds them.
  ///
  /// The windows are filled in parallel on the current rayon pool, each from its own epoch, so the bytes do not
  /// depend on the thread count.
  ///
  /// # Errors
  ///
  /// As [`build`](Self::build).
  ///
  /// # Examples
  ///
  /// [`build`](Self::build) runs it; the test `a_windowed_step_laid_out_ahead_is_the_step_laid_out_here` in
  /// `feed::tests::windowed` runs it on the feed's worker and compares the bytes.
  pub(crate) fn lay_out(
    &mut self,
    frame: &TrainFrame,
    class_of: &[u16],
    plan: &StepPlan,
    window: usize,
    ladder: &Ladder,
  ) -> Result<(), TrainError> {
    let class = |row: u32| class_of.get(row as usize).copied().unwrap_or(0);
    let view = frame.frame();
    let channels = frame.channels().len();
    let mut longest = 0_u32;

    self.ready = false;

    // Each real reading's sentence length, checked before anything is packed.
    for &unit in plan.units.iter().filter(|&&unit| unit != UNSET) {
      let info = frame.unit(unit).ok_or(GuardError::Role { unit })?;

      if info.words == 0 {
        return Err(
          FeedError::Windowed(format!(
            "unit {unit} has no word count: the layout is one window per word slot, and a trial has none"
          ))
          .into(),
        );
      }

      longest = longest.max(info.words);
    }

    let (rows, words) = (plan.rows(), ladder.words(longest) as usize);

    slot_rows(frame, &plan.units, words, &mut self.chosen)?;

    // Each slot's place among the packed epochs, in slot order.
    self.packed.clear();
    self.at.clear();

    for &row in &self.chosen {
      if row == UNSET {
        self.at.push(UNSET);
      } else {
        self.at.push(u32::try_from(self.packed.len()).unwrap_or(UNSET));
        self.packed.push(row);
      }
    }

    if !roles_allowed(frame, self.batch.pack(view, &self.packed)?) {
      return Err(FeedError::Role.into());
    }

    zeroed(&mut self.samples, rows * words * window * channels, 0.0);
    zeroed(&mut self.valid, rows * words * window, false);
    self.class.clear();
    self.window_keys.clear();
    self.slots.clear();
    self.fixated.clear();

    for (reading, &unit) in plan.units.iter().enumerate() {
      let sentence = frame.unit(unit).map_or(0, |info| info.words as usize);
      let first = frame.members(unit).first().map_or(0, |&row| class(row));

      for slot in 0..words {
        let row = self.chosen[reading * words + slot];

        self.slots.push(u8::from(slot < sentence));
        self.fixated.push(u8::from(row != UNSET));
        self.window_keys.push(row);
        self.class.push(if row == UNSET { first } else { class(row) });
      }
    }

    // Each window is its own epoch's first samples: disjoint copies, so the bytes are the same on any pool.
    let (batch, at) = (self.batch.packed(), &self.at);
    let offsets = batch.offsets();

    if window > 0 && channels > 0 {
      self
        .samples
        .par_chunks_mut(window * channels)
        .zip(self.valid.par_chunks_mut(window))
        .zip(at.par_iter())
        .filter(|(_, at)| **at != UNSET)
        .for_each(|((samples, valid), &at)| {
          let at = at as usize;
          let (start, end) = (to_usize(offsets[at]), to_usize(offsets[at + 1]));
          let kept = (end - start).min(window);

          samples[..kept * channels].copy_from_slice(&batch.epoch(at)[..kept * channels]);
          for (flag, &packed) in valid[..kept].iter_mut().zip(&batch.valid()[start..start + kept]) {
            *flag = packed != 0;
          }
        });
    }

    self.rows = rows;
    self.words = words;
    self.window = window;
    self.channels = channels;

    self.built.units.clone_from(&plan.units);
    self.built.update = plan.update;
    self.built.word_step = ladder.word_step;
    self.ready = true;

    Ok(())
  }

  /// Whether this layout, built and not yet uploaded, is the one [`build`](Self::build) would make of `plan` with
  /// `window` and `ladder` over the same source.
  ///
  /// # Examples
  ///
  /// [`Feed::laid_out`](super::Feed::laid_out) asks it before it hands out a step laid out on the worker; the test
  /// `a_windowed_step_laid_out_ahead_is_the_step_laid_out_here` in `feed::tests::windowed` shows a match.
  pub(crate) fn holds(&self, plan: &StepPlan, window: usize, ladder: &Ladder) -> bool {
    self.window == window && self.built.word_step == ladder.word_step && self.is_of(plan)
  }

  /// Whether this layout, built and not yet uploaded, was laid out for `plan` (its units, at its update).
  pub(crate) fn is_of(&self, plan: &StepPlan) -> bool {
    self.ready && self.built.update == plan.update && self.built.units == plan.units
  }

  /// Whether a layout is built and waits for its upload.
  pub(crate) const fn is_built(&self) -> bool {
    self.ready
  }

  /// Bytes the buffers hold: the samples and validity not yet uploaded, the tables, the scratch, and the packing
  /// buffer's high-water mark ([`PackBuffer`]).
  pub(crate) fn capacity(&self) -> usize {
    self.batch.capacity()
      + self.samples.capacity() * size_of::<f32>()
      + self.valid.capacity()
      + self.class.capacity() * size_of::<u16>()
      + (self.window_keys.capacity()
        + self.chosen.capacity()
        + self.packed.capacity()
        + self.at.capacity()
        + self.built.units.capacity())
        * size_of::<u32>()
      + self.slots.capacity()
      + self.fixated.capacity()
  }

  /// [`upload`](Self::upload) of the layout when it was built for `plan` and waits for its upload; `None` (nothing
  /// uploaded) otherwise: a layout never built, one already uploaded, or one of another plan.
  ///
  /// # Examples
  ///
  /// [`Feed::take_windows_ahead`](super::Feed::take_windows_ahead) uploads a one-off batch through it; the test
  /// `a_windowed_batch_packed_ahead_is_the_batch_laid_out_here` in `feed::tests::windowed` shows a batch packed in
  /// tiles refused.
  pub(crate) fn upload_built(&mut self, plan: &StepPlan, seed: u64, compute: &Compute) -> Option<WindowedBatch> {
    self.is_of(plan).then(|| self.upload(plan, seed, compute))
  }

  /// The layout as the windowed model's device batch, on the device of `compute`; its dropout masks are built on the
  /// device.
  ///
  /// The samples and their validity move into the batch without a copy, as the tensors' storage, so
  /// [`samples`](Self::samples) and [`valid`](Self::valid) are empty afterwards and the next
  /// [`build`](Self::build) allocates them again (zeroed by the allocator, not by a pass); the classes are widened
  /// into a new `i32` buffer each step. A tensor takes its data by value and, on Flex, keeps it as its storage, so
  /// neither can be handed back for reuse. Every other buffer is kept for the next build.
  ///
  /// # Examples
  ///
  /// The test `the_fixed_window_layout_holds_one_window_per_word_slot` in `tests/feed/layout.rs` uploads a layout and
  /// checks the batch's shapes.
  #[must_use]
  pub fn upload(&mut self, plan: &StepPlan, seed: u64, compute: &Compute) -> WindowedBatch {
    let device = compute.device();
    let windows = self.rows * self.words;

    self.ready = false;

    WindowedBatch {
      samples: Tensor::from_data(
        TensorData::new(std::mem::take(&mut self.samples), [windows, self.window, self.channels]),
        device,
      ),
      valid: Tensor::from_data(
        TensorData::new(std::mem::take(&mut self.valid), [windows, self.window]),
        device,
      ),
      class: Tensor::from_data(
        TensorData::new(
          self.class.iter().map(|&class| i32::from(class)).collect::<Vec<i32>>(),
          [windows],
        ),
        device,
      ),
      window_keys: upload_keys(&self.window_keys, device),
      slots: bools(&self.slots, [self.rows, self.words], device),
      fixated: bools(&self.fixated, [self.rows, self.words], device),
      keys: upload_keys(&plan.units, device),
      rows: self.rows,
      words: self.words,
      update: plan.update,
      seed,
      masks: MaskSource::Device,
    }
  }
}
