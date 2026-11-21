//! The layout the windowed model reads: one fixed window per word slot of each sentence, from the same packed epochs
//! as the tiles. [`WindowedHost`] states what each slot holds.

use burn::tensor::{Tensor, TensorData};
use the_compute::Compute;
use the_nn::dropout::{MaskSource, upload_keys};
use the_nn::windowed::WindowedBatch;
use the_view::{Batch, UNSET};

use super::device::{bools, roles_allowed};
use super::host::zeroed;
use super::ladder::Ladder;
use super::plan::StepPlan;
use super::{FeedError, FeedSource, to_usize};
use crate::error::TrainError;
use crate::guard::GuardError;

/// One step in the windowed layout, on the host, in buffers kept from step to step (the samples and their validity
/// move to the device).
///
/// Slot `j` of reading `b` is window `b * L + j`: the first `window` samples of the first epoch of word `j` in the
/// reading (a longer epoch cut, a shorter one padded with zeros), a zero window for a word that was not fixated and
/// for every slot past the sentence's end. Nothing masks time, so each epoch's length reaches the model (under a view
/// of each fixation's own length, its gaze duration); `valid` only keeps the zeros zero through the fit.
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
  /// The packing buffer.
  batch: Batch,
}

impl WindowedHost {
  /// Lays out the readings of `plan` from `source`: `window` samples a window, the word axis rounded up by `ladder`.
  ///
  /// # Errors
  ///
  /// [`FeedError::Windowed`] for a reading without words (a trial: the layout is tied to words) or an epoch with no
  /// word index; [`GuardError::Role`] for a unit that is not a training or validation unit; [`FeedError::Role`] for
  /// a packed epoch outside those roles; the errors of [`Frame::pack`](the_view::Frame::pack).
  pub fn build(
    &mut self,
    source: &FeedSource,
    plan: &StepPlan,
    window: usize,
    ladder: &Ladder,
  ) -> Result<(), TrainError> {
    let frame = source.frame();
    let view = frame.frame();
    let channels = frame.channels().len();
    let mut longest = 0_u32;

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

    // Each slot's epoch: the first member of the reading on that word.
    let mut chosen: Vec<u32> = vec![UNSET; rows * words];

    for (reading, &unit) in plan.units.iter().enumerate().filter(|(_, unit)| **unit != UNSET) {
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

    let packed: Vec<u32> = chosen.iter().copied().filter(|&row| row != UNSET).collect();
    view.pack(&packed, None, &mut self.batch)?;

    if !roles_allowed(frame, &self.batch) {
      return Err(FeedError::Role.into());
    }

    zeroed(&mut self.samples, rows * words * window * channels, 0.0);
    zeroed(&mut self.valid, rows * words * window, false);
    self.class.clear();
    self.window_keys.clear();
    self.slots.clear();
    self.fixated.clear();

    let mut at = 0;

    for (reading, &unit) in plan.units.iter().enumerate() {
      let sentence = frame.unit(unit).map_or(0, |info| info.words as usize);
      let first = frame.members(unit).first().map_or(0, |&row| source.class(row));

      for slot in 0..words {
        let row = chosen[reading * words + slot];
        let target = reading * words + slot;

        self.slots.push(u8::from(slot < sentence));
        self.fixated.push(u8::from(row != UNSET));
        self.window_keys.push(row);

        if row == UNSET {
          self.class.push(first);
          continue;
        }

        let offsets = self.batch.offsets();
        let (start, end) = (to_usize(offsets[at]), to_usize(offsets[at + 1]));
        let kept = (end - start).min(window);

        self.samples[target * window * channels..(target * window + kept) * channels]
          .copy_from_slice(&self.batch.epoch(at)[..kept * channels]);
        for (flag, &packed) in self.valid[target * window..target * window + kept]
          .iter_mut()
          .zip(&self.batch.valid()[start..start + kept])
        {
          *flag = packed != 0;
        }

        self.class.push(source.class(row));
        at += 1;
      }
    }

    self.rows = rows;
    self.words = words;
    self.window = window;
    self.channels = channels;

    Ok(())
  }

  /// The layout as the windowed model's device batch, on the device of `compute`; its dropout masks are built on the device.
  ///
  /// The samples and their validity move into the batch without a copy, so [`samples`](Self::samples) and
  /// [`valid`](Self::valid) are empty afterwards until the next [`build`](Self::build).
  #[must_use]
  pub fn upload(&mut self, plan: &StepPlan, seed: u64, compute: &Compute) -> WindowedBatch {
    let device = compute.device();
    let windows = self.rows * self.words;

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
