//! The device tensors the windowed model reads: one fixed window per word slot, and the slot masks.

use burn::tensor::{Bool, Int, Tensor};

use crate::batch::Tile;
use crate::dropout::{DropCx, Group, MaskSource, Mode};

/// One step in the windowed layout: every word slot of every reading holds one window of the same `T` samples.
///
/// Slot `j` of reading `b` is row `b * L + j` of the windows. A window is zero where it has no sample: past its
/// epoch's end, for a word that was not fixated, and in every slot past the sentence's end. Nothing in it masks time:
/// a window shorter than `T` is padded with zeros, so each epoch's length is an input. `valid` only keeps those zeros
/// zero through the fit.
#[derive(Clone, Debug)]
pub struct WindowedBatch {
  /// `[B * L, T, C]` f32 samples, the fit not applied, zero where there is no sample.
  pub samples: Tensor<3>,
  /// `[B * L, T]`: which samples are recorded ones; false in every zero of `samples`.
  pub valid: Tensor<2, Bool>,
  /// `[B * L]`: each window's row of the fit and good-channel tables (its class).
  pub class: Tensor<1, Int>,
  /// `[B * L]`: each window's dropout row id.
  pub window_keys: Tensor<1, Int>,
  /// `[B, L]`: the slots that hold a word of the reading's sentence.
  pub slots: Tensor<2, Bool>,
  /// `[B, L]`: the slots whose word was fixated.
  pub fixated: Tensor<2, Bool>,
  /// `[B]`: the readings' dropout row ids (their unit rows).
  pub keys: Tensor<1, Int>,
  /// Readings in the batch, `B`.
  pub rows: usize,
  /// Word slots per reading, `L`.
  pub words: usize,
  /// The update index of the step.
  pub update: u64,
  /// The run's seed.
  pub seed: u64,
  /// Host-made mask tensors, or `Device` to build them from the keys.
  pub masks: MaskSource,
}

impl WindowedBatch {
  /// The windows as the one tile the fit reads: its samples, validity and classes.
  #[must_use]
  pub fn tile(&self) -> Tile {
    Tile {
      samples: self.samples.clone(),
      valid: self.valid.clone(),
      class: self.class.clone(),
      keys: self.window_keys.clone(),
      // The windowed layout has no tokens; the fit reads none.
      tokens: 0,
      windows: self.rows * self.words,
    }
  }

  /// The dropout context of the windows: the mixer and the conformer.
  #[must_use]
  pub fn windows_cx(&self, mode: Mode) -> DropCx<'_> {
    DropCx {
      mode,
      seed: self.seed,
      update: self.update,
      keys: &self.window_keys,
      source: &self.masks,
      group: Group::Tile(0),
    }
  }

  /// The dropout context of the readings: the word stack and the head.
  #[must_use]
  pub fn readings_cx(&self, mode: Mode) -> DropCx<'_> {
    DropCx {
      mode,
      seed: self.seed,
      update: self.update,
      keys: &self.keys,
      source: &self.masks,
      group: Group::Readings,
    }
  }

  /// `[B, L]`: the slots the word stack attends to and the pool weighs: the fixated words of the sentence, or every
  /// word of a sentence with none fixated.
  #[must_use]
  pub fn word_mask(&self) -> Tensor<2, Bool> {
    let seen = self.slots.clone().bool_and(self.fixated.clone());
    let any = seen.clone().any_dim(1).expand([self.rows, self.words]);

    seen
      .bool_and(any.clone())
      .bool_or(self.slots.clone().bool_and(any.bool_not()))
  }
}
