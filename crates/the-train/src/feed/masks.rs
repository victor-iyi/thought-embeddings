//! Host dropout masks: which sites a model drops at and over what rows, and the bytes the feed builds for each.

use rayon::prelude::*;
use the_nn::blocks::RotaryStack;
use the_nn::config::{HeadConfig, ModelConfig};
use the_nn::dropout::{Group, host_mask};

use super::plan::StepPlan;

/// The dropout sites of a model, by the rows they drop over: what the feed needs to build every mask on the host.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskSites {
  /// The dropout rate.
  pub rate: f64,
  /// Sites over a tile's windows: each row is a window's tokens times `temporal_width`.
  pub temporal: Vec<u32>,
  /// The temporal stack's width.
  pub temporal_width: usize,
  /// Sites over the readings' word slots: each row is the step's slots times `word_width`.
  pub words: Vec<u32>,
  /// The word stack's width.
  pub word_width: usize,
  /// Sites over the readings with a fixed row width: (site, width).
  pub head: Vec<(u32, usize)>,
}

impl MaskSites {
  /// The sites of the model `config` builds; `None` for a model whose masks the device builds (the
  /// Python-equivalent arm), which gives the same bits at the device's cost.
  #[must_use]
  pub fn of(config: &ModelConfig) -> Option<Self> {
    let ModelConfig::Encoder(encoder) = config else {
      return None;
    };

    let temporal = RotaryStack::sites(&encoder.temporal);
    let words = RotaryStack::sites(&encoder.words);
    let HeadConfig::Plain { hidden } = encoder.head;

    Some(Self {
      rate: encoder.dropout,
      temporal: (0..temporal).collect(),
      temporal_width: encoder.temporal.width as usize,
      words: (temporal..temporal + words).collect(),
      word_width: encoder.words.width as usize,
      head: vec![(temporal + words, hidden as usize)],
    })
  }
}

/// One host mask: its group, site and shape, and its bytes (1 keeps, 0 drops).
#[derive(Clone, Debug)]
pub(crate) struct MaskBuffer {
  /// The rows it is for.
  pub(crate) group: Group,
  /// The site.
  pub(crate) site: u32,
  /// Rows.
  pub(crate) rows: usize,
  /// Elements per row.
  pub(crate) per_row: usize,
  /// One byte per element.
  pub(crate) bytes: Vec<u8>,
}

impl Default for MaskBuffer {
  fn default() -> Self {
    Self {
      group: Group::Readings,
      site: 0,
      rows: 0,
      per_row: 0,
      bytes: Vec::new(),
    }
  }
}

/// A step's host masks: the list is kept from step to step, and each mask's bytes move into the device batch.
#[derive(Debug, Default)]
pub(crate) struct HostMaskBuffers {
  /// Every buffer made so far; the first `used` hold this step's masks.
  buffers: Vec<MaskBuffer>,
  /// Buffers in use this step.
  used: usize,
}

impl HostMaskBuffers {
  /// This step's masks, their bytes free to be moved into the device batch.
  pub(crate) fn masks_mut(&mut self) -> &mut [MaskBuffer] {
    &mut self.buffers[..self.used]
  }

  /// Bytes the buffers hold, the list included.
  pub(crate) fn capacity(&self) -> usize {
    self.buffers.capacity() * size_of::<MaskBuffer>()
      + self.buffers.iter().map(|buffer| buffer.bytes.capacity()).sum::<usize>()
  }

  /// Builds every mask of `plan` at `sites` under `seed`, in parallel on the current pool; none when `sites` is
  /// `None`.
  pub(crate) fn build(&mut self, sites: Option<&MaskSites>, plan: &StepPlan, seed: u64) {
    self.used = 0;

    let Some(sites) = sites.filter(|sites| sites.rate > 0.0) else {
      return;
    };

    let readings = plan.rows();
    let slots = plan.slots as usize;
    let mut jobs: Vec<(Group, u32, usize, usize)> = Vec::new();

    for (index, tile) in plan.tiles.iter().enumerate() {
      for &site in &sites.temporal {
        jobs.push((
          Group::Tile(index),
          site,
          tile.windows(),
          tile.shape.tokens as usize * sites.temporal_width,
        ));
      }
    }

    for &site in &sites.words {
      jobs.push((Group::Readings, site, readings, slots * sites.word_width));
    }

    for &(site, width) in &sites.head {
      jobs.push((Group::Readings, site, readings, width));
    }

    if self.buffers.len() < jobs.len() {
      self.buffers.resize_with(jobs.len(), MaskBuffer::default);
    }

    self.used = jobs.len();

    let rate = sites.rate;

    self.buffers[..jobs.len()].par_iter_mut().zip(jobs.par_iter()).for_each(
      |(buffer, &(group, site, rows, per_row))| {
        let keys: &[u32] = match group {
          Group::Tile(index) => &plan.tiles[index].keys,
          Group::Readings => &plan.units,
        };

        buffer.group = group;
        buffer.site = site;
        buffer.rows = rows;
        buffer.per_row = per_row;
        buffer.bytes.clear();
        buffer.bytes.resize(rows * per_row, 0);

        host_mask(seed, site, plan.update, keys, per_row, rate, &mut buffer.bytes);
      },
    );
  }
}
