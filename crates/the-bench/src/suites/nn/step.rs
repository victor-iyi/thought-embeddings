//! One training step of the thought encoder, made on a device from a set of lengths.
//!
//! The windows are grouped into tiles by the default ladder's token class of their token count, as the feed groups
//! them, and the readings gather their words from the tiles' word table. The samples are made up: what a step costs depends
//! on its shapes, not on its values.

use std::collections::BTreeMap;

use rayon::prelude::*;
use the::compute::Compute;
use the::compute::burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use the::nn::batch::{DeviceBatch, FitOp, FitScale, FitTables, Tile};
use the::nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig};
use the::nn::dropout::{Group, HostMasks, MaskSource, host_mask, upload_keys};
use the::nn::encoder::Encoder;
use the::nn::harmonics::MontageBasis;
use the::nn::model::Model;
use the::train::feed::{LEAD, Ladder, MaskSites, STRIDE};
use the::train::recipe;

use super::lengths::Workload;
use crate::error::BenchError;
use crate::suites::synthetic::cap;

/// The seed of every model and every mask a step uses.
pub(crate) const SEED: u64 = 7;

/// How big the model and the step are.
#[derive(Clone, Debug)]
pub(crate) struct Sizes {
  /// Channels of the cap.
  pub(crate) channels: usize,
  /// The encoder.
  pub(crate) config: EncoderConfig,
  /// The text encoder's width.
  pub(crate) text_dim: usize,
  /// The frame's sample rate, in Hz.
  pub(crate) rate_hz: f64,
  /// The most windows one tile holds.
  pub(crate) tile_cap: usize,
}

impl Sizes {
  /// The default encoder over a 105-channel cap, into a 768-wide text encoder.
  pub(crate) fn full() -> Self {
    Self {
      channels: 105,
      config: EncoderConfig::default(),
      text_dim: 768,
      rate_hz: 500.0,
      tile_cap: 256,
    }
  }

  /// A few-parameter encoder over a six-channel cap: every stage of the real one, at a size a debug build runs in
  /// moments.
  pub(crate) fn tiny() -> Self {
    Self {
      channels: 6,
      config: EncoderConfig {
        degree: 2,
        filters: 8,
        temporal: StackConfig {
          width: 16,
          heads: 4,
          layers: 2,
          kernel: Some(25),
          stride: Some(4),
        },
        words: StackConfig {
          width: 16,
          heads: 4,
          layers: 2,
          kernel: None,
          stride: None,
        },
        head: HeadConfig::Plain { hidden: 16 },
        dropout: 0.1,
        max_tokens: 256,
      },
      text_dim: 12,
      rate_hz: 500.0,
      tile_cap: 4,
    }
  }

  /// The sizes of a run: the real ones, or the tiny ones when it is quick.
  pub(crate) fn of(quick: bool) -> Self {
    if quick { Self::tiny() } else { Self::full() }
  }

  /// The montage of the cap, with its basis at the encoder's degree.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the basis cannot be made.
  pub(crate) fn montage(&self) -> Result<MontageBasis, BenchError> {
    montage(self.channels, self.config.degree)
  }
}

/// The benchmark cap of `channels` electrodes, with its harmonic basis to `degree`.
///
/// # Errors
///
/// [`BenchError::Other`] if the basis cannot be made.
pub(crate) fn montage(channels: usize, degree: u32) -> Result<MontageBasis, BenchError> {
  let cap = cap(channels);
  let names: Vec<String> = cap.channels.iter().map(|channel| channel.name.clone()).collect();
  let positions: Vec<[f64; 3]> = cap.channels.iter().filter_map(|channel| channel.position).collect();

  MontageBasis::from_positions(&names, &positions, degree).map_err(BenchError::other)
}

/// Which windows go in which tile, and where each word lands in the step's word table.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
  /// The tiles: tokens and the windows (their index in the workload), in table order.
  pub(crate) tiles: Vec<(usize, Vec<usize>)>,
  /// For each reading, the table row of each of its words, then the zero row for each empty slot: `[B * L]`.
  pub(crate) place: Vec<u32>,
  /// Readings, `B`.
  pub(crate) rows: usize,
  /// Word slots per reading, `L`.
  pub(crate) words: usize,
}

impl Layout {
  /// The tiles and the gather of `workload` under the ladder.
  pub(crate) fn plan(workload: &Workload, sizes: &Sizes) -> Self {
    let max_tokens = sizes.config.max_tokens;
    let ladder = Ladder::new(&recipe::Ladder::default(), max_tokens);
    let mut rungs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (window, &samples) in workload.windows.iter().enumerate() {
      let rung = ladder.token_class(Ladder::tokens_of(samples).min(max_tokens));

      rungs.entry(rung as usize).or_default().push(window);
    }

    let mut tiles = Vec::new();
    let mut row_of = vec![0_u32; workload.windows.len()];
    let mut next = 0_u32;

    for (rung, windows) in rungs {
      for chunk in windows.chunks(sizes.tile_cap.max(1)) {
        for &window in chunk {
          row_of[window] = next;
          next += 1;
        }

        tiles.push((rung, chunk.to_vec()));
      }
    }

    let (rows, words) = (workload.readings.len(), workload.most_words());
    let mut place = Vec::with_capacity(rows * words);
    let mut first = 0_usize;

    for &count in &workload.readings {
      let count = count as usize;

      place.extend((0..words).map(|slot| if slot < count { row_of[first + slot] } else { next }));
      first += count;
    }

    Self {
      tiles,
      place,
      rows,
      words,
    }
  }
}

/// A device batch, the fit and the model that read it.
pub(crate) struct Prepared {
  /// The sizes it was made at.
  pub(crate) sizes: Sizes,
  /// The lengths it was made from.
  pub(crate) workload: Workload,
  /// The tiles and the gather.
  pub(crate) layout: Layout,
  /// The device.
  pub(crate) compute: Compute,
  /// The encoder, as the model a recipe builds.
  pub(crate) model: Model,
  /// The fit.
  pub(crate) fit: FitOp,
  /// The step's tensors.
  pub(crate) batch: DeviceBatch,
}

impl Prepared {
  /// Makes the step of `workload` at `sizes` on `compute`, its dropout masks built on the host and uploaded when
  /// `host_masks`, else left to the device.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the model, the fit or a mask cannot be made.
  pub(crate) fn make(
    compute: &Compute,
    sizes: Sizes,
    workload: Workload,
    host_masks: bool,
  ) -> Result<Self, BenchError> {
    let montage = sizes.montage()?;
    let config = ModelConfig::Encoder(sizes.config.clone());
    let model =
      Model::build(&config, &montage, sizes.rate_hz, sizes.text_dim, SEED, compute).map_err(BenchError::other)?;
    let layout = Layout::plan(&workload, &sizes);
    let device = compute.device();
    let channels = sizes.channels;
    let fit = identity_fit(channels, compute)?;

    let tiles: Vec<Tile> = layout
      .tiles
      .iter()
      .map(|(tokens, windows)| tile(&workload, *tokens, windows, channels, device))
      .collect();

    let reading_keys: Vec<u32> = (0..layout.rows).map(id).collect();
    let word_mask = word_mask(&workload, layout.words);

    let masks = if host_masks {
      MaskSource::Host(masks(&sizes, &layout, &tiles, &reading_keys, device)?)
    } else {
      MaskSource::Device
    };

    let batch = DeviceBatch {
      tiles,
      place: upload_keys(&layout.place, device),
      word_mask: Tensor::<2, Bool>::from_data(TensorData::new(word_mask, [layout.rows, layout.words]), device),
      keys: upload_keys(&reading_keys, device),
      rows: layout.rows,
      words: layout.words,
      update: 0,
      seed: SEED,
      masks,
    };

    Ok(Self {
      sizes,
      workload,
      layout,
      compute: compute.clone(),
      model,
      fit,
      batch,
    })
  }

  /// The encoder inside the model.
  ///
  /// # Errors
  ///
  /// [`BenchError::Check`] if the model is not the encoder, which `make` never builds.
  pub(crate) fn encoder(&self) -> Result<&Encoder, BenchError> {
    match &self.model {
      Model::Encoder(encoder) => Ok(encoder),
      Model::Windowed(_) => Err(BenchError::Check("the step's model is the thought encoder".to_owned())),
    }
  }

  /// The samples of every window as the device pads them: `4 n` for a tile of `n` tokens.
  pub(crate) fn padded_samples(&self) -> Vec<u32> {
    self
      .batch
      .tiles
      .iter()
      .flat_map(|tile| std::iter::repeat_n(id(STRIDE * tile.tokens), tile.windows))
      .collect()
  }

  /// The words of every reading as the device pads them: every slot of the step.
  pub(crate) fn padded_words(&self) -> Vec<u32> {
    vec![id(self.layout.words); self.layout.rows]
  }
}

/// A count or an index as a 32-bit id: a step has far fewer than 2^32 windows.
pub(crate) fn id(count: usize) -> u32 {
  u32::try_from(count).unwrap_or(u32::MAX)
}

/// The fit that leaves `channels` channels as they are: every channel good, no shift, a scale of one.
///
/// # Errors
///
/// [`BenchError::Other`] if the fit cannot be made on `compute`.
pub(crate) fn identity_fit(channels: usize, compute: &Compute) -> Result<FitOp, BenchError> {
  let tables = FitTables {
    shift: vec![0.0; channels],
    scale: FitScale::Diagonal(vec![1.0; channels]),
    good: vec![1; channels],
    class_group: vec![0],
    class_recording: vec![0],
    channels,
    clamp: None,
  };

  FitOp::new(&tables, compute).map_err(BenchError::other)
}

/// A made-up sample in `[-0.5, 0.5)` from `mix`, a number the caller builds from the sample's place.
pub(crate) fn made_up(mix: usize) -> f32 {
  f32::from(u8::try_from(mix % 97).unwrap_or(0)) / 97.0 - 0.5
}

/// One tile of `windows` of `workload` at `tokens` tokens, on `device`.
fn tile(workload: &Workload, tokens: usize, windows: &[usize], channels: usize, device: &Device) -> Tile {
  let rows = Tile::samples_for(tokens);
  let mut samples = vec![0.0_f32; windows.len() * rows * channels];
  let mut valid = vec![false; windows.len() * rows];

  // One window to a chunk, so the values do not depend on the number of threads.
  samples
    .par_chunks_mut(rows * channels)
    .zip(valid.par_chunks_mut(rows))
    .zip(windows.par_iter())
    .for_each(|((values, flags), &window)| {
      let length = (workload.windows[window] as usize).min(STRIDE * tokens);

      for row in LEAD..LEAD + length {
        flags[row] = true;

        for (channel, value) in values[row * channels..(row + 1) * channels].iter_mut().enumerate() {
          *value = made_up(window * 131 + row * 31 + channel * 7);
        }
      }
    });

  let keys: Vec<u32> = windows.iter().map(|&window| id(window)).collect();
  let count = windows.len();

  Tile {
    samples: Tensor::from_data(TensorData::new(samples, [count, rows, channels]), device),
    valid: Tensor::<2, Bool>::from_data(TensorData::new(valid, [count, rows]), device),
    class: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32; count], [count]), device),
    keys: upload_keys(&keys, device),
    tokens,
    windows: count,
  }
}

/// `[B, L]`: the slots that hold a word, reading by reading.
pub(crate) fn word_mask(workload: &Workload, words: usize) -> Vec<bool> {
  workload
    .readings
    .iter()
    .flat_map(|&count| (0..words).map(move |slot| slot < count as usize))
    .collect()
}

/// One mask to build: its group and site, the rows it has and the elements of each.
struct Wanted<'a> {
  /// The rows' group.
  group: Group,
  /// The dropout site.
  site: u32,
  /// The rows' ids.
  keys: &'a [u32],
  /// Elements of one row.
  per_row: usize,
}

/// The host masks of every dropout site of the encoder: the temporal stack's per tile, the word stack's and the
/// head's per step, each built on the host (in parallel across sites) and uploaded as the feed uploads them.
fn masks(
  sizes: &Sizes,
  layout: &Layout,
  tiles: &[Tile],
  reading_keys: &[u32],
  device: &Device,
) -> Result<HostMasks, BenchError> {
  let dropout = MaskSites::of(&ModelConfig::Encoder(sizes.config.clone()))
    .ok_or_else(|| BenchError::Check("the thought encoder's masks are built on the host".to_owned()))?;

  let mut wanted = Vec::new();
  let tile_keys: Vec<Vec<u32>> = layout
    .tiles
    .iter()
    .map(|(_, windows)| windows.iter().map(|&window| id(window)).collect())
    .collect();

  for (index, tile) in tiles.iter().enumerate() {
    for &site in &dropout.temporal {
      wanted.push(Wanted {
        group: Group::Tile(index),
        site,
        keys: &tile_keys[index],
        per_row: tile.tokens * dropout.temporal_width,
      });
    }
  }

  for &site in &dropout.words {
    wanted.push(Wanted {
      group: Group::Readings,
      site,
      keys: reading_keys,
      per_row: layout.words * dropout.word_width,
    });
  }

  for &(site, per_row) in &dropout.head {
    wanted.push(Wanted {
      group: Group::Readings,
      site,
      keys: reading_keys,
      per_row,
    });
  }

  let built: Vec<Vec<u8>> = wanted
    .par_iter()
    .map(|mask| {
      let mut bytes = vec![0_u8; mask.keys.len() * mask.per_row];

      host_mask(SEED, mask.site, 0, mask.keys, mask.per_row, dropout.rate, &mut bytes);

      bytes
    })
    .collect();

  let mut host = HostMasks::new();

  for (mask, bytes) in wanted.iter().zip(built) {
    host
      .upload(mask.group, mask.site, bytes, [mask.keys.len(), mask.per_row], device)
      .map_err(BenchError::other)?;
  }

  Ok(host)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::suites::compute::device;
  use crate::testing::TestResult;

  #[test]
  fn windows_are_grouped_by_rung_and_every_word_is_gathered_once() {
    let workload = Workload::tiny();
    let layout = Layout::plan(&workload, &Sizes::tiny());

    let placed: usize = layout.tiles.iter().map(|(_, windows)| windows.len()).sum();
    assert_eq!(placed, workload.windows.len());

    // Two readings of three and two words, three slots each: the second reading's last slot is the zero row.
    assert_eq!((layout.rows, layout.words), (2, 3));
    assert_eq!(layout.place.len(), 6);
    assert_eq!(layout.place[5], 5, "an empty slot points past the last word");

    let mut real: Vec<u32> = layout.place.iter().copied().filter(|&row| row < 5).collect();
    real.sort_unstable();
    assert_eq!(real, [0, 1, 2, 3, 4], "each word's row is taken once");
  }

  #[test]
  fn a_tile_never_holds_more_than_the_cap_and_a_rung_holds_its_windows() {
    let workload = Workload::histogram(8);
    let sizes = Sizes {
      tile_cap: 5,
      ..Sizes::full()
    };
    let layout = Layout::plan(&workload, &sizes);

    let ladder = Ladder::new(&recipe::Ladder::default(), sizes.config.max_tokens);

    for (rung, windows) in &layout.tiles {
      assert!(windows.len() <= 5);
      assert_eq!(
        ladder.token_class(id(*rung)) as usize,
        *rung,
        "a rung is one of the feed's token classes"
      );
      assert!(
        windows
          .iter()
          .all(|&window| (workload.windows[window] as usize).div_ceil(STRIDE) <= *rung)
      );
    }
  }

  #[test]
  fn a_tiny_step_encodes_on_host_masks_without_a_fallback() -> TestResult {
    let compute = device::for_tests()?;
    let step = Prepared::make(compute, Sizes::tiny(), Workload::tiny(), true)?;

    let out = step.model.encode(&step.batch, &step.fit, the::nn::dropout::Mode::Train);

    assert_eq!(out.dims(), [2, 12]);

    let MaskSource::Host(host) = &step.batch.masks else {
      return Err("the step was made with host masks".into());
    };

    assert_eq!(
      host.fallbacks(),
      0,
      "every site found the mask the feed would have uploaded"
    );

    Ok(())
  }
}
