//! Prints the shape after every stage of the default encoder for one synthetic tile on Flex: three windows (121 and
//! 90 samples, and a padding window) at 32 tokens, gathered into two readings.

use burn::tensor::{Bool, FloatDType, Int, Tensor, TensorData};
use the_compute::{Compute, DeviceSpec, Settings};
use the_nn::batch::{FitOp, FitScale, FitTables, Tile};
use the_nn::blocks::key_mask;
use the_nn::config::EncoderConfig;
use the_nn::dropout::{DropCx, Group, MaskSource, Mode};
use the_nn::encoder::Encoder;
use the_nn::harmonics::MontageBasis;
use the_nn::init::{by_role, fill};

/// Channels of the synthetic montage.
const CHANNELS: usize = 105;

/// Tokens of the tile.
const TOKENS: usize = 32;

/// Real samples of each window; 0 is a padding window.
const LENGTHS: [usize; 3] = [121, 90, 0];

/// `n` positions on the upper part of a unit sphere (a Fibonacci spiral): a stand-in for a montage.
fn positions(n: usize) -> Vec<[f64; 3]> {
  let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
  let total = f64::from(u32::try_from(n).unwrap_or(u32::MAX));

  (0..u32::try_from(n).unwrap_or(u32::MAX))
    .map(|channel| {
      let at = f64::from(channel);
      let z = 1.0 - 1.1 * (at + 0.5) / total;
      let r = (1.0 - z * z).sqrt();

      [r * (golden * at).cos(), r * (golden * at).sin(), z]
    })
    .collect()
}

/// Prints one stage's shape.
fn show(stage: &str, dims: &[usize]) {
  println!("{stage:<42} {dims:?}");
}

/// Builds the encoder and the tile, runs every stage and prints its shape.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tuning = tempfile::tempdir()?;
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;
  let device = compute.device();
  let config = EncoderConfig::default();
  let names: Vec<String> = (0..CHANNELS).map(|channel| format!("E{channel}")).collect();
  let montage = MontageBasis::from_positions(&names, &positions(CHANNELS), config.degree)?;
  let encoder = fill(Encoder::new(&config, &montage, 500.0, 768, device)?, 1, &by_role)?;

  // The tile: each window's samples after the stem's 10 rows of padding, as the feed lays them out.
  let rows = Tile::samples_for(TOKENS);
  let windows = LENGTHS.len();
  let samples: Vec<f32> = (0..windows * rows * CHANNELS)
    .map(|at| {
      let (window, row) = (at / (rows * CHANNELS), (at / CHANNELS) % rows);

      if (10..10 + LENGTHS[window]).contains(&row) {
        1.0
      } else {
        0.0
      }
    })
    .collect();
  let valid: Vec<bool> = (0..windows * rows)
    .map(|at| (10..10 + LENGTHS[at / rows]).contains(&(at % rows)))
    .collect();
  let tile = Tile {
    samples: Tensor::from_data(TensorData::new(samples, [windows, rows, CHANNELS]), device),
    valid: Tensor::<2, Bool>::from_data(TensorData::new(valid, [windows, rows]), device),
    class: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32; windows], [windows]), device),
    keys: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1, 2], [windows]), device),
    tokens: TOKENS,
    windows,
  };
  let fit = FitOp::new(
    &FitTables {
      shift: vec![0.0; CHANNELS],
      scale: FitScale::Diagonal(vec![1.0; CHANNELS]),
      good: vec![1; CHANNELS],
      class_group: vec![0],
      class_recording: vec![0],
      channels: CHANNELS,
      clamp: None,
    },
    &compute,
  )?;
  let source = MaskSource::Device;
  let cx = DropCx {
    mode: Mode::Evaluate,
    seed: 0,
    update: 0,
    keys: &tile.keys,
    source: &source,
    group: Group::Tile(0),
  };

  show("tile samples [W, 4 n + 21, C]", &tile.samples.dims());

  let fitted = fit.forward(&tile);
  show("fit [W, 4 n + 21, C]", &fitted.dims());

  let filters = encoder.filters(FloatDType::F32);
  show("filters A [C, K]", &filters.dims());

  let projected = encoder.projection.forward(fitted, &filters, fit.gain(&tile));
  show("projection [W, 4 n + 21, K]", &projected.dims());

  let tokens = encoder.stem.forward(projected);
  show("stem [W, n, d_t]", &tokens.dims());

  let valid = encoder.stem.token_valid(tile.valid.clone(), TOKENS);
  show("token validity [W, n]", &valid.dims());

  let mask = key_mask(valid);
  let positions = encoder.temporal_positions(windows, TOKENS, FloatDType::F32, device);
  let tokens = encoder.temporal.forward(tokens, &positions, &mask, &cx);
  show("temporal stack [W, n, d_t]", &tokens.dims());

  let words = encoder.word_pool.forward(tokens, &mask);
  show("word pool [W, d_w]", &words.dims());

  let table = encoder.table(vec![words]);
  show("word table [N + 1, d_w]", &table.dims());

  // Two readings of two slots: the two real windows, then one word and an empty slot (the zero row, 3).
  let place = Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1, 1, 3], [4]), device);
  let word_mask = Tensor::<2, Bool>::from_data(TensorData::new(vec![true, true, true, false], [2, 2]), device);
  let keys = Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1], [2]), device);
  let readings = DropCx {
    keys: &keys,
    group: Group::Readings,
    ..cx
  };
  let gathered = table.clone().select(0, place.clone()).reshape([2, 2, 256]);
  show("gathered readings [B, L, d_w]", &gathered.dims());

  let word_keys = key_mask(word_mask.clone());
  let positions = encoder.word_positions(2, 2, FloatDType::F32, device);
  let stacked = encoder.words.forward(gathered, &positions, &word_keys, &readings);
  show("word stack [B, L, d_w]", &stacked.dims());

  let pooled = encoder.sentence_pool.forward(stacked, &word_keys);
  show("sentence pool [B, d_w]", &pooled.dims());

  let head = encoder.head.forward(pooled, &readings);
  show("head [B, d_e]", &head.dims());

  let sentences = encoder.sentences(table, &place, &word_mask, 2, 2, &readings);
  show("Encoder::sentences, in one call [B, d_e]", &sentences.dims());
  println!("dtype of the sentence vectors: {:?}", sentences.dtype());

  Ok(())
}
