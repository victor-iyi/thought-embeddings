//! Padding changes nothing: a window's vector is the same alone and in any tile, a padding window changes no other,
//! a reading's vector is the same with any batch-mates, an all-masked window pools to zeros; shifting every position
//! by a constant leaves rotary attention unchanged; permuting channels with their positions changes nothing; 28, 64
//! and 105 channels run the same weights. Each within 1e-6 of the largest value, unless a test says otherwise.

#[path = "reference/support.rs"]
mod support;

use burn::store::ModuleSnapshot;
use burn::tensor::{DType, Device, FloatDType, Tensor};
use the_nn::batch::{FitScale, FitTables, Tile};
use the_nn::blocks::key_mask;
use the_nn::config::EncoderConfig;
use the_nn::dropout::Mode;
use the_nn::harmonics::MontageBasis;

use support::{
  Evaluate, Oracle, RATE_HZ, SEED, Window, encoder, fit_op, fitted_tile, flags, ints, montage, names, oracle_windows,
  positions, read, relative, tables, tensor, tile, uniform,
};

/// Channels of the test montage.
const CHANNELS: usize = 105;

/// The bound of an invariance.
const SAME: f64 = 1e-6;

/// Prints and checks that `got` is `want` within `bound`.
fn same(what: &str, got: &[f64], want: &[f64], bound: f64) {
  let error = relative(got, want);
  println!("{what}: relative difference {error:e}");

  assert!(
    got.iter().all(|value| value.is_finite()),
    "{what}: a value that is not finite"
  );
  assert!(
    error < bound,
    "{what}: relative difference {error} is not below {bound}"
  );
}

/// Row `row` of a `[rows, width]` table.
fn row(values: &[f64], row: usize, width: usize) -> &[f64] {
  &values[row * width..(row + 1) * width]
}

#[test]
fn a_window_gives_the_same_vector_alone_and_in_any_tile_and_padding_windows_change_nothing() {
  // The largest differences seen were 1.9e-7 (evaluate) and 1.3e-7 (train) of the largest value: f32 products of
  // other shapes, summed in another order.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 21, &device);
  let tables = tables(CHANNELS, 3);
  let fit = fit_op(&tables);
  let window = Window::new(121, CHANNELS, 30, 1);
  let other = Window::new(77, CHANNELS, 31, 2);
  let third = Window::new(40, CHANNELS, 32, 0);
  let width = 256;

  // (tokens, windows, where the window sits); the window keeps its dropout row id 7 in every tile.
  let placements: [(usize, Vec<Option<&Window>>, usize); 4] = [
    (31, vec![Some(&window)], 0),
    (48, vec![Some(&other), None, Some(&window), Some(&third)], 2),
    (80, vec![Some(&window), None], 0),
    (208, vec![None, None, Some(&third), Some(&window)], 3),
  ];

  let mut by_mode = Vec::new();

  for mode in [Mode::Evaluate, Mode::Train] {
    let mut alone = Vec::new();

    for (tokens, windows, at) in &placements {
      let mut tile = tile(windows, *tokens, CHANNELS, &device);
      let keys: Vec<i32> = (0..windows.len())
        .map(|index| {
          if index == *at {
            7
          } else {
            100 + i32::try_from(index).expect("few")
          }
        })
        .collect();
      tile.keys = ints(keys, &device);

      let evaluate = Evaluate::new(windows.len(), &device);
      let cx = the_nn::dropout::DropCx {
        keys: &tile.keys,
        ..evaluate.cx(mode)
      };
      let words = read(encoder.words(&tile, &fit, &cx));
      let got = row(&words, *at, width).to_vec();

      if alone.is_empty() {
        alone = got;
      } else {
        same(&format!("{mode:?}, a window at {tokens} tokens"), &got, &alone, SAME);
      }
    }

    by_mode.push(alone);
  }

  assert_ne!(by_mode[0], by_mode[1], "training drops");
}

#[test]
fn an_all_masked_window_pools_to_zeros_whatever_its_rows_hold() {
  // A window with no valid sample is a padding window: whatever reaches its rows, every token is masked, its pool is
  // zeros and its word vector is the word map's bias, finite. Exactly equal: the pool's weights are all zero.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 22, &device);
  let rows = Tile::samples_for(32);
  let evaluate = Evaluate::new(1, &device);
  let pass = |values: Vec<f64>| {
    read(encoder.windows(
      tensor(values, [1, rows, CHANNELS], DType::F32, &device),
      flags(vec![false; rows], [1, rows], &device),
      tensor(vec![1.0], [1], DType::F32, &device),
      &encoder.filters(FloatDType::F32),
      &evaluate.cx(Mode::Evaluate),
    ))
  };

  let noise = pass(uniform(SEED, 33, rows * CHANNELS, 4.0));
  let zeros = pass(vec![0.0; rows * CHANNELS]);

  assert!(noise.iter().all(|value| value.is_finite()));
  assert_eq!(noise, zeros);
}

/// A word table of `rows` random rows of `width`, then the zero row.
fn table(rows: usize, width: usize) -> Vec<f64> {
  let mut table = support::rounded(&uniform(SEED, 34, rows * width, 2.0));
  table.extend(vec![0.0; width]);

  table
}

#[test]
fn a_reading_gives_the_same_vector_with_any_batch_mates() {
  // The largest differences seen were 1.5e-7 (evaluate) and 1.6e-7 (train) of the largest value.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 23, &device);
  let width = 256;
  let table = table(40, width);
  let zero = 40;
  let reading = [12, 3, 27, 8, 19];

  // (slots, readings by their rows, where the reading sits); the reading keeps its row id 7.
  let batches: [(usize, Vec<Vec<i32>>, usize); 3] = [
    (5, vec![reading.to_vec()], 0),
    (
      9,
      vec![vec![0, 1], reading.to_vec(), vec![2, 4, 5, 6, 9, 10, 11, 13, 14]],
      1,
    ),
    (37, vec![vec![], vec![15, 16, 17], reading.to_vec()], 2),
  ];

  let mut by_mode = Vec::new();

  for mode in [Mode::Evaluate, Mode::Train] {
    let mut alone = Vec::new();

    for (slots, readings, at) in &batches {
      let place: Vec<i32> = readings
        .iter()
        .flat_map(|rows| (0..*slots).map(|slot| rows.get(slot).copied().unwrap_or(zero)))
        .collect();
      let mask: Vec<bool> = place.iter().map(|row| *row != zero).collect();
      let keys: Vec<i32> = (0..readings.len())
        .map(|index| {
          if index == *at {
            7
          } else {
            50 + i32::try_from(index).expect("few")
          }
        })
        .collect();
      let keys = ints(keys, &device);
      let evaluate = Evaluate::new(readings.len(), &device);
      let cx = the_nn::dropout::DropCx {
        keys: &keys,
        group: the_nn::dropout::Group::Readings,
        ..evaluate.cx(mode)
      };

      let out = read(encoder.sentences(
        tensor(table.clone(), [41, width], DType::F32, &device),
        &ints(place, &device),
        &flags(mask, [readings.len(), *slots], &device),
        readings.len(),
        *slots,
        &cx,
      ));
      let got = row(&out, *at, 768).to_vec();

      if alone.is_empty() {
        alone = got;
      } else {
        same(
          &format!("{mode:?}, a reading among {} at {slots} slots", readings.len()),
          &got,
          &alone,
          SAME,
        );
      }
    }

    by_mode.push(alone);
  }

  assert_ne!(by_mode[0], by_mode[1], "training drops");
}

#[test]
fn shifting_every_position_by_a_constant_leaves_rotary_attention_unchanged() {
  // A shift of 1234.5 in f64: the largest difference seen was 3.4e-16 of the largest value. In f32 an angle rounds
  // at its position's own scale, so the shift is 16 tokens and the bound the reference tests' 1e-5: the largest
  // difference seen was 1.8e-7.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 24, &device);
  let (windows, tokens, width) = (2, 80, 64);
  let x = uniform(SEED, 35, windows * tokens * width, 2.0);
  let valid: Vec<bool> = (0..windows * tokens)
    .map(|at| at % tokens < 70 - 30 * (at / tokens))
    .collect();
  let evaluate = Evaluate::new(windows, &device);

  for (dtype, float, shift, bound) in [
    (DType::F64, FloatDType::F64, 1234.5, 1e-10),
    (DType::F32, FloatDType::F32, 16.0, 1e-5),
  ] {
    let mask = key_mask(flags(valid.clone(), [windows, tokens], &device));
    let positions = encoder.temporal_positions(windows, tokens, float, &device);
    let pass = |positions: Tensor<2>| {
      read(encoder.temporal.forward(
        tensor(x.clone(), [windows, tokens, width], dtype, &device),
        &positions,
        &mask,
        &evaluate.cx(Mode::Evaluate),
      ))
    };

    let base = pass(positions.clone());
    let shifted = pass(positions.add_scalar(shift));
    // Padded queries attend to the valid keys too, but nothing reads them; the valid rows are compared.
    let (base, shifted): (Vec<f64>, Vec<f64>) = base
      .iter()
      .zip(&shifted)
      .enumerate()
      .filter(|(at, _)| valid[at / width])
      .map(|(_, (a, b))| (*a, *b))
      .unzip();

    same(&format!("a shift of {shift} in {dtype:?}"), &shifted, &base, bound);
  }
}

/// `tables` with its channels reordered by `order`: channel `c` of the result is channel `order[c]` of `tables`.
fn permute_tables(tables: &FitTables, order: &[usize]) -> FitTables {
  let channels = tables.channels;
  let permute = |values: &[f32]| -> Vec<f32> {
    values
      .chunks_exact(channels)
      .flat_map(|row| order.iter().map(|channel| row[*channel]))
      .collect()
  };
  let FitScale::Diagonal(scale) = &tables.scale else {
    panic!("the test fits are z-scores");
  };

  FitTables {
    shift: permute(&tables.shift),
    scale: FitScale::Diagonal(permute(scale)),
    good: tables
      .good
      .chunks_exact(channels)
      .flat_map(|row| order.iter().map(|channel| row[*channel]))
      .collect(),
    ..tables.clone()
  }
}

#[test]
fn permuting_channels_with_their_positions_changes_nothing() {
  // The largest difference seen was 1.4e-7 of the largest value: the projection sums the channels in another order.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 25, &device);
  let order: Vec<usize> = (0..CHANNELS).map(|channel| (channel * 17 + 5) % CHANNELS).collect();
  let names: Vec<String> = order.iter().map(|channel| names(CHANNELS)[*channel].clone()).collect();
  let xyz: Vec<[f64; 3]> = order.iter().map(|channel| positions(CHANNELS)[*channel]).collect();
  let permuted_montage = MontageBasis::from_positions(&names, &xyz, config.degree).expect("a valid montage");
  let permuted = encoder
    .clone()
    .rebase(&permuted_montage, RATE_HZ)
    .expect("the same degree");
  let tables = tables(CHANNELS, 2);
  let window = Window::new(318, CHANNELS, 36, 1);
  let moved = Window {
    samples: window
      .samples
      .as_chunks::<CHANNELS>()
      .0
      .iter()
      .flat_map(|sample| order.iter().map(|channel| sample[*channel]))
      .collect(),
    class: 1,
  };
  let evaluate = Evaluate::new(2, &device);

  let got = read(permuted.words(
    &tile(&[Some(&moved), None], 80, CHANNELS, &device),
    &fit_op(&permute_tables(&tables, &order)),
    &evaluate.cx(Mode::Evaluate),
  ));
  let want = read(encoder.words(
    &tile(&[Some(&window), None], 80, CHANNELS, &device),
    &fit_op(&tables),
    &evaluate.cx(Mode::Evaluate),
  ));

  same("channels permuted with their positions", &got, &want, SAME);
}

#[test]
fn montages_of_28_64_and_105_channels_run_the_same_weights() {
  // Each against the oracle on its own montage, in f32: the largest errors seen were 1.4e-7 (28), 1.8e-7 (64) and
  // 2.5e-7 (105) of the largest value; the bound is the reference tests' 1e-5.
  let device = Device::flex();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 26, &device);
  let weights = |encoder: &the_nn::encoder::Encoder| -> Vec<(String, Vec<f64>)> {
    let mut params: Vec<(String, Vec<f64>)> = support::params(encoder).into_iter().collect();
    params.sort_by(|a, b| a.0.cmp(&b.0));

    params
  };
  let before = weights(&encoder);

  for channels in [28, 64, 105] {
    let montage = montage(channels, config.degree);
    let rebased = encoder.clone().rebase(&montage, RATE_HZ).expect("the same degree");
    let tables = tables(channels, 2);
    let window = Window::new(121, channels, 37, 0);
    let windows = [Some(&window), None];
    let evaluate = Evaluate::new(2, &device);
    let mut oracle = Oracle::new(&rebased, &config);

    assert_eq!(rebased.projection.channels(), channels);
    assert_eq!(weights(&rebased), before, "the weights do not move");
    assert_eq!(
      rebased.collect(None, None, false).len(),
      encoder.collect(None, None, false).len()
    );

    let got = read(rebased.words(
      &tile(&windows, 32, channels, &device),
      &fit_op(&tables),
      &evaluate.cx(Mode::Evaluate),
    ));
    let want = oracle_windows(&mut oracle, &fitted_tile(&windows, 32, &tables), &montage, RATE_HZ);

    same(&format!("{channels} channels against the oracle"), &got, &want, 1e-5);
  }
}
