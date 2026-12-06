//! Every module of the encoder against the f64 oracle of `the_kernels`, on Flex: in f32 within 1e-5 and in f64
//! within 1e-10 of the largest reference value, on random lengths and on the default policy's ZuCo-shaped ones
//! (windows of 121, 318 and 770 samples; readings of 11, 28 and 37 words). The `gradients` module holds autodiff to
//! central differences. The `windowed` module holds the windowed model to its own f64 oracle (`windowed_oracle`)
//! module by module and end to end over the batches of `windowed_inputs`, its closed forms to the oracle's counter,
//! and `windowed_gradients` its autodiff to central differences of that oracle.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

#[path = "reference/gradients.rs"]
mod gradients;

#[path = "reference/windowed.rs"]
mod windowed;

#[path = "reference/windowed_oracle.rs"]
mod windowed_oracle;

#[path = "reference/windowed_inputs.rs"]
mod windowed_inputs;

#[path = "reference/windowed_gradients.rs"]
mod windowed_gradients;

use burn::module::Module;
use burn::tensor::{DType, FloatDType, Tensor};
use the_nn::batch::{DeviceBatch, Tile};
use the_nn::blocks::key_mask;
use the_nn::config::{EncoderConfig, ModelConfig};
use the_nn::dropout::{MaskSource, Mode};
use the_nn::model::Model;

use common::{
  Evaluate, Oracle, RATE_HZ, SEED, TEXT_DIM, Window, ZUCO_READINGS, ZUCO_WINDOWS, basis, compute, device, encoder,
  fit_op, fitted_tile, flags, ints, montage, oracle_windows, read, relative, rounded, tables, tensor, tile, uniform,
};

/// The f32 bound: a pass of f32 rounding through every stage stays far inside it.
const F32: f64 = 1e-5;

/// The f64 bound.
const F64: f64 = 1e-10;

/// The dtypes a module is held to the oracle in, each with its bound.
const DTYPES: [(DType, FloatDType, f64); 2] = [(DType::F32, FloatDType::F32, F32), (DType::F64, FloatDType::F64, F64)];

/// Channels of the test montage: ZuCo's.
const CHANNELS: usize = 105;

/// Prints and checks one comparison.
fn check(what: &str, got: &[f64], want: &[f64], bound: f64) {
  let error = relative(got, want);
  println!("{what}: relative error {error:e}");

  assert!(error < bound, "{what}: relative error {error} is not below {bound}");
}

#[test]
fn the_projection_equals_the_oracle() {
  // The largest errors seen were 3.6e-7 (f32) and 6.3e-16 (f64) of the largest value.
  let device = device();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 11, &device);
  let mut oracle = Oracle::new(&encoder, &config);
  let samples = 121;
  let x = rounded(&uniform(SEED, 1, 2 * samples * CHANNELS, 2.0));
  let gains = [105.0 / 98.0, 1.0];

  let filters = oracle.filters(&basis(&montage(CHANNELS, config.degree)), CHANNELS);
  let want: Vec<f64> = (0..2)
    .flat_map(|at| {
      let rows = &x[at * samples * CHANNELS..(at + 1) * samples * CHANNELS];

      oracle.project(rows, &filters, CHANNELS, gains[at])
    })
    .collect();

  for (dtype, float, bound) in DTYPES {
    let got = encoder.projection.forward(
      tensor(x.clone(), [2, samples, CHANNELS], dtype, &device),
      &encoder.filters(float),
      tensor(gains.to_vec(), [2], dtype, &device),
    );

    check(&format!("projection, {dtype:?}"), &read(got), &want, bound);
  }
}

#[test]
fn the_stem_and_its_token_validity_equal_the_oracle() {
  // The largest errors seen were 8.8e-7 (f32, 80 tokens) and 2.2e-15 (f64, 193 tokens) of the largest value.
  let device = device();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 12, &device);
  let mut oracle = Oracle::new(&encoder, &config);
  let filters = config.filters as usize;

  for (tokens, len) in [(31, 121), (80, 318), (193, 770), (16, 37)] {
    let rows = Tile::samples_for(tokens);
    let x = rounded(&uniform(SEED, 2, rows * filters, 1.5));
    let valid: Vec<bool> = (0..rows).map(|row| (10..10 + len).contains(&row)).collect();
    let want = oracle.stem(&x);

    for (dtype, _, bound) in DTYPES {
      let got = encoder
        .stem
        .forward(tensor(x.clone(), [1, rows, filters], dtype, &device));

      check(&format!("stem, {tokens} tokens, {dtype:?}"), &read(got), &want, bound);
    }

    let got: Vec<bool> = encoder
      .stem
      .token_valid(flags(valid.clone(), [1, rows], &device), tokens)
      .into_data()
      .try_to_vec()
      .expect("bool data");
    let want: Vec<bool> = (0..tokens)
      .map(|token| valid[10 + 4 * token..14 + 4 * token].iter().any(|v| *v))
      .collect();

    assert_eq!(got, want, "token validity at {tokens} tokens");
    assert_eq!(
      got.iter().filter(|v| **v).count(),
      len.div_ceil(4),
      "a token per four samples"
    );
  }
}

#[test]
fn the_word_pool_and_the_head_equal_the_oracle() {
  // The largest errors seen were 5.6e-7 (f32, the head) and 3.3e-16 (f64) of the largest value.
  let device = device();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 13, &device);
  let mut oracle = Oracle::new(&encoder, &config);
  let (tokens, width, words) = (80, 64, 256);
  let x = rounded(&uniform(SEED, 3, 2 * tokens * width, 2.0));
  let valid: Vec<bool> = (0..2 * tokens).map(|at| at < tokens + 50).collect();
  let sentence = rounded(&uniform(SEED, 4, 2 * words, 2.0));
  let evaluate = Evaluate::new(2, &device);

  let pooled: Vec<f64> = (0..2)
    .flat_map(|at| {
      let pooled = oracle.pool(
        "word_pool.pool",
        &x[at * tokens * width..(at + 1) * tokens * width],
        &valid[at * tokens..(at + 1) * tokens],
      );

      oracle.linear("word_pool.map", &pooled, 1)
    })
    .collect();
  let hidden = oracle.linear("head.fc1", &sentence, 2);
  let hidden = the_kernels::oracle::gelu(&hidden, &mut oracle.count);
  let head = oracle.linear("head.fc2", &hidden, 2);

  for (dtype, _, bound) in DTYPES {
    let mask = key_mask(flags(valid.clone(), [2, tokens], &device));
    let got = encoder
      .word_pool
      .forward(tensor(x.clone(), [2, tokens, width], dtype, &device), &mask);

    check(&format!("word pool, {dtype:?}"), &read(got), &pooled, bound);

    let got = encoder.head.forward(
      tensor(sentence.clone(), [2, words], dtype, &device),
      &evaluate.cx(Mode::Evaluate),
    );

    check(&format!("head, {dtype:?}"), &read(got), &head, bound);
  }
}

/// The windows of the ZuCo-shaped tiles: each length at its ladder shape, with a random length and a padding window.
fn zuco_tiles(channels: usize) -> Vec<(usize, Vec<Option<Window>>)> {
  let window = |len: usize, stream: u64, class: usize| Some(Window::new(len, channels, stream, class));

  vec![
    (32, vec![window(ZUCO_WINDOWS[0], 10, 0), window(77, 11, 1), None]),
    (80, vec![window(ZUCO_WINDOWS[1], 12, 2), window(203, 13, 0)]),
    (208, vec![window(ZUCO_WINDOWS[2], 14, 1)]),
  ]
}

#[test]
fn the_words_of_a_tile_equal_the_oracle_with_the_fit_on_the_device() {
  // The fit, the projection, the stem, two blocks and the pool in f32: the largest errors seen were 2.5e-7 of the
  // largest value at 32 tokens, 2.2e-7 at 80 and 3.1e-7 at 208.
  let device = device();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 14, &device);
  let mut oracle = Oracle::new(&encoder, &config);
  let tables = tables(CHANNELS, 3);
  let fit = fit_op(&tables);
  let montage = montage(CHANNELS, config.degree);

  for (tokens, windows) in zuco_tiles(CHANNELS) {
    let windows: Vec<Option<&Window>> = windows.iter().map(Option::as_ref).collect();
    let tile = tile(&windows, tokens, CHANNELS, &device);
    let evaluate = Evaluate::new(windows.len(), &device);

    let got = read(encoder.words(&tile, &fit, &evaluate.cx(Mode::Evaluate)));
    let want = oracle_windows(&mut oracle, &fitted_tile(&windows, tokens, &tables), &montage, RATE_HZ);

    check(&format!("words, {tokens} tokens"), &got, &want, F32);
  }
}

#[test]
fn the_windows_equal_the_oracle_in_f64_at_500_hz_and_1_khz() {
  // The largest error seen was 4.5e-16 of the largest value, at either rate.
  let device = device();
  let config = EncoderConfig::default();
  let tables = tables(CHANNELS, 3);
  let montage = montage(CHANNELS, config.degree);

  for rate_hz in [RATE_HZ, 1000.0] {
    let encoder = encoder(&config, CHANNELS, 15, &device)
      .rebase(&montage, rate_hz)
      .expect("a valid rate");
    let mut oracle = Oracle::new(&encoder, &config);

    for (tokens, windows) in zuco_tiles(CHANNELS) {
      let windows: Vec<Option<&Window>> = windows.iter().map(Option::as_ref).collect();
      let fitted = fitted_tile(&windows, tokens, &tables);
      let (x, valid, gains) = fitted.clone();
      let rows = Tile::samples_for(tokens);
      let count = windows.len();
      let evaluate = Evaluate::new(count, &device);

      let got = encoder.windows(
        tensor(x, [count, rows, CHANNELS], DType::F64, &device),
        flags(valid, [count, rows], &device),
        tensor(gains, [count], DType::F64, &device),
        &encoder.filters(FloatDType::F64),
        &evaluate.cx(Mode::Evaluate),
      );
      let want = oracle_windows(&mut oracle, &fitted, &montage, rate_hz);

      check(
        &format!("windows, {tokens} tokens at {rate_hz} Hz, f64"),
        &read(got),
        &want,
        F64,
      );
    }
  }
}

/// A word table of `rows` rows (the last one zero) and the places of readings of `lengths` words in `slots` slots,
/// each real row taken once, in a shuffled order; empty slots point at the zero row.
fn readings(lengths: &[usize], slots: usize, width: usize) -> (Vec<f64>, Vec<i32>, Vec<bool>) {
  let total: usize = lengths.iter().sum();
  let mut table = rounded(&uniform(SEED, 5, total * width, 2.0));
  table.extend(vec![0.0; width]);

  let zero = i32::try_from(total).expect("few rows");
  let mut next = 0;
  let mut place = Vec::new();
  let mut mask = Vec::new();

  for len in lengths {
    for slot in 0..slots {
      if slot < *len {
        // A stride coprime with the total walks every row once, out of order.
        place.push(i32::try_from((next * 7) % total).expect("few rows"));
        next += 1;
      } else {
        place.push(zero);
      }

      mask.push(slot < *len);
    }
  }

  (table, place, mask)
}

/// The oracle's sentence vectors of `readings`.
fn oracle_sentences(
  oracle: &mut Oracle,
  (table, place, mask): &(Vec<f64>, Vec<i32>, Vec<bool>),
  slots: usize,
  width: usize,
) -> Vec<f64> {
  let rows = place.len() / slots;
  let mut out = Vec::new();

  for reading in 0..rows {
    let x: Vec<f64> = place[reading * slots..(reading + 1) * slots]
      .iter()
      .flat_map(|row| {
        let row = usize::try_from(*row).expect("a row");

        table[row * width..(row + 1) * width].to_vec()
      })
      .collect();

    out.extend(oracle.reading(&x, &mask[reading * slots..(reading + 1) * slots]));
  }

  out
}

#[test]
fn the_sentences_of_zuco_shaped_readings_equal_the_oracle() {
  // Four blocks of width 256, the pool and the head: the largest errors seen were 4.1e-7 (f32) and 4.6e-16 (f64)
  // of the largest value.
  let device = device();
  let config = EncoderConfig::default();
  let encoder = encoder(&config, CHANNELS, 16, &device);
  let mut oracle = Oracle::new(&encoder, &config);
  let (slots, width) = (ZUCO_READINGS[2], 256);
  let lengths = [ZUCO_READINGS[0], ZUCO_READINGS[1], ZUCO_READINGS[2], 5];
  let readings = readings(&lengths, slots, width);
  let want = oracle_sentences(&mut oracle, &readings, slots, width);
  let (table, place, mask) = readings;
  let rows = lengths.len();
  let evaluate = Evaluate::new(rows, &device);

  for (dtype, _, bound) in DTYPES {
    let got = encoder.sentences(
      tensor(table.clone(), [table.len() / width, width], dtype, &device),
      &ints(place.clone(), &device),
      &flags(mask.clone(), [rows, slots], &device),
      rows,
      slots,
      &evaluate.cx(Mode::Evaluate),
    );

    assert_eq!(got.dims(), [rows, TEXT_DIM]);
    check(&format!("sentences, {dtype:?}"), &read(got), &want, bound);
  }
}

#[test]
fn a_built_model_encodes_a_batch_as_the_oracle_does() {
  // Every stage, built through `Model::build` with the default initial weights: the largest error seen was 9.5e-7
  // of the largest value, in f32.
  let config = EncoderConfig::default();
  let montage = montage(CHANNELS, config.degree);
  let model = Model::build(
    &ModelConfig::Encoder(config.clone()),
    &montage,
    RATE_HZ,
    TEXT_DIM,
    7,
    compute(),
  )
  .expect("the model builds")
  .valid();
  let Model::Encoder(encoder) = &model else {
    panic!("an encoder");
  };
  let device = compute().device().clone();
  let mut oracle = Oracle::new(encoder, &config);
  let tables = tables(CHANNELS, 3);
  let fit = fit_op(&tables);
  let shapes = zuco_tiles(CHANNELS);
  let mut tiles = Vec::new();
  let mut words = Vec::new();

  for (tokens, windows) in &shapes {
    let windows: Vec<Option<&Window>> = windows.iter().map(Option::as_ref).collect();

    tiles.push(tile(&windows, *tokens, CHANNELS, &device));
    words.extend(oracle_windows(
      &mut oracle,
      &fitted_tile(&windows, *tokens, &tables),
      &montage,
      RATE_HZ,
    ));
  }

  // Rows 0..6 are the six windows in tile order (row 2 is the padding window); row 6 is the zero row.
  let place = vec![3, 0, 5, 6, 1, 4, 6, 6, 5, 6, 6, 6];
  let mask: Vec<bool> = place.iter().map(|row| *row != 6).collect();
  let mut table = words;
  table.extend(vec![0.0; 256]);
  let want = oracle_sentences(&mut oracle, &(table, place.clone(), mask.clone()), 4, 256);
  let batch = DeviceBatch {
    tiles,
    place: ints(place, &device),
    word_mask: flags(mask, [3, 4], &device),
    keys: ints(vec![0, 1, 2], &device),
    rows: 3,
    words: 4,
    update: 1,
    seed: 9,
    masks: MaskSource::Device,
  };

  let got: Tensor<2> = model.encode(&batch, &fit, Mode::Evaluate);

  check("model", &read(got), &want, F32);
}
