//! Every module of the windowed model against its f64 oracle, on Flex: the harmonic code, the spatial mixer, the raw
//! conformer, the attention's all-masked rule, the word stack with its key mask, and the whole model end to end, in
//! f32 within 1e-5 and in f64 within 1e-10 of the largest reference value; and the closed forms against the
//! oracle's counter.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use burn::module::Module;
use burn::tensor::DType;
use the_kernels::oracle::Counter;
use the_nn::batch::{FitOp, FitTables};
use the_nn::blocks::key_mask;
use the_nn::config::{ModelConfig, WindowedConfig};
use the_nn::cost::{ClosedForm, CostShape};
use the_nn::dropout::Mode;
use the_nn::init::fill;
use the_nn::model::Model;
use the_nn::windowed::Attention;

use super::common::{
  Evaluate, RATE_HZ, SEED, compute, device, fit_op, flags, montage, params, read, real, rounded, scheme, tables,
  tensor, uniform,
};
use super::windowed_inputs::{
  CHANNELS, TEXT, WINDOW, after_the_fit, batch, electrodes_first, filled, fitted_windows, inputs, tiny,
};
use super::windowed_oracle::{WindowedInputs, WindowedOracle, attend, word_mask};
use super::{DTYPES, F32, F64, check};

/// The closed form's cost of `inputs` against the oracle's counter, multiply-adds exactly; the element operations
/// too, but for the mean over time.
fn closed_forms_hold(config: &WindowedConfig, text: usize, inputs: &WindowedInputs, counter: Counter) {
  let recorded: Vec<u32> = inputs
    .valid
    .chunks_exact(inputs.window)
    .map(|valid| u32::try_from(valid.iter().filter(|flag| **flag).count()).expect("short"))
    .collect();
  let words = vec![u32::try_from(inputs.words).expect("few"); inputs.rows];
  let shape = CostShape {
    channels: u32::try_from(inputs.channels).expect("few"),
    window_samples: &recorded,
    words_per_reading: &words,
  };
  let closed = config.with_text(text as u64);
  let cost = closed.forward(&shape);

  // The closed form counts the conformer's mean over time as `S F` element operations per window; the oracle takes
  // that mean in a plain loop, which no kernel counts. Every other element operation is the kernels' own.
  let mean = recorded.len() as u64 * closed.steps() * u64::from(config.filters);

  println!(
    "closed form: {} multiply-adds, {} element operations; oracle: {} and {} (+ {mean} for the mean)",
    cost.macs, cost.elementwise, counter.macs, counter.elementwise
  );

  assert_eq!(cost.macs, counter.macs, "multiply-adds");
  assert_eq!(cost.elementwise, counter.elementwise + mean, "element operations");
}

#[test]
fn the_harmonic_code_equals_the_oracle() {
  // The largest errors seen were 1.3e-7 (f32, degree 6) and 1.8e-16 (f64) of the largest value.
  let device = device();

  // At degree 2 and 6 on a montage of that degree, and at degree 2 on a montage made at degree 6.
  for (degree, made) in [(2, 2), (6, 6), (2, 6)] {
    let config = WindowedConfig { degree, ..tiny() };
    let montage = montage(CHANNELS, made);
    let model = filled(&config, &montage, TEXT, 21, &device);
    let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);
    let want = oracle.code();

    for (_, float, bound) in DTYPES {
      let got = read(
        model
          .frontend
          .as_ref()
          .expect("a windowed front end")
          .spatial_mixer
          .pos
          .forward(float),
      );

      check(
        &format!("code at degree {degree} (montage {made}), {float:?}"),
        &got,
        &want,
        bound,
      );
    }
  }
}

#[test]
fn the_spatial_mixer_equals_the_oracle() {
  // At the defaults (105 electrodes, 350 samples, 7 heads): the largest errors seen were 1.8e-7 (f32) and 2.5e-16
  // (f64) of the largest value.
  let device = device();
  let config = WindowedConfig::default();
  let (channels, samples) = (105, 350);
  let montage = montage(channels, config.degree);
  let model = filled(&config, &montage, 768, 22, &device);
  let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);
  let windows = rounded(&uniform(SEED, 51, 2 * channels * samples, 2.0));
  let code = oracle.code();
  let want: Vec<f64> = windows
    .chunks_exact(channels * samples)
    .flat_map(|window| oracle.mixer(window, &code))
    .collect();
  let evaluate = Evaluate::new(2, &device);

  for (dtype, _, bound) in DTYPES {
    let got = model
      .frontend
      .as_ref()
      .expect("a windowed front end")
      .spatial_mixer
      .forward(
        tensor(windows.clone(), [2, channels, samples], dtype, &device),
        &evaluate.cx(Mode::Evaluate),
      );

    check(&format!("spatial mixer, {dtype:?}"), &read(got), &want, bound);
  }
}

#[test]
fn the_raw_conformer_equals_the_oracle() {
  // The largest errors seen were 1.5e-7 (f32, kernel 5; 7.8e-8 with kernel 4) and 1.3e-16 (f64) of the largest value.
  let device = device();
  let montage = montage(CHANNELS, 2);

  for kernel in [5, 4] {
    let config = WindowedConfig { kernel, ..tiny() };
    let model = filled(&config, &montage, TEXT, 23, &device);
    let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);

    // Three windows, the second recorded for 13 samples and zero-padded to 21.
    let mut windows = rounded(&uniform(SEED, 52, 3 * WINDOW * CHANNELS, 2.0));
    for sample in 13..WINDOW {
      windows[(WINDOW + sample) * CHANNELS..(WINDOW + sample + 1) * CHANNELS].fill(0.0);
    }

    let windows = electrodes_first(&windows, CHANNELS, WINDOW);
    let code = oracle.code();
    let want: Vec<f64> = windows
      .as_chunks::<{ CHANNELS * WINDOW }>()
      .0
      .iter()
      .flat_map(|window| oracle.conformer(window, &code))
      .collect();
    let evaluate = Evaluate::new(3, &device);

    for (dtype, _, bound) in DTYPES {
      let got = model.frontend.as_ref().expect("a windowed front end").forward(
        tensor(windows.clone(), [3, CHANNELS, WINDOW], dtype, &device),
        &evaluate.cx(Mode::Evaluate),
      );

      check(
        &format!("raw conformer, kernel {kernel}, {dtype:?}"),
        &read(got),
        &want,
        bound,
      );
    }
  }
}

#[test]
fn a_query_whose_keys_are_all_masked_weighs_every_key_equally() {
  // The largest errors seen were 8.9e-8 (f32) and 1.8e-16 (f64) of the largest value; the rule itself 1.2e-16.
  let device = device();
  let (width, heads, keys) = (16, 4, 5);
  let attention = fill(
    Attention::new(width, heads, 0.0, 0, &device).expect("an attention"),
    24,
    &scheme,
  )
  .expect("the attention fills");
  let parameters = params(&attention);
  let x = rounded(&uniform(SEED, 53, 2 * keys * width, 2.0));

  // The first item's keys are all masked; the second's are all but one.
  let valid: Vec<bool> = (0..2 * keys).map(|at| at >= keys && at != keys + 2).collect();
  let mut count = Counter::default();
  let want: Vec<f64> = (0..2)
    .flat_map(|item| {
      let rows = &x[item * keys * width..(item + 1) * keys * width];

      attend(
        &parameters,
        &mut count,
        "",
        rows,
        heads,
        None,
        &valid[item * keys..(item + 1) * keys],
      )
    })
    .collect();

  // The rule itself: the all-masked item's output is the output map of the values' mean.
  let mut values_count = Counter::default();
  let values = super::common::params::linear(&parameters, &mut values_count, "v", &x[..keys * width], keys);
  let mean: Vec<f64> = (0..width)
    .map(|column| (0..keys).map(|key| values[key * width + column]).sum::<f64>() / real(keys))
    .collect();
  let uniform_out = super::common::params::linear(&parameters, &mut values_count, "out", &mean, 1);

  check("the all-masked rule", &want[..width], &uniform_out, F64);

  for (dtype, _, bound) in DTYPES {
    let mask = key_mask(flags(valid.clone(), [2, keys], &device));
    let evaluate = Evaluate::new(2, &device);
    let got = attention.forward(
      tensor(x.clone(), [2, keys, width], dtype, &device),
      None,
      Some(&mask),
      &evaluate.cx(Mode::Evaluate),
    );

    check(
      &format!("attention with an all-masked item, {dtype:?}"),
      &read(got),
      &want,
      bound,
    );
  }
}

#[test]
fn the_word_stack_equals_the_oracle_with_its_key_mask() {
  // The largest errors seen were 2.0e-7 (f32) and 3.2e-16 (f64) of the largest value.
  let device = device();
  let config = tiny();
  let montage = montage(CHANNELS, 2);
  let model = filled(&config, &montage, TEXT, 25, &device);
  let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);
  let (rows, slots, width) = (2, 5, 16);
  let x = rounded(&uniform(SEED, 54, rows * slots * width, 2.0));

  // The first reading's second and last slots are masked; the second reading counts every slot.
  let valid: Vec<bool> = (0..rows * slots)
    .map(|at| at >= slots || (at != 1 && at != 4))
    .collect();
  let positions: Vec<f64> = (0..slots).map(real).collect();
  let want: Vec<f64> = (0..rows)
    .flat_map(|row| {
      oracle.words(
        &x[row * slots * width..(row + 1) * slots * width],
        &positions,
        &valid[row * slots..(row + 1) * slots],
      )
    })
    .collect();
  let readings = Evaluate::new(rows, &device);

  for (dtype, _, bound) in DTYPES {
    let at: Vec<f64> = (0..rows).flat_map(|_| positions.clone()).collect();
    let got = model.context_encoder.as_ref().expect("a word stack").forward(
      tensor(x.clone(), [rows, slots, width], dtype, &device),
      &tensor(at, [rows, slots], dtype, &device),
      &key_mask(flags(valid.clone(), [rows, slots], &device)),
      &readings.cx(Mode::Evaluate),
    );

    check(&format!("word stack, {dtype:?}"), &read(got), &want, bound);
  }
}

/// The end-to-end batch at the small sizes: reading 0 holds a sentence of four words whose second was not fixated,
/// a slot past its end and a window recorded for 13 samples; reading 1 a sentence of three words none of which was
/// fixated (their windows recorded all the same); reading 2 five fixated words.
fn small_batch() -> WindowedInputs {
  let slots = [
    [true, true, true, true, false],
    [true, true, true, false, false],
    [true; 5],
  ]
  .concat();
  let fixated = [[true, false, true, true, false], [false; 5], [true; 5]].concat();
  let recorded: Vec<usize> = (0..15)
    .map(|slot| match slot {
      2 => 13,
      _ if slots[slot] && (fixated[slot] || (5..10).contains(&slot)) => WINDOW,
      _ => 0,
    })
    .collect();

  inputs([3, 5, CHANNELS, WINDOW], &slots, &fixated, &recorded, 55)
}

/// The f32 vectors of `model` over `inputs` through `Model::encode`, fitted by `fit`.
fn encoded(model: &Model, inputs: &WindowedInputs, fit: &FitOp) -> Vec<f64> {
  read(model.encode(&batch(inputs, DType::F32, compute().device()), fit, Mode::Evaluate))
}

#[test]
fn the_windowed_model_equals_the_oracle_end_to_end() {
  // The largest errors seen were 6.7e-8 (f32, small, either montage), 1.9e-16 (f64 after the fit, small) and 1.0e-6
  // (f32, default config cut down) of the largest value.
  let device = device();
  let tables: FitTables = tables(CHANNELS, 2);
  let fit = fit_op(&tables);

  // The small config, on a montage of its degree and on one made at degree 6.
  for made in [2, 6] {
    let config = tiny();
    let montage = montage(CHANNELS, made);
    let model = Model::Windowed(filled(&config, &montage, TEXT, 26, &device));
    let Model::Windowed(windowed) = &model else {
      panic!("a windowed model");
    };
    let mut oracle = WindowedOracle::new(windowed, &config, &montage.xyz);
    let inputs = small_batch();
    let want = oracle.encode(&inputs, Some(&tables));

    check(
      &format!("end to end, small, montage at degree {made}, F32"),
      &encoded(&model, &inputs, &fit),
      &want,
      F32,
    );

    let windows = tensor(
      fitted_windows(&inputs, Some(&tables)),
      [15, CHANNELS, WINDOW],
      DType::F64,
      &device,
    );
    let got = after_the_fit(windowed, windows, &batch(&inputs, DType::F32, &device), Mode::Evaluate);

    check(
      &format!("end to end after the fit, small, montage at degree {made}, F64"),
      &read(got),
      &want,
      F64,
    );
  }

  // The default config, built as a run builds it, cut to 64 channels and 70 samples (seven mixer heads still divide
  // the window): two readings of three slots, the first with an unfixated word and a slot past its end, the second
  // with no fixated word and a window cut short. The full size only scales the same products; the spatial mixer's
  // test runs it at 105 channels and 350 samples.
  let (channels, window) = (64, 70);
  let config = WindowedConfig {
    channels: 64,
    window: 70,
    ..WindowedConfig::default()
  };
  let montage = montage(channels, config.degree);
  let model = Model::build(
    &ModelConfig::Windowed(config.clone()),
    &montage,
    RATE_HZ,
    768,
    7,
    compute(),
  )
  .expect("the model builds")
  .valid();
  let Model::Windowed(windowed) = &model else {
    panic!("a windowed model");
  };
  let mut oracle = WindowedOracle::new(windowed, &config, &montage.xyz);
  let slots = [true, true, false, true, true, true];
  let fixated = [true, false, false, false, false, false];
  let recorded = [window, 0, 0, window, 40, window];
  let inputs = inputs([2, 3, channels, window], &slots, &fixated, &recorded, 56);
  let tables = super::common::tables(channels, 2);
  let want = oracle.encode(&inputs, Some(&tables));

  check(
    "end to end, default config cut down, F32",
    &encoded(&model, &inputs, &fit_op(&tables)),
    &want,
    F32,
  );
  closed_forms_hold(&config, 768, &inputs, oracle.count);
}

#[test]
fn the_windowed_closed_forms_equal_the_oracles_counter() {
  // The multiply-adds agree exactly (1,171,614 with kernel 5, 1,204,014 with kernel 4); the element operations agree
  // once the mean over time, which the oracle takes in a plain loop, is added.
  let device = device();
  let montage = montage(CHANNELS, 2);

  for config in [tiny(), WindowedConfig { kernel: 4, ..tiny() }] {
    let model = filled(&config, &montage, TEXT, 27, &device);
    let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);
    let inputs = small_batch();
    let _ = oracle.encode(&inputs, None);

    closed_forms_hold(&config, TEXT, &inputs, oracle.count);
  }

  // The word rule the counter ran under, from the flags alone.
  let inputs = small_batch();
  let mask = word_mask(&inputs.slots, &inputs.fixated, inputs.words);
  assert_eq!(mask.iter().filter(|flag| **flag).count(), 3 + 3 + 5);
}
