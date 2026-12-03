//! Parameter counts and multiply-adds against their closed forms: the built modules' parameters for a grid of
//! configs, 3,855,145 at the defaults, the oracle's counters exactly, and the worked rows of a median, a 99th
//! percentile and a longest window and reading; and the windowed model's 4,351,680 and its worked rows.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

use burn::module::Module;
use burn::store::ModuleSnapshot;
use burn::tensor::Device;
use the_kernels::oracle::Counter;
use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig, WindowedConfig};
use the_nn::cost::{ClosedForm, Cost, CostShape};
use the_nn::encoder::Encoder;
use the_nn::init;
use the_nn::model::Model;
use the_nn::windowed::{WindowedEncoder, WindowedParams};

use common::{Oracle, RATE_HZ, SEED, TEXT_DIM, basis, compute, encoder, montage, real, uniform};

/// The default encoder's parameters at a text width of 768.
const DEFAULT_PARAMS: u64 = 3_855_145;

/// The windowed model at its defaults and a text width of 768, part by part.
const WINDOWED_PARAMS: WindowedParams = WindowedParams {
  mixer: 509_607,
  conformer: 156_696,
  brain: 0,
  words: 3_159_552,
  pool: 257,
  head: 525_568,
};

/// An unfilled encoder of `config` over `channels` channels into `text_dim`.
fn built(config: &EncoderConfig, channels: usize, text_dim: usize) -> Encoder {
  Encoder::new(
    config,
    &montage(channels, config.degree),
    RATE_HZ,
    text_dim,
    &Device::flex(),
  )
  .expect("a valid encoder")
}

/// A stack of `width`, `heads` and `layers`, with or without the stem's kernel and stride.
fn stack(width: u32, heads: u32, layers: u32, stem: Option<(u32, u32)>) -> StackConfig {
  StackConfig {
    width,
    heads,
    layers,
    kernel: stem.map(|(kernel, _)| kernel),
    stride: stem.map(|(_, stride)| stride),
  }
}

/// A grid of configs that moves every size the closed forms read, each with a text width.
fn grid() -> Vec<(EncoderConfig, usize)> {
  let mut configs = vec![(EncoderConfig::default(), 768)];

  for (index, degree) in [0, 2, 6].into_iter().enumerate() {
    for (filters, text_dim) in [(1, 5), (5, 768), (32, 33)] {
      let index = u32::try_from(index).expect("a small index");

      configs.push((
        EncoderConfig {
          degree,
          filters,
          temporal: stack(
            8 + 4 * index,
            2 + index,
            1 + index % 2,
            Some((7 + 6 * index, 2 + index)),
          ),
          words: stack(16 * (index + 1), 4, 1 + index, None),
          head: HeadConfig::Plain {
            hidden: 3 + 7 * filters,
          },
          ..EncoderConfig::default()
        },
        text_dim,
      ));
    }
  }

  configs
}

#[test]
fn the_default_encoder_has_3_855_145_parameters_built_and_in_closed_form() {
  let config = EncoderConfig::default();
  let shapes = config.parameter_shapes(TEXT_DIM);

  for channels in [28, 64, 105] {
    let encoder = built(&config, channels, TEXT_DIM);

    assert_eq!(encoder.num_params() as u64, DEFAULT_PARAMS, "{channels} channels");
    assert_eq!(
      init::shapes(&encoder).expect("float parameters"),
      shapes,
      "the paths the digest is made from"
    );
  }

  assert_eq!(config.with_text(768).params(), DEFAULT_PARAMS);
  assert_eq!(
    shapes.iter().map(|param| param.len() as u64).sum::<u64>(),
    DEFAULT_PARAMS
  );
}

#[test]
fn closed_form_params_equal_the_built_modules_for_a_grid_of_configs() {
  for (config, text_dim) in grid() {
    let encoder = built(&config, 9, text_dim);
    let closed = config.with_text(text_dim as u64).params_by_module();
    let modules = [
      ("projection", encoder.projection.num_params(), closed.projection),
      ("stem", encoder.stem.num_params(), closed.stem),
      ("temporal", encoder.temporal.num_params(), closed.temporal),
      ("word_pool", encoder.word_pool.num_params(), closed.word_pool),
      ("words", encoder.words.num_params(), closed.words),
      (
        "sentence_pool",
        encoder.sentence_pool.num_params(),
        closed.sentence_pool,
      ),
      ("head", encoder.head.num_params(), closed.head),
    ];

    for (name, built, closed) in modules {
      assert_eq!(built as u64, closed, "{name} of {config:?}");
    }

    assert_eq!(
      encoder.num_params() as u64,
      config.with_text(text_dim as u64).params(),
      "{config:?}"
    );
  }
}

#[test]
fn a_built_model_names_its_parameters_under_its_variant_with_the_encoders_ids() {
  let config = EncoderConfig::default();
  let model = Model::build(
    &ModelConfig::Encoder(config.clone()),
    &montage(105, config.degree),
    RATE_HZ,
    TEXT_DIM,
    1,
    compute(),
  )
  .expect("the model builds");
  let shapes = config.parameter_shapes(TEXT_DIM);
  let tensors = model.collect(None, None, false);

  assert_eq!(model.num_params() as u64, DEFAULT_PARAMS);
  assert_eq!(tensors.len(), shapes.len());

  // The enum's derive puts the variant's name before every path; the ids stay those of the encoder's own paths, so
  // the initial weights and their digest are the encoder's.
  for (tensor, shape) in tensors.iter().zip(&shapes) {
    assert_eq!(tensor.name, format!("Encoder.{}", shape.path));
    assert_eq!(
      tensor.param_id,
      Some(init::param_id(&shape.path).val()),
      "{}",
      shape.path
    );
  }
}

/// The oracle's counter for one window of `samples` samples over `channels` channels, at exact length: the
/// projection over the samples alone, then the stem's padding, the stem, the stack, the pool and the map.
fn oracle_window(oracle: &mut Oracle, filters: &[f64], channels: usize, samples: usize) -> Counter {
  let config = oracle.config.clone();
  let stride = config.temporal.stride.expect("a stride") as usize;
  let kernel = config.temporal.kernel.expect("a kernel") as usize;
  let width = config.filters as usize;
  let tokens = samples.div_ceil(stride);
  let lead = (kernel - stride) / 2;
  let before = oracle.count;

  let projected = oracle.project(&uniform(SEED, 51, samples * channels, 1.0), filters, channels, 1.0);
  let mut padded = vec![0.0; lead * width];
  padded.extend(projected);
  padded.resize((stride * tokens + kernel - stride) * width, 0.0);

  let x = oracle.stem(&padded);
  let valid = vec![true; tokens];
  let positions: Vec<f64> = (0..tokens).map(real).collect();
  let shape = [config.temporal.heads as usize, config.temporal.layers as usize];
  let x = oracle.stack("temporal", &x, shape, &positions, &valid);
  let pooled = oracle.pool("word_pool.pool", &x, &valid);
  let _ = oracle.linear("word_pool.map", &pooled, 1);

  difference(oracle.count, before)
}

/// The oracle's counter for one reading of `words` words.
fn oracle_reading(oracle: &mut Oracle, words: usize) -> Counter {
  let width = oracle.config.words.width as usize;
  let before = oracle.count;
  let _ = oracle.reading(&uniform(SEED, 52, words * width, 1.0), &vec![true; words]);

  difference(oracle.count, before)
}

/// `after - before`, field by field.
fn difference(after: Counter, before: Counter) -> Counter {
  Counter {
    macs: after.macs - before.macs,
    elementwise: after.elementwise - before.elementwise,
  }
}

#[test]
fn closed_form_multiply_adds_equal_the_oracle_counters_exactly() {
  let device = Device::flex();

  for (config, _) in grid().into_iter().take(5) {
    let channels = 7;
    let encoder = encoder(&config, channels, 3, &device);
    let mut oracle = Oracle::new(&encoder, &config);
    let closed = config.with_text(TEXT_DIM as u64);
    let window_samples: [u32; 5] = [1, 4, 9, 30, 121];
    let words_per_reading: [u32; 3] = [1, 3, 11];

    let before = oracle.count;
    let filters = oracle.filters(&basis(&montage(channels, config.degree)), channels);
    let mut total = difference(oracle.count, before);

    assert_eq!(total.macs, closed.filters(channels as u64), "the filters of {config:?}");

    for samples in window_samples {
      let counter = oracle_window(&mut oracle, &filters, channels, samples as usize);
      let window = closed.window(channels as u64, u64::from(samples));

      assert_eq!(
        counter.macs,
        window.macs(),
        "multiply-adds of a window of {samples} samples, {config:?}"
      );
      assert_eq!(
        counter.elementwise, window.elementwise,
        "element operations, {samples} samples, {config:?}"
      );
      total += counter;
    }

    for words in words_per_reading {
      let counter = oracle_reading(&mut oracle, words as usize);
      let reading = closed.reading(u64::from(words));

      assert_eq!(
        counter.macs,
        reading.macs(),
        "multiply-adds of a reading of {words} words, {config:?}"
      );
      assert_eq!(
        counter.elementwise, reading.elementwise,
        "element operations, {words} words, {config:?}"
      );
      total += counter;
    }

    let shape = CostShape {
      channels: 7,
      window_samples: &window_samples,
      words_per_reading: &words_per_reading,
    };
    let cost = closed.forward(&shape);

    assert_eq!(
      (cost.macs, cost.elementwise),
      (total.macs, total.elementwise),
      "a batch, {config:?}"
    );
    assert_eq!(cost.params, encoder.num_params() as u64);
  }
}

#[test]
fn the_worked_rows_hold_in_closed_form() {
  let config = EncoderConfig::default();
  let closed = config.with_text(768);
  let cost = |window_samples: &[u32], words_per_reading: &[u32]| {
    closed.forward(&CostShape {
      channels: 105,
      window_samples,
      words_per_reading,
    })
  };
  let empty = cost(&[], &[]);

  // The step's filters, C H K, made once whatever the batch.
  assert_eq!(empty.macs, 105 * 49 * 32);

  // Window T: tokens, projection, stem, blocks linear, blocks quadratic, pool, total.
  for [samples, tokens, projection, stem, linear, quadratic, pool, total] in [
    [121, 31, 406_560, 1_587_200, 3_047_424, 246_016, 18_368, 5_305_568],
    [318, 80, 1_068_480, 4_096_000, 7_864_320, 1_638_400, 21_504, 14_688_704],
    [
      770, 193, 2_587_200, 9_881_600, 18_972_672, 9_535_744, 28_736, 41_005_952,
    ],
  ] {
    let window = closed.window(105, samples);

    assert_eq!(
      [
        window.tokens,
        window.projection,
        window.stem,
        window.linear,
        window.quadratic,
        window.pool
      ],
      [tokens, projection, stem, linear, quadratic, pool],
      "a window of {samples} samples"
    );
    assert_eq!(window.macs(), total);

    let samples = u32::try_from(samples).expect("a short window");
    assert_eq!(cost(&[samples], &[]).macs - empty.macs, total);
  }

  // Reading L: blocks linear, blocks quadratic, pool and head, total.
  for [words, linear, quadratic, pool_and_head, total] in [
    [11, 34_603_008, 247_808, 527_104, 35_377_920],
    [28, 88_080_384, 1_605_632, 531_456, 90_217_472],
    [37, 116_391_936, 2_803_712, 533_760, 119_729_408],
  ] {
    let reading = closed.reading(words);

    assert_eq!(
      [reading.linear, reading.quadratic, reading.pool_and_head],
      [linear, quadratic, pool_and_head],
      "a reading of {words} words"
    );
    assert_eq!(reading.macs(), total);

    let words = u32::try_from(words).expect("a short reading");
    assert_eq!(cost(&[], &[words]).macs - empty.macs, total);
  }

  assert_eq!(empty.params, DEFAULT_PARAMS);
  assert_eq!(cost(&[121], &[11]).train(), 3 * cost(&[121], &[11]).macs);
  assert_eq!(
    Cost::default() + cost(&[121], &[]),
    cost(&[121], &[]),
    "costs add field by field"
  );
}

#[test]
fn the_windowed_model_has_4_351_680_parameters_built_and_in_closed_form() {
  let config = WindowedConfig::default();
  let closed = config.with_text(768);
  let model =
    WindowedEncoder::new(&config, &montage(105, config.degree), 768, &Device::flex()).expect("the model builds");

  assert_eq!(closed.params_by_part(), WINDOWED_PARAMS);
  assert_eq!(closed.params(), 4_351_680);
  assert_eq!(WINDOWED_PARAMS.total(), 4_351_680);
  assert_eq!(model.learned_params_by_part(), WINDOWED_PARAMS);
  assert_eq!(model.learned_params() as u64, 4_351_680);

  // The harmonics ride along with the weights but are not learned: 105 channels by 49 columns.
  assert_eq!(model.num_params() as u64, 4_351_680 + 105 * 49);
}

#[test]
fn the_windowed_models_worked_rows_hold_in_closed_form() {
  let config = WindowedConfig::default();
  let closed = config.with_text(768);
  let cost = |window_samples: &[u32], words_per_reading: &[u32]| {
    closed.forward(&CostShape {
      channels: 105,
      window_samples,
      words_per_reading,
    })
  };
  let empty = cost(&[], &[]);

  // The electrodes' code, made once whatever the batch: C H T = 105 x 49 x 350.
  assert_eq!(empty.macs, 1_800_750);

  // One window, layer by layer: the mixer's maps 4 C T^2 and its scores and their use 2 C^2 T; the temporal
  // convolution T F C k; the pointwise one T F^2; two post-norm layers of 4 T F^2 + 2 T F (4 F) + 2 T^2 F each;
  // the map F d_w. Its length on record does not matter: the model reads every window at 350 samples.
  let window = 59_167_500 + 36_750_000 + 560_000 + 2 * 16_520_000 + 10_240;
  assert_eq!(window, 129_527_740);
  assert_eq!(closed.window(105).macs, window);

  for samples in [1, 121, 770] {
    assert_eq!(
      cost(&[samples], &[]).macs - empty.macs,
      window,
      "a window of {samples} samples"
    );
  }

  // One reading of L words: four word layers of 4 L d^2 + 2 L d (4 d) + 2 L^2 d each, the pool L d, the head
  // d p + p d_e, with d = 256, p = 512 and d_e = 768. The word stack and head are the encoder's, so are its totals.
  for [words, layers, pool, head, total] in [
    [11, 34_850_816, 2_816, 524_288, 35_377_920],
    [28, 89_686_016, 7_168, 524_288, 90_217_472],
    [37, 119_195_648, 9_472, 524_288, 119_729_408],
  ] {
    assert_eq!(layers + pool + head, total);
    assert_eq!(closed.reading(words).macs, total, "a reading of {words} words");

    let words = u32::try_from(words).expect("a short reading");
    assert_eq!(cost(&[], &[words]).macs - empty.macs, total);
  }

  assert_eq!(empty.params, 4_351_680);
}
