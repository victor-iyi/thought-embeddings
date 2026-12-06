//! The windowed model: its learned parameters equal their closed form on the built modules, the windowed layout
//! encodes to one vector per reading at the default sizes, another channel count or a rebase is refused with a clear
//! error, every tensor is named under the model's variant with the ids of its own paths, and the model round-trips
//! through `.bpk`. The `properties` module holds its stated rules against the model itself.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

#[path = "windowed/properties.rs"]
mod properties;

use burn::store::ModuleSnapshot;
use burn::tensor::{Device, Int, Tensor, TensorData};
use the_nn::batch::{FitOp, FitScale, FitTables};
use the_nn::config::{HeadConfig, ModelConfig, StackConfig, WindowedConfig};
use the_nn::cost::ClosedForm;
use the_nn::dropout::{MaskSource, Mode};
use the_nn::error::NnError;
use the_nn::init;
use the_nn::model::Model;
use the_nn::weights::{self, Format, LoadOptions, SaveOptions};
use the_nn::windowed::{WindowedBatch, WindowedEncoder, WindowedError};

use common::{RATE_HZ, compute, flags, ints, montage, read, uniform};

/// The small model's channels, window and text width.
const CHANNELS: usize = 6;
const WINDOW: usize = 21;
const TEXT_DIM: usize = 12;

/// The small batches' readings and word slots.
const ROWS: usize = 3;
const SLOTS: usize = 5;

/// A small windowed config: 6 channels, windows of 21 samples, every stage present.
fn tiny() -> WindowedConfig {
  WindowedConfig {
    channels: 6,
    window: 21,
    degree: 2,
    mixer_heads: 4,
    filters: 8,
    kernel: 5,
    conformer_heads: 4,
    conformer_layers: 2,
    words: StackConfig {
      width: 16,
      heads: 4,
      layers: 4,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 20 },
    dropout: 0.1,
    brain: None,
  }
}

/// A fit that leaves the samples as they are: one class, no shift, unit scale, every channel good.
fn identity_fit(channels: usize) -> FitOp {
  let tables = FitTables {
    shift: vec![0.0; channels],
    scale: FitScale::Diagonal(vec![1.0; channels]),
    good: vec![1; channels],
    class_group: vec![0],
    class_recording: vec![0],
    channels,
    clamp: None,
  };

  FitOp::new(&tables, compute()).expect("valid tables")
}

/// A batch in the windowed layout from samples `[B, L, C, T]` and its slot masks, on `device`.
fn batch(raw: &[f64], slots: &[bool], fixated: &[bool], [rows, words, channels, window]: [usize; 4]) -> WindowedBatch {
  let device = compute().device();
  let windows = rows * words;

  // `[B, L, C, T]` -> `[B * L, T, C]`.
  let mut samples = vec![0.0; raw.len()];
  for slot in 0..windows {
    for channel in 0..channels {
      for sample in 0..window {
        samples[(slot * window + sample) * channels + channel] = raw[(slot * channels + channel) * window + sample];
      }
    }
  }

  let seen: Vec<bool> = slots
    .iter()
    .zip(fixated)
    .map(|(slot, fixated)| *slot && *fixated)
    .collect();
  let valid: Vec<bool> = seen
    .iter()
    .flat_map(|seen| std::iter::repeat_n(*seen, window))
    .collect();
  let count = |n: usize| ints((0..i32::try_from(n).expect("few rows")).collect(), device);

  WindowedBatch {
    samples: Tensor::from_data(TensorData::new(samples, [windows, window, channels]), device),
    valid: flags(valid, [windows, window], device),
    class: Tensor::<1, Int>::zeros([windows], device),
    window_keys: count(windows),
    slots: flags(slots.to_vec(), [rows, words], device),
    fixated: flags(fixated.to_vec(), [rows, words], device),
    keys: count(rows),
    rows,
    words,
    update: 4,
    seed: 9,
    masks: MaskSource::Device,
  }
}

#[test]
fn a_small_windowed_model_has_its_closed_form_parameters_built() {
  let model =
    WindowedEncoder::new(&tiny(), &montage(CHANNELS, 2), TEXT_DIM, &Device::flex()).expect("the model builds");
  let config = tiny();
  let closed = config.with_text(TEXT_DIM as u64);

  // The closed form's value at these sizes.
  assert_eq!(closed.params(), 18_088);
  assert_eq!(model.learned_params() as u64, 18_088);
  assert_eq!(model.learned_params_by_part(), closed.params_by_part());
}

#[test]
fn the_windowed_layout_encodes_to_one_vector_per_reading_at_the_default_sizes() {
  let config = WindowedConfig::default();
  let (rows, words, channels, window) = (2, 3, 105, 350);
  let model = Model::build(
    &ModelConfig::Windowed(config),
    &montage(channels, 6),
    RATE_HZ,
    768,
    5,
    compute(),
  )
  .expect("the model builds");
  let Model::Windowed(windowed) = &model else {
    panic!("a windowed config builds the windowed model");
  };

  // The second reading has two words, the first of them not fixated: a zero window, as is the slot past its end.
  let slots = [true, true, true, true, true, false];
  let fixated = [true, true, true, false, true, false];
  let raw: Vec<f64> = (0..rows * words * channels * window)
    .map(|at| {
      let slot = at / (channels * window);

      if slots[slot] && fixated[slot] {
        f64::from(u32::try_from(at % 97).expect("small")) / 97.0 - 0.5
      } else {
        0.0
      }
    })
    .collect();
  let batch = batch(&raw, &slots, &fixated, [rows, words, channels, window]);

  windowed.check(&batch).expect("the batch is in the windowed layout");

  let train = read(model.encode(&batch, &identity_fit(channels), Mode::Train));
  let evaluate = read(model.encode(&batch, &identity_fit(channels), Mode::Evaluate));

  assert_eq!(evaluate.len(), rows * 768, "[B, d_e]");
  assert!(evaluate.iter().chain(&train).all(|value| value.is_finite()));
  assert_ne!(train, evaluate, "dropout acts when training");
  assert_eq!(windowed.learned_params(), 4_351_680);
}

/// The message of an error that must be a [`WindowedError`].
fn windowed_error<T>(result: Result<T, NnError>) -> String {
  match result {
    Err(NnError::Windowed(error)) => error.to_string(),
    Err(other) => panic!("another error: {other}"),
    Ok(_) => panic!("accepted"),
  }
}

#[test]
fn another_channel_count_or_a_rebase_is_refused_with_a_clear_error() {
  // A montage or a batch of another channel count.
  let message = windowed_error(WindowedEncoder::new(&tiny(), &montage(7, 2), TEXT_DIM, &Device::flex()));
  assert!(message.contains("the montage has 7"), "{message}");

  let model =
    WindowedEncoder::build(&tiny(), &montage(CHANNELS, 2), TEXT_DIM, 1, compute().device()).expect("the model builds");
  let wide = batch(
    &vec![0.0; ROWS * SLOTS * 7 * WINDOW],
    &[true; ROWS * SLOTS],
    &[true; ROWS * SLOTS],
    [ROWS, SLOTS, 7, WINDOW],
  );
  let message = windowed_error(model.check(&wide));
  assert!(message.contains("the batch has 7"), "{message}");

  let model = Model::Windowed(model);
  assert!(matches!(
    model.rebase(&montage(CHANNELS, 2), RATE_HZ),
    Err(NnError::Windowed(WindowedError::Rebase))
  ));
}

/// The variant prefixes every tensor name of a built windowed model, and the parameter ids stay those of the inner
/// module's own paths.
#[test]
fn the_windowed_models_tensors_are_named_under_its_variant_and_keep_their_ids() {
  let seed = 4;
  let model = Model::build(
    &ModelConfig::Windowed(tiny()),
    &montage(CHANNELS, 2),
    RATE_HZ,
    TEXT_DIM,
    seed,
    compute(),
  )
  .expect("the model builds");
  let inner = WindowedEncoder::build(&tiny(), &montage(CHANNELS, 2), TEXT_DIM, seed, compute().device())
    .expect("the model builds");

  let tensors = model.collect(None, None, false);
  let own = inner.collect(None, None, false);

  assert!(!own.is_empty());
  assert_eq!(tensors.len(), own.len());

  for (tensor, own) in tensors.iter().zip(&own) {
    let path = &own.name;

    assert_eq!(tensor.name, format!("Windowed.{path}"));
    assert_eq!(tensor.param_id, own.param_id, "{path}");
    assert_eq!(tensor.param_id, Some(init::param_id(path).val()), "{path}");
  }
}

#[test]
fn the_windowed_model_round_trips_through_bpk() {
  let montage = montage(CHANNELS, 2);
  let config = ModelConfig::Windowed(tiny());
  let build = |seed| Model::build(&config, &montage, RATE_HZ, TEXT_DIM, seed, compute()).expect("the model builds");
  let model = build(2);
  let folder = tempfile::tempdir().expect("a temporary folder");
  let path = folder.path().join("windowed.bpk");

  weights::save(&model, None, &path, Format::Bpk, &SaveOptions::default()).expect("the model saves");

  let (loaded, report) = weights::load(build(3), &path, &LoadOptions::default(), compute()).expect("the file loads");

  // Each reading's second slot holds a word that was not fixated, and the last reading's sentence ends after it:
  // both are zero windows.
  let slots: Vec<bool> = (0..ROWS * SLOTS).map(|slot| slot < (ROWS - 1) * SLOTS + 2).collect();
  let fixated: Vec<bool> = (0..ROWS * SLOTS).map(|slot| slot % SLOTS != 1).collect();
  let samples = uniform(11, 0, ROWS * SLOTS * CHANNELS * WINDOW, 1.0);
  let raw: Vec<f64> = samples
    .iter()
    .enumerate()
    .map(|(at, value)| {
      let slot = at / (CHANNELS * WINDOW);

      if slots[slot] && fixated[slot] { *value } else { 0.0 }
    })
    .collect();
  let batch = batch(&raw, &slots, &fixated, [ROWS, SLOTS, CHANNELS, WINDOW]);
  let fit = identity_fit(CHANNELS);

  assert!(report.missing.is_empty() && report.unused.is_empty(), "{report:?}");
  assert_eq!(
    weights::digest(&loaded).expect("a digest"),
    weights::digest(&model).expect("a digest")
  );
  assert_eq!(
    read(loaded.encode(&batch, &fit, Mode::Evaluate)),
    read(model.encode(&batch, &fit, Mode::Evaluate)),
    "the same vectors, bit for bit"
  );
}
