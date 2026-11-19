//! The legacy arm: a `zte` checkpoint with fused attention projections loads with nothing missing and reproduces the
//! Python model's sentence vectors; the fixed layout encodes at the flagship's sizes; another channel count or
//! architecture is refused; and the arm round-trips through `.bpk`.
//!
//! The fixtures in `tests/fixtures/legacy` were written by `zte`'s own modules on torch 2.15.0: a tiny `ZTEModel` with
//! the raw conformer, the spherical-harmonic mixer, the rotary word stack and the attention pool (6 channels, windows
//! of 21 samples, word width 16, every head count asked as 4), plain and with `torch.compile`'s key prefix, and its
//! outputs in `zte_tiny_io.safetensors`.

#[path = "reference/support.rs"]
mod support;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use burn::store::{ModuleSnapshot, ModuleStore, SafetensorsStore, bridge};
use burn::tensor::{Device, Int, Tensor, TensorData};
use the_nn::batch::{FitOp, FitScale, FitTables};
use the_nn::config::{HeadConfig, LegacyConfig, ModelConfig, StackConfig};
use the_nn::cost::ClosedForm;
use the_nn::dropout::{MaskSource, Mode};
use the_nn::error::NnError;
use the_nn::harmonics::MontageBasis;
use the_nn::legacy::{LegacyBatch, LegacyEncoder, LegacyError, UNUSED_BUFFERS, import_zte};
use the_nn::model::Model;
use the_nn::weights::{self, Format, LoadOptions, SaveOptions};

use support::{RATE_HZ, compute, flags, ints, montage, names, params, read};

/// The fixture model's channels, window and text width.
const CHANNELS: usize = 6;
const WINDOW: usize = 21;
const TEXT_DIM: usize = 12;

/// The fixture model's readings and word slots.
const ROWS: usize = 3;
const SLOTS: usize = 5;

/// A fixture file.
fn fixture(name: &str) -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/legacy")
    .join(name)
}

/// The fixture model's sizes, as `zte` built them from its config.
fn tiny() -> LegacyConfig {
  LegacyConfig {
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
  }
}

/// The reference tensors `zte` wrote, as f64 by name, with their shapes.
fn reference() -> HashMap<String, (Vec<usize>, Vec<f64>)> {
  let mut store = SafetensorsStore::from_file(fixture("zte_tiny_io.safetensors"));

  store
    .get_all_tensors()
    .expect("the reference reads")
    .values()
    .map(|tensor| {
      let shape = tensor.shape.to_vec();
      let data = bridge::to_data(tensor).expect("readable");
      let values = data.convert::<f64>().try_to_vec::<f64>().expect("numeric data");

      (tensor.name.clone(), (shape, values))
    })
    .collect()
}

/// The fixture's montage: the placeholder positions `zte` placed its 6 channels at.
fn fixture_montage(reference: &HashMap<String, (Vec<usize>, Vec<f64>)>) -> MontageBasis {
  let (_, values) = &reference["positions"];
  let xyz: Vec<[f64; 3]> = values.as_chunks::<3>().0.to_vec();

  MontageBasis::from_positions(&names(CHANNELS), &xyz, 2).expect("a valid montage")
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
  };

  FitOp::new(&tables, compute()).expect("valid tables")
}

/// A batch in the arm's layout from Python's `raw` `[B, L, C, T]` and its slot masks, on `device`.
fn batch(raw: &[f64], slots: &[bool], fixated: &[bool], [rows, words, channels, window]: [usize; 4]) -> LegacyBatch {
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

  LegacyBatch {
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

/// The fixture's batch, as `zte` encoded it.
fn fixture_batch(reference: &HashMap<String, (Vec<usize>, Vec<f64>)>) -> LegacyBatch {
  let flag = |name: &str| {
    reference[name]
      .1
      .iter()
      .map(|value| *value != 0.0)
      .collect::<Vec<bool>>()
  };

  batch(
    &reference["raw"].1,
    &flag("pad_mask"),
    &flag("presence"),
    [ROWS, SLOTS, CHANNELS, WINDOW],
  )
}

/// The largest absolute difference.
fn largest(got: &[f64], want: &[f64]) -> f64 {
  assert_eq!(got.len(), want.len(), "lengths");

  got.iter().zip(want).fold(0.0, |error, (a, b)| error.max((a - b).abs()))
}

/// The fixture model imported from `name`.
fn imported(name: &str) -> (LegacyEncoder, weights::LoadReport) {
  let reference = reference();
  let arm = LegacyEncoder::build(&tiny(), &fixture_montage(&reference), TEXT_DIM, 1, compute().device())
    .expect("the arm builds");

  import_zte(arm, &fixture(name), compute()).expect("the checkpoint loads")
}

#[test]
fn the_fixture_arm_has_the_parameters_zte_counted_built_and_in_closed_form() {
  let arm = LegacyEncoder::new(&tiny(), &montage(CHANNELS, 2), TEXT_DIM, &Device::flex()).expect("the arm builds");
  let config = tiny();
  let closed = config.with_text(TEXT_DIM as u64);

  // `sum(p.numel() for p in model.parameters())` of the fixture model, as `zte` printed it.
  assert_eq!(closed.params(), 18_088);
  assert_eq!(arm.learned_params() as u64, 18_088);
  assert_eq!(arm.learned_params_by_part(), closed.params_by_part());
  assert_eq!(
    arm.placeholder_montage(),
    None,
    "no checkpoint said anything of this montage"
  );
}

#[test]
fn a_zte_checkpoint_with_fused_projections_loads_with_nothing_missing() {
  for name in ["zte_tiny.pt", "zte_tiny_compiled.pt"] {
    let (arm, report) = imported(name);
    let mut unused = report.unused.clone();
    unused.sort();
    let mut allowed = UNUSED_BUFFERS.map(str::to_owned).to_vec();
    allowed.sort();

    assert!(report.missing.is_empty(), "{name}: {:?}", report.missing);
    assert_eq!(
      unused, allowed,
      "{name}: only the buffers the arm derives are left over"
    );
    assert_eq!(
      report.applied.len(),
      arm.collect(None, None, false).len(),
      "{name}: every tensor of the arm took a value"
    );
    assert!(
      !arm.harmonics().is_require_grad(),
      "{name}: the harmonics are not trained"
    );
    assert_eq!(
      arm.placeholder_montage(),
      Some(true),
      "{name}: the fixture's positions are zte's placeholder cap, and the import says so"
    );
  }
}

#[test]
fn the_split_projections_equal_the_fused_ones_of_pytorch() {
  let reference = reference();
  let (arm, _) = imported("zte_tiny.pt");
  let weights = params(&arm);

  for (part, attention) in [
    ("mixer", "frontend.spatial_mixer.attn"),
    ("conformer", "frontend.transformer.layers.0.self_attn"),
    ("words", "context_encoder.layers.0.attn"),
  ] {
    let (shape, x) = &reference[&format!("{part}.x")];
    let [rows, width] = [shape[0], shape[1]];

    for projection in ["q", "k", "v"] {
      // Burn holds a map as `[in, out]`: `y = x W + b`, computed in f64 from the f32 weights.
      let weight = &weights[&format!("{attention}.{projection}.weight")];
      let bias = &weights[&format!("{attention}.{projection}.bias")];
      let got: Vec<f64> = (0..rows * width)
        .map(|at| {
          let (row, out) = (at / width, at % width);

          bias[out]
            + (0..width)
              .map(|input| x[row * width + input] * weight[input * width + out])
              .sum::<f64>()
        })
        .collect();
      let error = largest(&got, &reference[&format!("{part}.{projection}")].1);

      eprintln!("{part}.{projection}: largest difference {error:e}");

      // PyTorch's f32 product against f64 here: 5.0e-7 was the largest difference seen.
      assert!(error < 1e-6, "{part}.{projection}: {error:e}");
    }
  }
}

#[test]
fn the_imported_arm_reproduces_the_python_sentence_vectors() {
  let reference = reference();
  let (arm, _) = imported("zte_tiny.pt");
  let batch = fixture_batch(&reference);

  arm.check(&batch).expect("the fixture batch is in the arm's layout");

  let got = read(arm.encode(&batch, &identity_fit(CHANNELS), Mode::Evaluate));
  let (shape, want) = &reference["embeddings"];
  let error = largest(&got, want);
  let peak = want.iter().fold(0.0_f64, |peak, value| peak.max(value.abs()));

  eprintln!("sentence vectors: largest difference {error:e}, values up to {peak}");
  assert_eq!(shape, &[ROWS, TEXT_DIM]);
  // Both in f32, the same graph in another order of operations: 2.4e-7 was the largest difference seen, against
  // values up to 1.3.
  assert!(
    error < 1e-6,
    "the largest difference is {error:e} against values up to {peak}"
  );
}

#[test]
fn the_fixed_layout_encodes_to_one_vector_per_reading_at_the_flagships_sizes() {
  let config = LegacyConfig::default();
  let (rows, words, channels, window) = (2, 3, 105, 350);
  let model = Model::build(
    &ModelConfig::Legacy(config),
    &montage(channels, 6),
    RATE_HZ,
    768,
    5,
    compute(),
  )
  .expect("the arm builds");
  let Model::Legacy(arm) = &model else {
    panic!("a legacy config builds the legacy arm");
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

  arm.check(&batch).expect("the batch is in the arm's layout");

  let train = read(model.encode(&batch, &identity_fit(channels), Mode::Train));
  let evaluate = read(model.encode(&batch, &identity_fit(channels), Mode::Evaluate));

  assert_eq!(evaluate.len(), rows * 768, "[B, d_e]");
  assert!(evaluate.iter().chain(&train).all(|value| value.is_finite()));
  assert_ne!(train, evaluate, "dropout acts when training");
  assert_eq!(arm.learned_params(), 4_351_680);
}

/// The message of an error that must be a [`LegacyError`].
fn legacy_error<T>(result: Result<T, NnError>) -> String {
  match result {
    Err(NnError::Legacy(error)) => error.to_string(),
    Err(other) => panic!("another error: {other}"),
    Ok(_) => panic!("accepted"),
  }
}

#[test]
fn another_channel_count_or_architecture_is_refused_with_a_clear_error() {
  let reference = reference();
  let five = LegacyConfig { channels: 5, ..tiny() };
  let arm = LegacyEncoder::build(&five, &montage(5, 2), TEXT_DIM, 1, compute().device()).expect("the arm builds");
  let message = legacy_error(import_zte(arm, &fixture("zte_tiny.pt"), compute()));

  assert!(
    message.contains("tied to 5 channels") && message.contains("checkpoint has 6"),
    "{message}"
  );

  // Two heads where the checkpoint's conformer has four.
  let two = LegacyConfig {
    conformer_heads: 2,
    ..tiny()
  };
  let arm =
    LegacyEncoder::build(&two, &fixture_montage(&reference), TEXT_DIM, 1, compute().device()).expect("the arm builds");
  let message = legacy_error(import_zte(arm, &fixture("zte_tiny.pt"), compute()));

  assert!(
    message.contains("n_heads (the conformer's)") && message.contains("is 4"),
    "{message}"
  );

  // A montage or a batch of another channel count.
  let message = legacy_error(LegacyEncoder::new(&tiny(), &montage(7, 2), TEXT_DIM, &Device::flex()));
  assert!(message.contains("the montage has 7"), "{message}");

  let (arm, _) = imported("zte_tiny.pt");
  let wide = batch(
    &vec![0.0; ROWS * SLOTS * 7 * WINDOW],
    &[true; ROWS * SLOTS],
    &[true; ROWS * SLOTS],
    [ROWS, SLOTS, 7, WINDOW],
  );
  let message = legacy_error(arm.check(&wide));
  assert!(message.contains("the batch has 7"), "{message}");

  let model = Model::Legacy(arm);
  assert!(matches!(
    model.rebase(&montage(CHANNELS, 2), RATE_HZ),
    Err(NnError::Legacy(LegacyError::Rebase))
  ));
}

#[test]
fn the_legacy_model_round_trips_through_bpk() {
  let reference = reference();
  let montage = fixture_montage(&reference);
  let config = ModelConfig::Legacy(tiny());
  let build = |seed| Model::build(&config, &montage, RATE_HZ, TEXT_DIM, seed, compute()).expect("the arm builds");
  let model = build(2);
  let folder = tempfile::tempdir().expect("a temporary folder");
  let path = folder.path().join("legacy.bpk");

  weights::save(&model, None, &path, Format::Bpk, &SaveOptions::default()).expect("the model saves");

  let (loaded, report) = weights::load(build(3), &path, &LoadOptions::default(), compute()).expect("the file loads");
  let batch = fixture_batch(&reference);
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
