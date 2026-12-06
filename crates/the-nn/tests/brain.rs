//! The brain module (the windowed model with the brain front end): its learned parameters equal their closed form at
//! the default and at small sizes, it decodes one vector per word and a reading's vector is its first counted word's,
//! its subject layer starts as the identity and reads a window's slot from its class, turning context off removes the
//! word stack and makes each word's vector its own, and its 2D positions fill the unit square.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

use burn::module::Param;
use burn::tensor::{Device, Tensor, TensorData};
use the_nn::batch::{FitOp, FitScale, FitTables};
use the_nn::config::{BrainConfig, BrainModuleConfig, HeadConfig, StackConfig, WindowedConfig};
use the_nn::cost::ClosedForm;
use the_nn::dropout::{MaskSource, Mode};
use the_nn::windowed::{WindowedBatch, WindowedEncoder, brain_params, positions_2d};

use common::{compute, flags, ints, montage, positions, read};

/// The small model's channels, window and text width.
const CHANNELS: usize = 6;
const WINDOW: usize = 16;
const TEXT_DIM: usize = 12;

/// A small brain module: every stage present, at widths a test runs in milliseconds.
fn tiny(brain: BrainConfig) -> WindowedConfig {
  BrainModuleConfig {
    channels: u32::try_from(CHANNELS).expect("few channels"),
    window: u32::try_from(WINDOW).expect("a short window"),
    brain,
    words: StackConfig {
      width: 8,
      heads: 2,
      layers: 1,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 6 },
    dropout: 0.1,
  }
  .windowed()
}

/// A small front end: 4 virtual channels, 2 frequencies, 3 known subjects, 2 blocks of width 5.
fn small() -> BrainConfig {
  BrainConfig {
    virtual_channels: 4,
    fourier: 2,
    subjects: 3,
    blocks: 2,
    width: 5,
    ..BrainConfig::default()
  }
}

/// A fit that leaves the samples as they are: `classes` classes, no shift, unit scale, every channel good.
fn identity_fit(classes: usize) -> FitOp {
  let tables = FitTables {
    shift: vec![0.0; CHANNELS],
    scale: FitScale::Diagonal(vec![1.0; CHANNELS]),
    good: vec![1; CHANNELS],
    class_group: vec![0; classes],
    class_recording: vec![0; classes],
    channels: CHANNELS,
    clamp: None,
  };

  FitOp::new(&tables, compute()).expect("valid tables")
}

/// A batch of `rows` readings of `words` slots, every slot fixated where `fixated` says, windows of class `class`.
fn batch(rows: usize, words: usize, fixated: &[bool], class: &[i32]) -> WindowedBatch {
  let device = compute().device();
  let windows = rows * words;
  let samples: Vec<f64> = (0..windows * WINDOW * CHANNELS)
    .map(|at| {
      let slot = at / (WINDOW * CHANNELS);

      if fixated[slot] {
        f64::from(u32::try_from(at % 89).expect("small")) / 89.0 - 0.5
      } else {
        0.0
      }
    })
    .collect();
  let valid: Vec<bool> = fixated
    .iter()
    .flat_map(|seen| std::iter::repeat_n(*seen, WINDOW))
    .collect();
  let count = |n: usize| ints((0..i32::try_from(n).expect("few rows")).collect(), device);

  WindowedBatch {
    samples: Tensor::from_data(TensorData::new(samples, [windows, WINDOW, CHANNELS]), device),
    valid: flags(valid, [windows, WINDOW], device),
    class: ints(class.to_vec(), device),
    window_keys: count(windows),
    slots: flags(vec![true; windows], [rows, words], device),
    fixated: flags(fixated.to_vec(), [rows, words], device),
    keys: count(rows),
    rows,
    words,
    update: 3,
    seed: 11,
    masks: MaskSource::Device,
  }
}

/// The model `config` builds over the small montage, initial weights under seed 5.
fn model(config: &WindowedConfig) -> WindowedEncoder {
  WindowedEncoder::build(config, &montage(CHANNELS, 2), TEXT_DIM, 5, compute().device()).expect("the model builds")
}

#[test]
fn the_brain_module_has_its_closed_form_parameters_built_at_the_default_and_small_sizes() {
  let default = BrainModuleConfig::default().windowed();
  let built = WindowedEncoder::new(&default, &montage(105, 2), 768, &Device::flex()).expect("the default builds");
  let closed = default.with_text(768);

  assert_eq!(built.learned_params() as u64, closed.params());
  assert_eq!(built.learned_params_by_part(), closed.params_by_part());
  // The default's count, printed by this closed form: what a recipe of the default brain module trains.
  assert_eq!(closed.params(), 22_358_903);

  for brain in [
    small(),
    BrainConfig {
      context: false,
      subject_layer: false,
      ..small()
    },
  ] {
    let config = tiny(brain);
    let built = WindowedEncoder::new(&config, &montage(CHANNELS, 2), TEXT_DIM, &Device::flex()).expect("builds");

    assert_eq!(
      built.learned_params() as u64,
      config.with_text(TEXT_DIM as u64).params()
    );
    assert_eq!(built.learned_params_by_part().brain, brain_params(&brain, 8));
  }
}

#[test]
fn a_reading_s_vector_is_its_first_counted_word_s_and_every_word_has_one() {
  let model = model(&tiny(small()));
  let fixated = [false, true, true, true, true, false];
  let batch = batch(2, 3, &fixated, &[0; 6]);

  model.check(&batch).expect("the windowed layout");

  let fit = identity_fit(1);
  let words = read(model.encode_words(&batch, &fit, Mode::Evaluate));
  let readings = read(model.encode(&batch, &fit, Mode::Evaluate));

  assert_eq!(words.len(), 2 * 3 * TEXT_DIM, "[B, L, d_e]");
  assert_eq!(readings.len(), 2 * TEXT_DIM, "[B, d_e]");
  assert!(words.iter().all(|value| value.is_finite()));

  // Reading 0 counts slots 1 and 2, so its vector is slot 1's; reading 1 counts slots 3 and 4: its first is slot 3.
  for (reading, slot) in [(0, 1), (1, 3)] {
    let want = &words[slot * TEXT_DIM..(slot + 1) * TEXT_DIM];
    let got = &readings[reading * TEXT_DIM..(reading + 1) * TEXT_DIM];

    assert!(
      want.iter().zip(got).all(|(a, b)| (a - b).abs() < 1e-5),
      "{got:?} against {want:?}"
    );
  }

  let train = read(model.encode(&batch, &fit, Mode::Train));
  assert_ne!(train, readings, "dropout and the augmentations act when training");
  assert!(train.iter().all(|value| value.is_finite()));
}

#[test]
fn the_subject_layer_starts_as_the_identity_and_reads_each_window_s_slot_from_its_class() {
  let fixated = [true, true];
  let classes = [0, 1];
  let fit = identity_fit(2);
  // Without context, so each word's vector reads its own window only.
  let mut model = model(&tiny(BrainConfig {
    context: false,
    ..small()
  }));
  let before = read(model.encode_words(&batch(1, 2, &fixated, &classes), &fit, Mode::Evaluate));

  // Class 0 -> slot 2, class 1 -> unknown; the identity start makes the table change nothing.
  model.set_subjects(&[2, 9]);
  let identity = read(model.encode_words(&batch(1, 2, &fixated, &classes), &fit, Mode::Evaluate));
  assert_eq!(before, identity);

  // Slot 2 moved away from the identity changes class 0's word only.
  let brain = model.brain.as_mut().expect("a brain front end");
  let layer = brain.subjects_mut().expect("a subject layer");
  let device = compute().device();
  let mut delta = vec![0.0_f32; 4 * 4 * 4];
  delta[2 * 16..3 * 16].fill(0.5);
  layer.delta = Param::from_tensor(Tensor::from_data(TensorData::new(delta, [4, 4, 4]), device));

  let moved = read(model.encode_words(&batch(1, 2, &fixated, &classes), &fit, Mode::Evaluate));
  assert_ne!(moved[..TEXT_DIM], identity[..TEXT_DIM], "class 0 reads slot 2");
  assert_eq!(
    moved[TEXT_DIM..],
    identity[TEXT_DIM..],
    "class 1 reads the unknown slot"
  );
}

#[test]
fn without_context_there_is_no_word_stack_and_each_word_is_decoded_alone() {
  let model = model(&tiny(BrainConfig {
    context: false,
    ..small()
  }));

  assert!(model.context_encoder.is_none());
  assert_eq!(model.learned_params_by_part().words, 0);

  let fit = identity_fit(1);
  let both = read(model.encode_words(&batch(1, 2, &[true, true], &[0, 0]), &fit, Mode::Evaluate));
  let alone = read(model.encode_words(&batch(1, 2, &[true, false], &[0, 0]), &fit, Mode::Evaluate));

  assert_eq!(both[..TEXT_DIM], alone[..TEXT_DIM], "word 0 does not see word 1");
}

#[test]
fn positions_projected_to_the_plane_fill_the_unit_square() {
  let points = positions_2d(&positions(32));

  for axis in 0..2 {
    let values: Vec<f64> = points.iter().map(|point| point[axis]).collect();
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    assert!(
      low.abs() < 1e-12 && (high - 1.0).abs() < 1e-12,
      "axis {axis}: [{low}, {high}]"
    );
  }
}
