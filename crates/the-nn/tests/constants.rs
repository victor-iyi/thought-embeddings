//! The encoder's constant tables (token positions, rotary frequencies, dropout element steps), held once per device
//! and shape, change no bit of a forward or a gradient; a forward uploads each table once per shape; past the bound a
//! table is built per use; an encoder's clones share the tables and its autodiff twin builds its own.
//!
//! The device is the one `THE_DEVICE` names, Flex when it is unset; the binary resolves it once.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::collections::BTreeMap;
use std::sync::OnceLock;

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Bool, DType, Device, FloatDType, Int, Tensor, TensorData};
use the_compute::ops::sum_all;
use the_compute::{Compute, DeviceSpec, Settings};
use the_nn::config::{EncoderConfig, HeadConfig, StackConfig};
use the_nn::dropout::{DropCx, Group, HostMasks, MaskSource, Mode, host_mask, upload_keys};
use the_nn::encoder::{Constants, Encoder, MAX_HELD};
use the_nn::harmonics::MontageBasis;
use the_nn::init;

/// Channels of the test montage.
const CHANNELS: usize = 6;

/// The frame's rate: a stride-4 stem at 250 Hz steps its positions by 2, never the word positions' 1.
const RATE_HZ: f64 = 250.0;

/// The text width.
const TEXT_DIM: usize = 12;

/// The run's seed and the step's update, for the masks.
const SEED: u64 = 5;
const UPDATE: u64 = 3;

/// Readings and word slots per reading.
const ROWS: usize = 2;
const WORDS: usize = 3;

/// The hidden width of the head, and the width of both stacks.
const HIDDEN: usize = 6;
const WIDTH: usize = 8;

/// The dropout sites of the one-layer stacks and the head: temporal 0 and 1, words 2 and 3, head 4.
const TEMPORAL_SITES: [u32; 2] = [0, 1];
const WORD_SITES: [u32; 2] = [2, 3];
const HEAD_SITE: u32 = 4;

// One folder per test binary, as the binaries of a crate run side by side. Fixed, since a static TempDir is never
// dropped and would leak; a GPU run reuses its warm tuning cache on purpose.
/// The one compute of the binary, its tuning folder the workspace's `res/tmp/<crate>-<binary>-tuning`.
///
/// # Examples
///
/// Shown in use by `hoisting_changes_no_bit_of_a_forward`.
fn compute() -> &'static Compute {
  static COMPUTE: OnceLock<Compute> = OnceLock::new();

  COMPUTE.get_or_init(|| {
    let named = the_store::env_var("THE_DEVICE").map_or(DeviceSpec::FLEX, |_| {
      DeviceSpec::from_env().expect("`THE_DEVICE` names a device")
    });
    let tuning = the_store::scratch_root().expect("a scratch folder").join(concat!(
      env!("CARGO_PKG_NAME"),
      "-",
      env!("CARGO_CRATE_NAME"),
      "-tuning"
    ));

    Compute::resolve(Some(named), &Settings::in_dir(tuning)).expect("the device resolves")
  })
}

/// A montage of [`CHANNELS`] channels at degree 2.
fn montage() -> MontageBasis {
  let names: Vec<String> = (0..CHANNELS).map(|channel| format!("E{channel}")).collect();
  let xyz: Vec<[f64; 3]> = (0..CHANNELS)
    .map(|channel| {
      let angle = f64::from(u32::try_from(channel).expect("few channels"));

      [9.0 * angle.cos(), 9.0 * angle.sin(), 3.0 + angle / 2.0]
    })
    .collect();

  MontageBasis::from_positions(&names, &xyz, 2).expect("a valid montage")
}

/// A small filled encoder on `device`: widths 8, 2 heads, 1 layer, hidden 6, dropout 0.1.
fn encoder(device: &Device) -> Encoder {
  let stack = |stack: StackConfig| StackConfig {
    width: 8,
    heads: 2,
    layers: 1,
    ..stack
  };
  let config = EncoderConfig {
    degree: 2,
    filters: 4,
    temporal: stack(StackConfig::temporal()),
    words: stack(StackConfig::words()),
    head: HeadConfig::Plain { hidden: 6 },
    dropout: 0.1,
    ..EncoderConfig::default()
  };
  let built = Encoder::new(&config, &montage(), RATE_HZ, TEXT_DIM, device).expect("a valid encoder");

  init::fill(built, 11, &init::by_role).expect("the encoder fills")
}

/// Where the masks of a forward come from.
#[derive(Clone, Copy, Debug)]
enum Masks {
  /// Built on the device from the rows' ids.
  Device,
  /// Made by `host_mask` and uploaded, one per (group, site).
  Host,
}

/// One tile of the step: its windows' ids and its token count.
struct TileShape {
  /// The windows' epoch row ids.
  rows: Vec<u32>,
  /// Tokens per window.
  tokens: usize,
}

/// The step's tiles: three windows of 2 tokens, then two windows of `tokens`.
fn tiles(tokens: usize) -> [TileShape; 2] {
  [
    TileShape {
      rows: vec![0, 1, 2],
      tokens: 2,
    },
    TileShape {
      rows: vec![3, 4],
      tokens,
    },
  ]
}

/// The readings' unit row ids.
const READINGS: [u32; 2] = [10, 11];

/// `count` deterministic values in `[-1, 1)`.
fn values(count: usize, stream: usize) -> Vec<f64> {
  (0..count)
    .map(|at| f64::from(u32::try_from((at * 37 + stream * 11) % 101).expect("small")) / 50.5 - 1.0)
    .collect()
}

/// The host masks of every site of the step, as the feed would upload them.
fn host_masks(shapes: &[TileShape; 2], device: &Device) -> HostMasks {
  let mut masks = HostMasks::new();
  let mut add = |group: Group, site: u32, rows: &[u32], per_row: usize| {
    let mut bytes = vec![0_u8; rows.len() * per_row];
    host_mask(SEED, site, UPDATE, rows, per_row, 0.1, &mut bytes);

    masks
      .upload(group, site, bytes, [rows.len(), per_row], device)
      .expect("one byte per element");
  };

  for (index, shape) in shapes.iter().enumerate() {
    for site in TEMPORAL_SITES {
      add(Group::Tile(index), site, &shape.rows, shape.tokens * WIDTH);
    }
  }

  for site in WORD_SITES {
    add(Group::Readings, site, &READINGS, WORDS * WIDTH);
  }

  add(Group::Readings, HEAD_SITE, &READINGS, HIDDEN);

  masks
}

/// `[B, d_e]`: the sentence vectors of one step over `shapes`, in samples of `dtype`, on `device`.
fn forward(
  encoder: &Encoder,
  shapes: &[TileShape; 2],
  dtype: DType,
  mode: Mode,
  masks: Masks,
  device: &Device,
) -> Tensor<2> {
  let source = match masks {
    Masks::Device => MaskSource::Device,
    Masks::Host => MaskSource::Host(host_masks(shapes, device)),
  };
  let filters = encoder.filters(FloatDType::from(dtype));
  let mut words = Vec::new();

  for (index, shape) in shapes.iter().enumerate() {
    let windows = shape.rows.len();
    let samples = encoder.stem.rows_for(shape.tokens);
    let x = Tensor::<3>::from_data(
      TensorData::new(
        values(windows * samples * CHANNELS, index),
        [windows, samples, CHANNELS],
      ),
      (device, dtype),
    );

    // The last window of each tile ends early, so some of its tokens are masked.
    let valid: Vec<bool> = (0..windows * samples)
      .map(|at| at < (windows - 1) * samples || at % samples < samples / 2)
      .collect();
    let valid = Tensor::<2, Bool>::from_data(TensorData::new(valid, [windows, samples]), device);
    let gain = Tensor::<1>::from_data(TensorData::new(values(windows, 7), [windows]), (device, dtype)).add_scalar(2.0);
    let keys = upload_keys(&shape.rows, device);
    let cx = DropCx {
      mode,
      seed: SEED,
      update: UPDATE,
      keys: &keys,
      source: &source,
      group: Group::Tile(index),
    };

    words.push(encoder.windows(x, valid, gain, &filters, &cx));
  }

  let count: usize = shapes.iter().map(|shape| shape.rows.len()).sum();
  let blank = i32::try_from(count).expect("few windows");
  let place = Tensor::<1, Int>::from_data(TensorData::new(vec![0, 1, blank, 2, 3, 4], [ROWS * WORDS]), device);
  let word_mask = Tensor::<2, Bool>::from_data(
    TensorData::new(vec![true, true, false, true, true, true], [ROWS, WORDS]),
    device,
  );
  let keys = upload_keys(&READINGS, device);
  let cx = DropCx {
    mode,
    seed: SEED,
    update: UPDATE,
    keys: &keys,
    source: &source,
    group: Group::Readings,
  };
  let out = encoder.sentences(encoder.table(words), &place, &word_mask, ROWS, WORDS, &cx);

  if let MaskSource::Host(masks) = &source {
    assert_eq!(masks.fallbacks(), 0, "every site found its host mask");
  }

  out
}

/// The bits of every element of a float tensor, whatever its dtype.
fn bits<const D: usize>(x: Tensor<D>) -> Vec<u64> {
  let data = x.into_data();

  if data.dtype() == DType::F64 {
    data
      .try_to_vec::<f64>()
      .expect("f64 data")
      .into_iter()
      .map(f64::to_bits)
      .collect()
  } else {
    data
      .try_to_vec::<f32>()
      .expect("f32 data")
      .into_iter()
      .map(|value| u64::from(value.to_bits()))
      .collect()
  }
}

/// The encoder with a holder of its own that keeps its tables, and one that builds them at each use.
fn twins(encoder: &Encoder) -> (Encoder, Encoder) {
  (
    encoder.clone().with_constants(Constants::new()),
    encoder.clone().with_constants(Constants::unheld()),
  )
}

#[test]
fn hoisting_changes_no_bit_of_a_forward() {
  let device = compute().device();
  let (held, unheld) = twins(&encoder(device));
  let shapes = tiles(5);

  for dtype in [DType::F32, DType::F64] {
    for (mode, masks) in [
      (Mode::Train, Masks::Device),
      (Mode::Train, Masks::Host),
      (Mode::Evaluate, Masks::Device),
    ] {
      // Twice through the held encoder: the second forward reads every table from the holder.
      let want = bits(forward(&unheld, &shapes, dtype, mode, masks, device));

      assert_eq!(
        bits(forward(&held, &shapes, dtype, mode, masks, device)),
        want,
        "{dtype:?} {mode:?} {masks:?}"
      );
      assert_eq!(
        bits(forward(&held, &shapes, dtype, mode, masks, device)),
        want,
        "{dtype:?} {mode:?} {masks:?}, held"
      );
    }
  }
}

/// Each float parameter of a module, by path: the bits of its gradient.
#[derive(Default)]
struct Gradients<'a> {
  /// The path entered so far.
  path: Vec<String>,
  /// The gradients of the backward pass.
  grads: Option<&'a burn::tensor::Gradients>,
  /// The bits found, by path.
  found: BTreeMap<String, Vec<u64>>,
}

impl ModuleVisitor for Gradients<'_> {
  fn enter_module(&mut self, name: &str, _container_type: &str) {
    self.path.push(name.to_owned());
  }

  fn exit_module(&mut self, _name: &str, _container_type: &str) {
    self.path.pop();
  }

  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    let grads = self.grads.expect("the gradients are set");
    let grad = param.val().grad(grads).map_or_default(bits);

    self.found.insert(self.path.join("."), grad);
  }
}

/// The gradient bits of every parameter of `encoder` from the sum of its sentence vectors.
fn gradients(encoder: &Encoder, dtype: DType, mode: Mode, masks: Masks) -> BTreeMap<String, Vec<u64>> {
  let device = compute().training();
  let grads = sum_all(forward(encoder, &tiles(5), dtype, mode, masks, &device)).backward();
  let mut visitor = Gradients {
    grads: Some(&grads),
    ..Gradients::default()
  };
  encoder.visit(&mut visitor);

  visitor.found
}

#[test]
fn hoisting_changes_no_gradient() {
  let (held, unheld) = twins(&encoder(&compute().training()));

  for dtype in [DType::F32, DType::F64] {
    for masks in [Masks::Device, Masks::Host] {
      let want = gradients(&unheld, dtype, Mode::Train, masks);

      assert!(
        want.values().any(|grad| !grad.is_empty()),
        "the parameters have gradients"
      );
      assert_eq!(gradients(&held, dtype, Mode::Train, masks), want, "{dtype:?} {masks:?}");
      assert_eq!(
        gradients(&held, dtype, Mode::Train, masks),
        want,
        "{dtype:?} {masks:?}, held"
      );
    }
  }
}

#[test]
fn a_forward_uploads_each_table_once_per_shape() {
  let device = compute().device();
  let (held, unheld) = twins(&encoder(device));

  // T = 2 tiles: positions T + 1 = 3, rotary frequencies T + 1 = 3, and 4 per dropout call in device-mask mode: two
  // sites per tile and three for the readings (two in the word stack, one in the head), 7 calls. 3 + 3 + 28 = 34.
  let _ = forward(&unheld, &tiles(5), DType::F32, Mode::Train, Masks::Device, device);
  assert_eq!(unheld.constants().uploads(), 34);

  let _ = forward(&unheld, &tiles(5), DType::F32, Mode::Train, Masks::Device, device);
  assert_eq!(unheld.constants().uploads(), 68, "built again at every forward");

  // Held, one per distinct key. Positions: counts 2 and 5 at step 2, and 3 word slots at step 1. Frequencies: one
  // head width (4) in one dtype. Step pairs (count, multiple): tokens (2, 8), (5, 8), slots (3, 8), the head's (1, 6),
  // and the inner (8, 1), (6, 1): 6 pairs. 3 + 1 + 12 = 16.
  let _ = forward(&held, &tiles(5), DType::F32, Mode::Train, Masks::Device, device);
  assert_eq!((held.constants().uploads(), held.constants().held()), (16, 10));

  let _ = forward(&held, &tiles(5), DType::F32, Mode::Train, Masks::Device, device);
  assert_eq!(
    held.constants().uploads(),
    16,
    "a second forward of the same shapes uploads nothing"
  );

  // A new token count: its positions (7 at step 2) and its step pair (7, 8). 1 + 2 = 3.
  let _ = forward(&held, &tiles(7), DType::F32, Mode::Train, Masks::Device, device);
  assert_eq!((held.constants().uploads(), held.constants().held()), (19, 12));

  // Host masks build no step table; evaluating builds none either.
  let before = held.constants().uploads();
  let _ = forward(&held, &tiles(9), DType::F32, Mode::Train, Masks::Host, device);
  let _ = forward(&held, &tiles(9), DType::F32, Mode::Evaluate, Masks::Device, device);
  assert_eq!(held.constants().uploads(), before + 1, "only the positions of 9 tokens");
}

#[test]
fn past_the_bound_tables_are_built_per_use() {
  let device = compute().device();
  let (held, unheld) = twins(&encoder(device));

  // Word slot counts no forward below uses, one table each.
  for count in 1000..1000 + MAX_HELD {
    let _ = held.word_positions(1, count, FloatDType::F32, device);
  }

  assert_eq!(held.constants().held(), MAX_HELD);

  let uploads = held.constants().uploads();
  let want = bits(forward(
    &unheld,
    &tiles(5),
    DType::F32,
    Mode::Train,
    Masks::Device,
    device,
  ));

  for round in 1..=2 {
    assert_eq!(
      bits(forward(
        &held,
        &tiles(5),
        DType::F32,
        Mode::Train,
        Masks::Device,
        device
      )),
      want
    );
    assert_eq!(held.constants().held(), MAX_HELD, "nothing more is held");
    assert_eq!(
      held.constants().uploads(),
      uploads + round * 34,
      "each use builds and counts its tables"
    );
  }
}

#[test]
fn a_clone_shares_the_tables_and_each_twin_builds_its_own() {
  let training = encoder(&compute().training());
  let valid = training.valid();
  let clone = training.clone();

  // 3 positions tables and 1 frequency table per device twin, evaluating.
  let plain = forward(
    &valid,
    &tiles(5),
    DType::F32,
    Mode::Evaluate,
    Masks::Device,
    compute().device(),
  );
  assert_eq!(
    training.constants().held(),
    4,
    "the inference copy's tables are the encoder's"
  );
  assert_eq!(clone.constants().held(), 4, "and its clone's");

  let graph = forward(
    &training,
    &tiles(5),
    DType::F32,
    Mode::Evaluate,
    Masks::Device,
    &compute().training(),
  );
  assert_eq!(
    training.constants().uploads(),
    8,
    "the autodiff twin builds its own tables"
  );
  assert_eq!(clone.constants().held(), 8, "which the clone sees");

  let again = forward(
    &clone,
    &tiles(5),
    DType::F32,
    Mode::Evaluate,
    Masks::Device,
    &compute().training(),
  );
  assert_eq!(training.constants().uploads(), 8, "the clone reads them");

  // Each twin's output is the one it gives with every table built at its use.
  let unheld = training.clone().with_constants(Constants::unheld());
  let want_plain = bits(forward(
    &unheld.valid(),
    &tiles(5),
    DType::F32,
    Mode::Evaluate,
    Masks::Device,
    compute().device(),
  ));
  let want_graph = bits(forward(
    &unheld,
    &tiles(5),
    DType::F32,
    Mode::Evaluate,
    Masks::Device,
    &compute().training(),
  ));

  assert_eq!(bits(plain), want_plain, "the plain twin's output");
  assert_eq!(bits(graph), want_graph, "the autodiff twin's output");
  assert_eq!(bits(again), want_graph, "the clone's output");
}
