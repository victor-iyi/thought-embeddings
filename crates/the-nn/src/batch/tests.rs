//! `FitOp` on a tile built from synthetic tables equals the oracle's z-score and Euclidean fits, and refuses tables
//! that disagree.

use std::sync::OnceLock;

use burn::tensor::{Bool, Int, Tensor, TensorData};
use the_compute::counter::draw;
use the_compute::{Compute, DeviceSpec, Settings};
use the_kernels::oracle::{fit_euclidean, fit_zscore};

use super::*;

/// Channels of the synthetic montage.
const CHANNELS: usize = 5;

/// Tokens per window: 4 n + 21 = 29 samples.
const TOKENS: usize = 2;

// One folder per test binary, as the binaries of a crate run side by side. Fixed, since a static TempDir is never
// dropped and would leak; a GPU run reuses its warm tuning cache on purpose.
/// The Flex device, resolved once per test binary (the runtime is set up once per process).
fn compute() -> &'static Compute {
  static COMPUTE: OnceLock<Compute> = OnceLock::new();

  COMPUTE.get_or_init(|| {
    let tuning = the_store::scratch_root().expect("a scratch folder").join(concat!(
      env!("CARGO_PKG_NAME"),
      "-",
      env!("CARGO_CRATE_NAME"),
      "-tuning"
    ));

    Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning)).expect("flex resolves")
  })
}

/// A value in `[-scale, scale)`, a pure function of `(stream, index)`.
fn value(stream: u64, index: usize, scale: f32) -> f32 {
  #[expect(clippy::cast_precision_loss, reason = "24 bits convert exactly")]
  let unit = (draw(11, stream, index as u64) >> 40) as f32 / 16_777_216.0;

  (2.0 * unit - 1.0) * scale
}

/// `n` values of `stream`.
fn values(stream: u64, n: usize, scale: f32) -> Vec<f32> {
  (0..n).map(|index| value(stream, index, scale)).collect()
}

/// Synthetic tables: 2 fit groups, 3 recordings (the second has two bad channels), 4 classes.
fn tables(scale: FitScale) -> FitTables {
  let mut good = vec![1_u8; 3 * CHANNELS];
  good[CHANNELS + 1] = 0;
  good[CHANNELS + 3] = 0;

  FitTables {
    shift: values(1, 2 * CHANNELS, 3.0),
    scale,
    good,
    class_group: vec![0, 1, 1, 0],
    class_recording: vec![0, 1, 2, 1],
    channels: CHANNELS,
    clamp: None,
  }
}

/// Three windows of classes 3, 1 and 2; the last sample of the first window and the last five of the second are
/// padding.
fn tile() -> (Tile, Vec<f32>, Vec<bool>, Vec<usize>) {
  let device = compute().device();
  let samples = Tile::samples_for(TOKENS);
  let windows = 3;
  let x = values(2, windows * samples * CHANNELS, 50.0);
  let valid: Vec<bool> = (0..windows * samples)
    .map(|at| {
      let (window, sample) = (at / samples, at % samples);
      let padding = (window == 0 && sample == samples - 1) || (window == 1 && sample >= samples - 5);

      !padding
    })
    .collect();
  let classes = vec![3_usize, 1, 2];

  #[expect(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "class rows are tiny"
  )]
  let class_ids: Vec<i32> = classes.iter().map(|class| *class as i32).collect();

  let tile = Tile {
    samples: Tensor::from_data(TensorData::new(x.clone(), [windows, samples, CHANNELS]), device),
    valid: Tensor::<2, Bool>::from_data(TensorData::new(valid.clone(), [windows, samples]), device),
    class: Tensor::<1, Int>::from_data(TensorData::new(class_ids, [windows]), device),
    keys: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1, 2], [windows]), device),
    tokens: TOKENS,
    windows,
  };

  (tile, x, valid, classes)
}

/// The largest absolute difference over the largest absolute reference value.
fn relative(got: &[f32], want: &[f64]) -> f64 {
  let peak = want.iter().fold(0.0_f64, |peak, value| peak.max(value.abs()));
  let error = got
    .iter()
    .zip(want)
    .fold(0.0_f64, |error, (a, b)| error.max((f64::from(*a) - b).abs()));

  error / peak
}

/// The oracle's fit of every window of the tile, with `fit(window, shift, good, valid)`.
fn oracle(
  tables: &FitTables,
  x: &[f32],
  valid: &[bool],
  classes: &[usize],
  fit: impl Fn(&[f64], &[f64], usize, &[bool], &[bool]) -> Vec<f64>,
) -> Vec<f64> {
  let samples = valid.len() / classes.len();
  let mut want = Vec::new();

  for (window, class) in classes.iter().enumerate() {
    let group = tables.class_group[*class] as usize;
    let recording = tables.class_recording[*class] as usize;
    let rows = &x[window * samples * CHANNELS..(window + 1) * samples * CHANNELS];
    let rows: Vec<f64> = rows.iter().map(|v| f64::from(*v)).collect();
    let shift: Vec<f64> = tables.shift[group * CHANNELS..(group + 1) * CHANNELS]
      .iter()
      .map(|v| f64::from(*v))
      .collect();
    let good: Vec<bool> = tables.good[recording * CHANNELS..(recording + 1) * CHANNELS]
      .iter()
      .map(|flag| *flag != 0)
      .collect();

    want.extend(fit(
      &rows,
      &shift,
      group,
      &good,
      &valid[window * samples..(window + 1) * samples],
    ));
  }

  want
}

#[test]
fn the_z_score_fit_equals_the_oracle() {
  let scale = values(3, 2 * CHANNELS, 0.5);
  let tables = tables(FitScale::Diagonal(scale.clone()));
  let (tile, x, valid, classes) = tile();
  let fit = FitOp::new(&tables, compute()).expect("valid tables");

  let got: Vec<f32> = fit.forward(&tile).into_data().try_to_vec().expect("f32 data");
  let want = oracle(&tables, &x, &valid, &classes, |rows, shift, group, good, valid| {
    let scale: Vec<f64> = scale[group * CHANNELS..(group + 1) * CHANNELS]
      .iter()
      .map(|v| f64::from(*v))
      .collect();

    fit_zscore(rows, CHANNELS, shift, &scale, good, valid)
  });

  // f32 rounding of a subtraction and a product: the largest error seen was below 1e-7 of the largest value.
  assert!(relative(&got, &want) < 1e-6, "relative error {}", relative(&got, &want));
  assert!(
    got.iter().zip(&want).all(|(a, b)| (*a == 0.0) == (*b == 0.0)),
    "the same zeros"
  );
}

#[test]
fn the_euclidean_fit_equals_the_oracle() {
  let matrix = values(4, 2 * CHANNELS * CHANNELS, 0.4);
  let tables = tables(FitScale::Full(matrix.clone()));
  let (tile, x, valid, classes) = tile();
  let fit = FitOp::new(&tables, compute()).expect("valid tables");

  let got: Vec<f32> = fit.forward(&tile).into_data().try_to_vec().expect("f32 data");
  let want = oracle(&tables, &x, &valid, &classes, |rows, shift, group, good, valid| {
    let square = CHANNELS * CHANNELS;
    let matrix: Vec<f64> = matrix[group * square..(group + 1) * square]
      .iter()
      .map(|v| f64::from(*v))
      .collect();

    fit_euclidean(rows, CHANNELS, shift, &matrix, good, valid)
  });

  // A dot product of five f32 terms per output: the largest error seen was below 1e-7 of the largest value.
  assert!(relative(&got, &want) < 1e-6, "relative error {}", relative(&got, &want));
}

#[test]
fn the_gain_is_the_channels_over_the_good_ones_of_each_windows_recording() {
  let tables = tables(FitScale::Diagonal(vec![1.0; 2 * CHANNELS]));
  let (tile, ..) = tile();
  let fit = FitOp::new(&tables, compute()).expect("valid tables");

  let gain: Vec<f32> = fit.gain(&tile).into_data().try_to_vec().expect("f32 data");

  // Classes 3, 1 and 2 read recordings 1 (three of five good), 1 and 2 (all good).
  assert_eq!(gain, [5.0 / 3.0, 5.0 / 3.0, 1.0]);
}

#[test]
fn tables_that_disagree_are_refused() {
  let good = tables(FitScale::Diagonal(vec![1.0; 2 * CHANNELS]));
  let cases = [
    FitTables {
      shift: vec![0.0; 2 * CHANNELS - 1],
      ..good.clone()
    },
    FitTables {
      scale: FitScale::Full(vec![1.0; 2 * CHANNELS]),
      ..good.clone()
    },
    FitTables {
      class_group: vec![0, 1, 2, 0],
      ..good.clone()
    },
    FitTables {
      class_recording: vec![0, 1, 3, 1],
      ..good.clone()
    },
    FitTables {
      class_recording: vec![0, 1],
      ..good.clone()
    },
    FitTables {
      shift: vec![f32::NAN; 2 * CHANNELS],
      ..good.clone()
    },
  ];

  assert!(FitOp::new(&good, compute()).is_ok());
  for tables in cases {
    assert!(FitOp::new(&tables, compute()).is_err(), "{tables:?}");
  }
}
