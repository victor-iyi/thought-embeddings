//! A held positions table is the table a build per call makes, before and after a rebase, and a held frequency
//! table turns heads exactly as the host table `Rotation::new` uploads.

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};

use super::*;
use crate::blocks::{Rotation, frequencies};
use crate::config::{EncoderConfig, HeadConfig, StackConfig};

/// Channels of the test montage.
const CHANNELS: usize = 6;

/// A montage of [`CHANNELS`] channels at degree 2.
fn montage() -> MontageBasis {
  let names: Vec<String> = (0..CHANNELS).map(|channel| format!("E{channel}")).collect();
  let xyz: Vec<[f64; 3]> = (0..CHANNELS)
    .map(|channel| {
      let angle = usize_f64(channel);

      [9.0 * angle.cos(), 9.0 * angle.sin(), 3.0 + angle / 2.0]
    })
    .collect();

  MontageBasis::from_positions(&names, &xyz, 2).expect("a valid montage")
}

/// A small encoder at `rate_hz` on plain Flex.
fn encoder(rate_hz: f64) -> Encoder {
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
    ..EncoderConfig::default()
  };

  Encoder::new(&config, &montage(), rate_hz, 12, &Device::flex()).expect("a valid encoder")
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

/// `[rows, count]` positions `index * step`, built and uploaded at this call as the encoder once did at every one.
fn per_call(rows: usize, count: usize, step: f64, dtype: FloatDType, device: &Device) -> Tensor<2> {
  let values: Vec<f64> = (0..count).map(|index| usize_f64(index) * step).collect();

  Tensor::<1>::from_data(TensorData::new(values, [count]), (device, DType::from(dtype)))
    .reshape([1, count])
    .expand([rows, count])
}

#[test]
fn held_positions_equal_positions_built_per_call() {
  let device = Device::flex();
  let encoder = encoder(250.0);
  let unheld = encoder.clone().with_constants(Constants::unheld());

  for dtype in [FloatDType::F32, FloatDType::F64] {
    for count in [1, 7, 64] {
      let step = encoder.position_step();
      let want = bits(per_call(3, count, step, dtype, &device));

      assert_eq!(
        bits(encoder.temporal_positions(3, count, dtype, &device)),
        want,
        "{dtype:?} {count}"
      );
      assert_eq!(
        bits(unheld.temporal_positions(3, count, dtype, &device)),
        want,
        "{dtype:?} {count} unheld"
      );

      let uploads = encoder.constants().uploads();
      assert_eq!(
        bits(encoder.temporal_positions(5, count, dtype, &device)),
        bits(per_call(5, count, step, dtype, &device))
      );
      assert_eq!(
        encoder.constants().uploads(),
        uploads,
        "a table held is not uploaded again"
      );

      let words = bits(per_call(2, count, 1.0, dtype, &device));
      assert_eq!(
        bits(encoder.word_positions(2, count, dtype, &device)),
        words,
        "{dtype:?} {count} words"
      );
    }
  }

  let held = encoder.constants().held();
  let rebased = encoder.rebase(&montage(), 100.0).expect("a valid rate");
  let step = rebased.position_step();

  assert_eq!(rebased.constants().held(), held, "a rebase keeps the holder");
  assert!((step - 5.0).abs() < f64::EPSILON, "a stride of 4 at 100 Hz steps by 5");

  for dtype in [FloatDType::F32, FloatDType::F64] {
    for count in [1, 7, 64] {
      let got = bits(rebased.temporal_positions(3, count, dtype, &device));

      assert_eq!(
        got,
        bits(per_call(3, count, step, dtype, &device)),
        "{dtype:?} {count} after the rebase"
      );
    }
  }
}

#[test]
fn held_frequencies_equal_the_host_table() {
  let device = Device::flex();
  let constants = Constants::new();

  for dtype in [FloatDType::F32, FloatDType::F64] {
    for head in [2, 4, 7, 8] {
      let positions = per_call(2, 5, 0.75, dtype, &device);
      let table = constants.frequencies(head, positions.dtype(), &device);
      let host = Tensor::<1>::from_data(
        TensorData::new(frequencies(head), [head / 2]),
        (&device, positions.dtype()),
      );

      assert_eq!(
        bits(table.clone()),
        bits(host),
        "{dtype:?} head {head}: the host f64 table"
      );

      let values: Vec<f64> = (0..2 * 3 * 5 * head).map(|at| usize_f64(at % 11) / 4.0 - 1.0).collect();
      let x = Tensor::<4>::from_data(TensorData::new(values, [2, 3, 5, head]), (&device, DType::from(dtype)));
      let held = Rotation::from_frequencies(&positions, &table, head, dtype).apply(x.clone());
      let built = Rotation::new(&positions, head, dtype).apply(x);

      assert_eq!(bits(held), bits(built), "{dtype:?} head {head}: the same turn");
    }
  }
}
