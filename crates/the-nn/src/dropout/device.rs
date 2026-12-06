//! The device source of dropout masks: the host's bits from integer tensor operations, exact on any integer type.
//!
//! A device's integers may be 32-bit signed, so a 32- or 64-bit value is held as 16-bit limbs, and every product is
//! of a limb and a byte of a constant: no intermediate reaches 2^27, so nothing wraps or overflows on any backend.
//! Element indices are the sum of two short tables broadcast over the rows, never one long range.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use the_compute::counter::stream;
use the_store::counter::stream_key;

use super::{ELEMENT_STEP, site_seed, threshold};
use crate::encoder::Constants;

/// The mask of one 16-bit limb.
const LIMB: i64 = 0xFFFF;

/// `SplitMix64`'s increment, which the store's draw multiplies an index by.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The first multiplier of `SplitMix64`'s finaliser.
const MIX_FIRST: u64 = 0xbf58_476d_1ce4_e5b9;

/// The second multiplier of `SplitMix64`'s finaliser.
const MIX_SECOND: u64 = 0x94d0_49bb_1331_11eb;

/// The first multiplier of `lowbias32`.
const LOWBIAS_FIRST: u32 = 0x7feb_352d;

/// The second multiplier of `lowbias32`.
const LOWBIAS_SECOND: u32 = 0x846c_a68b;

/// A 32-bit value per element, as its high and low 16-bit limbs.
struct Word<const D: usize> {
  /// Bits 16 to 31.
  hi: Tensor<D, Int>,
  /// Bits 0 to 15.
  lo: Tensor<D, Int>,
}

/// The keep mask of `site` for the rows whose ids are `keys`, as `[rows, outer, width]`: element `o * width + f` of
/// each row, the same bits [`host_mask`](super::host_mask) writes for `outer * width` elements per row.
///
/// # Examples
///
/// ```
/// use burn::tensor::Device;
/// use the_nn::dropout::{device_mask, host_mask, upload_keys};
///
/// let device = Device::flex();
/// let rows = [3, 9];
/// let mut bytes = vec![0_u8; 2 * 12];
/// host_mask(5, 2, 1, &rows, 12, 0.25, &mut bytes);
///
/// let mask = device_mask(5, 2, 1, &upload_keys(&rows, &device), [3, 4], 0.25);
/// let bits: Vec<bool> = mask.into_data().try_to_vec().expect("bool data");
///
/// assert_eq!(bits, bytes.iter().map(|byte| *byte == 1).collect::<Vec<_>>());
/// ```
#[must_use]
pub fn device_mask(
  seed: u64,
  site: u32,
  update: u64,
  keys: &Tensor<1, Int>,
  [outer, width]: [usize; 2],
  rate: f64,
) -> Tensor<3, Bool> {
  held_mask(&Constants::unheld(), seed, site, update, keys, [outer, width], rate)
}

/// [`device_mask`] with its element-step tables held by `constants`.
pub(crate) fn held_mask(
  constants: &Constants,
  seed: u64,
  site: u32,
  update: u64,
  keys: &Tensor<1, Int>,
  [outer, width]: [usize; 2],
  rate: f64,
) -> Tensor<3, Bool> {
  let device = keys.device();
  let [rows] = keys.dims();
  let shape = [rows, outer, width];
  let key = row_keys(seed, site, update, keys);
  let (key_hi, key_lo) = (
    key.hi.reshape([rows, 1, 1]).expand(shape),
    key.lo.reshape([rows, 1, 1]).expand(shape),
  );
  let [outer_hi, outer_lo] = constants
    .steps(outer, width, &device)
    .map(|limb| limb.reshape([1, outer, 1]));
  let [inner_hi, inner_lo] = constants
    .steps(width, 1, &device)
    .map(|limb| limb.reshape([1, 1, width]));

  // key + e * step, mod 2^32, with e = o * width + f: three limb sums and one carry.
  let lo = key_lo + outer_lo.expand(shape) + inner_lo.expand(shape);
  let carry = lo.clone().bitwise_right_shift_scalar(16);
  let hi = (key_hi + outer_hi.expand(shape) + inner_hi.expand(shape) + carry).bitwise_and_scalar(LIMB);
  let mixed = lowbias32(Word {
    hi,
    lo: lo.bitwise_and_scalar(LIMB),
  });

  at_least(mixed, threshold(rate))
}

/// `(index * multiple * ELEMENT_STEP) mod 2^32` for `index` in `0..count`, as its high and low limbs, each `[count]`.
pub(crate) fn step_limbs(count: usize, multiple: usize, device: &Device) -> [Tensor<1, Int>; 2] {
  let mut hi = Vec::with_capacity(count);
  let mut lo = Vec::with_capacity(count);

  #[expect(
    clippy::cast_possible_truncation,
    reason = "element indices count modulo 2^32, as the host mask's do"
  )]
  for index in 0..count {
    let value = ((index * multiple) as u32).wrapping_mul(ELEMENT_STEP);

    hi.push(i32::from((value >> 16) as u16));
    lo.push(i32::from(value as u16));
  }

  [
    Tensor::from_data(TensorData::new(hi, [count]), device),
    Tensor::from_data(TensorData::new(lo, [count]), device),
  ]
}

/// The 32-bit row keys of `site`: `draw(site_seed(seed, site), DROPOUT, update * 2^32 + row)`, low half, per row id.
fn row_keys(seed: u64, site: u32, update: u64, keys: &Tensor<1, Int>) -> Word<1> {
  // draw(s, stream, index) = mix(stream_key(s, stream) + index * GAMMA), and index = update * 2^32 + row, so the part
  // that does not depend on the row is a host constant.
  let base = stream_key(site_seed(seed, site), stream::DROPOUT)
    .wrapping_add(update.wrapping_mul(1 << 32).wrapping_mul(GOLDEN_GAMMA));
  let zero = keys.zeros_like();
  let row = [
    keys.clone().bitwise_and_scalar(LIMB),
    keys.clone().bitwise_right_shift_scalar(16).bitwise_and_scalar(LIMB),
    zero.clone(),
    zero,
  ];
  let z = add64(mul64(&row, GOLDEN_GAMMA), base);
  let [first, second, _, _] = mix64(&z);

  Word { hi: second, lo: first }
}

/// `SplitMix64`'s finaliser on 64-bit limbs.
fn mix64(z: &[Tensor<1, Int>; 4]) -> [Tensor<1, Int>; 4] {
  let z = mul64(&xor64(z.clone(), shift64(z, 30)), MIX_FIRST);
  let z = mul64(&xor64(z.clone(), shift64(&z, 27)), MIX_SECOND);
  let shifted = shift64(&z, 31);

  xor64(z, shifted)
}

/// `a ^ b` limb by limb.
fn xor64(a: [Tensor<1, Int>; 4], b: [Tensor<1, Int>; 4]) -> [Tensor<1, Int>; 4] {
  let [a0, a1, a2, a3] = a;
  let [b0, b1, b2, b3] = b;

  [
    a0.bitwise_xor(b0),
    a1.bitwise_xor(b1),
    a2.bitwise_xor(b2),
    a3.bitwise_xor(b3),
  ]
}

/// `a >> bits` on four 16-bit limbs, for `bits` in `1..64`.
fn shift64(a: &[Tensor<1, Int>; 4], bits: u32) -> [Tensor<1, Int>; 4] {
  let (limbs, rest) = ((bits / 16) as usize, i64::from(bits % 16));
  let at = |index: usize| a.get(index).cloned().unwrap_or_else(|| a[0].zeros_like());

  std::array::from_fn(|k| {
    let low = at(k + limbs).bitwise_right_shift_scalar(rest);

    if rest == 0 {
      return low;
    }

    let high = at(k + limbs + 1).bitwise_left_shift_scalar(16 - rest);

    low.bitwise_or(high).bitwise_and_scalar(LIMB)
  })
}

/// `a * constant mod 2^64` on four 16-bit limbs.
fn mul64(a: &[Tensor<1, Int>; 4], constant: u64) -> [Tensor<1, Int>; 4] {
  let mut sums: [Option<Tensor<1, Int>>; 4] = [None, None, None, None];
  let mut add = |at: usize, value: Tensor<1, Int>| {
    sums[at] = Some(match sums[at].take() {
      Some(sum) => sum + value,
      None => value,
    });
  };

  for (i, limb) in a.iter().enumerate() {
    for m in 0..4 - i {
      let (low, high) = product(limb.clone(), limb_of(constant, m));

      add(i + m, low);
      if i + m < 3 {
        add(i + m + 1, high);
      }
    }
  }

  let zero = a[0].zeros_like();

  carry(sums.map(|sum| sum.unwrap_or_else(|| zero.clone())))
}

/// `a + constant mod 2^64` on four 16-bit limbs.
fn add64(a: [Tensor<1, Int>; 4], constant: u64) -> [Tensor<1, Int>; 4] {
  let [a0, a1, a2, a3] = a;

  carry([
    a0.add_scalar(limb_of(constant, 0)),
    a1.add_scalar(limb_of(constant, 1)),
    a2.add_scalar(limb_of(constant, 2)),
    a3.add_scalar(limb_of(constant, 3)),
  ])
}

/// Limb sums brought back to 16 bits each, every carry moved up, the last one dropped (mod 2^64).
fn carry(sums: [Tensor<1, Int>; 4]) -> [Tensor<1, Int>; 4] {
  let [s0, s1, s2, s3] = sums;
  let s1 = s1 + s0.clone().bitwise_right_shift_scalar(16);
  let s2 = s2 + s1.clone().bitwise_right_shift_scalar(16);
  let s3 = s3 + s2.clone().bitwise_right_shift_scalar(16);

  [s0, s1, s2, s3].map(|limb| limb.bitwise_and_scalar(LIMB))
}

/// Limb `index` (16 bits) of `value`.
fn limb_of(value: u64, index: usize) -> i64 {
  #[expect(clippy::cast_possible_truncation, reason = "a limb is the 16 bits the cast keeps")]
  let limb = (value >> (16 * index)) as u16;

  i64::from(limb)
}

/// The exact 32-bit product of a 16-bit limb and a 16-bit constant, as its low and high 16 bits.
///
/// The constant is taken a byte at a time, so each product is below 2^24.
fn product<const D: usize>(x: Tensor<D, Int>, constant: i64) -> (Tensor<D, Int>, Tensor<D, Int>) {
  let first = x.clone().mul_scalar(constant & 0xFF);
  let second = x.mul_scalar(constant >> 8);
  let sum = first + second.clone().bitwise_and_scalar(0xFF).bitwise_left_shift_scalar(8);
  let high = sum.clone().bitwise_right_shift_scalar(16) + second.bitwise_right_shift_scalar(8);

  (sum.bitwise_and_scalar(LIMB), high)
}

/// The low 16 bits of a 16-bit limb times a 16-bit constant, plus multiples of 2^16 the caller masks away.
fn product_low<const D: usize>(x: Tensor<D, Int>, constant: i64) -> Tensor<D, Int> {
  let first = x.clone().mul_scalar(constant & 0xFF);

  first
    + x
      .mul_scalar(constant >> 8)
      .bitwise_and_scalar(0xFF)
      .bitwise_left_shift_scalar(8)
}

/// `x * constant mod 2^32`.
fn mul32<const D: usize>(x: Word<D>, constant: u32) -> Word<D> {
  let (high, low) = (i64::from(constant >> 16), i64::from(constant & 0xFFFF));
  let (lo, carried) = product(x.lo.clone(), low);
  let cross = product_low(x.hi, low) + product_low(x.lo, high);

  Word {
    hi: (carried + cross).bitwise_and_scalar(LIMB),
    lo,
  }
}

/// Chris Wellons' `lowbias32` on limbs: the same function as [`the_compute::counter::lowbias32`].
fn lowbias32<const D: usize>(x: Word<D>) -> Word<D> {
  // x ^= x >> 16
  let x = Word {
    lo: x.lo.bitwise_xor(x.hi.clone()),
    hi: x.hi,
  };
  let x = mul32(x, LOWBIAS_FIRST);

  // x ^= x >> 15
  let shifted_lo = x
    .lo
    .clone()
    .bitwise_right_shift_scalar(15)
    .bitwise_or(x.hi.clone().bitwise_left_shift_scalar(1))
    .bitwise_and_scalar(LIMB);
  let x = Word {
    lo: x.lo.bitwise_xor(shifted_lo),
    hi: x.hi.clone().bitwise_xor(x.hi.bitwise_right_shift_scalar(15)),
  };
  let x = mul32(x, LOWBIAS_SECOND);

  // x ^ (x >> 16)
  Word {
    lo: x.lo.bitwise_xor(x.hi.clone()),
    hi: x.hi,
  }
}

/// Where `x >= threshold`, for a threshold up to 2^32 (which nothing reaches).
fn at_least<const D: usize>(x: Word<D>, threshold: u64) -> Tensor<D, Bool> {
  #[expect(clippy::cast_possible_wrap, reason = "the high part is at most 2^16")]
  let (high, low) = ((threshold >> 16) as i64, (threshold & 0xFFFF) as i64);

  x.hi
    .clone()
    .greater_elem(high)
    .bool_or(x.hi.equal_elem(high).bool_and(x.lo.greater_equal_elem(low)))
}
