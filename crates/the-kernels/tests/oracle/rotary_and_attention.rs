//! Rotary embeddings, attention and attentive pooling against cases worked by hand.

use std::f64::consts::{FRAC_PI_2, PI};

use the_kernels::oracle::{Counter, attention, attentive_pool, rotary};

use crate::common::{assert_close, values};

#[test]
fn rotary_turns_channel_i_with_channel_i_plus_half_counter_clockwise_at_falling_frequencies() {
  // dim 4, so rot = 4, half = 2, frequencies [1, 10000^(-2/4)] = [1, 0.01].
  // At position 50 pi, pair (x0, x2) turns 50 pi (a whole number of turns: unchanged) and pair (x1, x3) turns
  // 50 pi * 0.01 = pi / 2: (2, 4) -> (2 cos - 4 sin, 4 cos + 2 sin) = (-4, 2).
  // So [1, 2, 3, 4] -> [1, -4, 3, 2]. 50 pi carries a rounding error of about 1e-14 into the sine.
  let y = rotary(&[1.0, 2.0, 3.0, 4.0], [1, 1, 4], &[50.0 * PI]);

  assert_close(&y, &[1.0, -4.0, 3.0, 2.0], 1e-13);
}

#[test]
fn rotary_keeps_an_odd_channel_and_turns_each_head_of_each_token_by_its_own_position() {
  // dim 3: rot = 2, channel 2 passes through. Two tokens, two heads: token 0 at 0 (unchanged), token 1 at pi / 2,
  // where each head's pair (a, b) -> (-b, a).
  let x = [1.0, 2.0, 7.0, 3.0, 4.0, 8.0, 1.0, 2.0, 7.0, 3.0, 4.0, 8.0];
  let y = rotary(&x, [2, 2, 3], &[0.0, FRAC_PI_2]);

  assert_close(
    &y,
    &[1.0, 2.0, 7.0, 3.0, 4.0, 8.0, -2.0, 1.0, 7.0, -4.0, 3.0, 8.0],
    1e-15,
  );
}

#[test]
fn attention_weights_values_by_the_softmax_of_scaled_scores_per_head() {
  // n = 2, heads = 2, dim = 1, laid out [token, head]: q = [ln 3, 0 | 0, 0], k = [0, 5 | 1, -5], v = [4, 10 | 8, 20].
  // Head 0: q = [ln 3, 0], k = [0, 1]. Query 0 scores [0, ln 3] -> weights [1/4, 3/4] -> 4/4 + 24/4 = 7.
  //         Query 1 scores [0, 0] -> [1/2, 1/2] -> 6.
  // Head 1: both queries are 0, so uniform weights -> (10 + 20) / 2 = 15.
  let mut count = Counter::default();
  let q = [3.0_f64.ln(), 0.0, 0.0, 0.0];
  let y = attention(
    &q,
    &[0.0, 5.0, 1.0, -5.0],
    &[4.0, 10.0, 8.0, 20.0],
    [2, 2, 1],
    &[true, true],
    &mut count,
  );

  assert_close(&y, &[7.0, 15.0, 6.0, 15.0], 1e-14);
  assert_eq!(
    count,
    Counter {
      macs: 2 * 2 * 2 * 2,
      elementwise: 2 * 2 * 2
    }
  );
}

#[test]
fn attention_divides_scores_by_the_root_of_the_head_width() {
  // dim 4: q0 = [1, 1, 1, 1], k1 = [ln 3 / 2; 4], so q0 . k1 = 2 ln 3 and over sqrt 4 it is ln 3: weights [1/4, 3/4]
  // over values [4; 4] and [8; 4] give [7; 4]. Query 1 is zero: [6; 4].
  let mut q = vec![1.0; 4];
  q.extend([0.0; 4]);
  let mut k = vec![0.0; 4];
  k.extend([3.0_f64.ln() / 2.0; 4]);
  let mut v = vec![4.0; 4];
  v.extend([8.0; 4]);

  let y = attention(&q, &k, &v, [2, 1, 4], &[true, true], &mut Counter::default());

  assert_close(&y, &[7.0, 7.0, 7.0, 7.0, 6.0, 6.0, 6.0, 6.0], 1e-14);
}

#[test]
fn attention_drops_masked_keys_and_an_all_masked_row_yields_zeros_not_nan() {
  // The first case with key 1 masked: every query takes value 0 of its head, 4 and 10.
  let q = [3.0_f64.ln(), 0.0, 0.0, 0.0];
  let (k, v) = ([0.0, 5.0, 1.0, -5.0], [4.0, 10.0, 8.0, 20.0]);
  let y = attention(&q, &k, &v, [2, 2, 1], &[true, false], &mut Counter::default());

  assert_close(&y, &[4.0, 10.0, 4.0, 10.0], 1e-15);

  // No valid key: zeros, even with scores that would overflow an unshifted exp.
  let mut count = Counter::default();
  let y = attention(
    &[1e300, 1e300],
    &[1e300, 1e300],
    &[1.0, 2.0],
    [2, 1, 1],
    &[false, false],
    &mut count,
  );

  assert_eq!(y, [0.0, 0.0]);
  assert_eq!(count.macs, 2 * 2 * 2, "the dense work is counted whatever the mask");
}

#[test]
fn attentive_pool_weights_valid_rows_by_a_softmax_of_their_scores() {
  // x = [[1, 0], [0, 1], [2, 2]], score [ln 2, 0], bias 5: scores ln 2 + 5, 5, 2 ln 2 + 5, so weights 2 : 1 : 4.
  // (2 [1, 0] + [0, 1] + 4 [2, 2]) / 7 = [10/7, 9/7]. With row 2 masked: (2 [1, 0] + [0, 1]) / 3 = [2/3, 1/3].
  let x = [1.0, 0.0, 0.0, 1.0, 2.0, 2.0];
  let score = [2.0_f64.ln(), 0.0];
  let mut count = Counter::default();
  let y = attentive_pool(&x, [3, 2], &score, 5.0, &[true; 3], &mut count);

  assert_close(&y, &[10.0 / 7.0, 9.0 / 7.0], 1e-15);
  assert_eq!(
    count,
    Counter {
      macs: 3 * 2,
      elementwise: 3 + 3 * 2
    }
  );

  let y = attentive_pool(&x, [3, 2], &score, 5.0, &[true, true, false], &mut Counter::default());

  assert_close(&y, &[2.0 / 3.0, 1.0 / 3.0], 1e-15);
  assert_eq!(
    attentive_pool(&x, [3, 2], &score, 5.0, &[false; 3], &mut Counter::default()),
    [0.0, 0.0]
  );
}

#[test]
fn rotary_attention_depends_on_position_differences_alone() {
  // q . k after rotation is a function of p - r: shifting both positions by c changes nothing.
  let (q, k) = (values(1, 6), values(2, 6));

  for (p, r, c) in [(0.0, 3.0, 17.5), (2.25, -4.0, -1000.0), (11.0, 11.0, 0.125)] {
    let before = dot(&rotary(&q, [1, 1, 6], &[p]), &rotary(&k, [1, 1, 6], &[r]));
    let after = dot(&rotary(&q, [1, 1, 6], &[p + c]), &rotary(&k, [1, 1, 6], &[r + c]));

    assert_close(&[after], &[before], 1e-12);
  }
}

/// The dot product of two slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}
