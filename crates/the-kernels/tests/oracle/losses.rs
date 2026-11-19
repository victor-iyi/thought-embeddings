//! The contrastive and `VICReg` losses and gradient clipping against cases worked by hand.

use the_kernels::oracle::{clip_scale, info_nce, info_nce_unique, vicreg};

use crate::common::assert_close;

/// Three readings: 0 and 1 read text A = (1, 0), reading 2 reads text B = (0, 1); each z equals its text.
fn three_readings() -> (Vec<f64>, Vec<f64>, Vec<bool>) {
  let z = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
  let t = z.clone();
  let positive = vec![true, true, false, true, true, false, false, false, true];

  (z, t, positive)
}

#[test]
fn info_nce_sums_every_positive_in_the_numerator() {
  // Scale ln 3, so a logit is ln 3 between equal vectors and 0 between orthogonal ones; exp gives 3 and 1.
  // Rows 0 and 1: positives {0, 1}, candidates all: 6 / (3 + 3 + 1) -> ln(7/6) each.
  // Row 2: positive {2}: 3 / (1 + 1 + 3) -> ln(5/3). The logits are symmetric, so t2e equals e2t.
  // Loss = (2 ln(7/6) + ln(5/3)) / 3.
  let (z, t, positive) = three_readings();
  let loss = info_nce(&z, &t, 2, 3.0_f64.ln(), &positive, &[true; 9]);
  let want = (2.0 * (7.0_f64 / 6.0).ln() + (5.0_f64 / 3.0).ln()) / 3.0;

  assert_close(&[loss], &[want], 1e-15);
}

#[test]
fn info_nce_reads_the_transpose_for_text_to_eeg() {
  // z = [(1, 0), (1, 0)], t = [(1, 0), (0, 1)], each reading its own positive, scale ln 3: logits [[ln 3, 0],
  // [ln 3, 0]]. e2t: row 0 gives 3 / 4 -> ln(4/3); row 1 gives 1 / (3 + 1) -> ln 4; mean ln(16/3) / 2.
  // t2e: column 0 gives 3 / (3 + 3) -> ln 2; column 1 gives 1 / (1 + 1) -> ln 2; mean ln 2.
  // Loss = (ln(16/3) / 2 + ln 2) / 2.
  let loss = info_nce(
    &[1.0, 0.0, 1.0, 0.0],
    &[1.0, 0.0, 0.0, 1.0],
    2,
    3.0_f64.ln(),
    &[true, false, false, true],
    &[true; 4],
  );
  let want = f64::midpoint((16.0_f64 / 3.0).ln() / 2.0, 2.0_f64.ln());

  assert_close(&[loss], &[want], 1e-15);
}

#[test]
fn info_nce_skips_padding_rows_and_is_zero_when_only_positives_compete() {
  // A fourth row with no positive and no candidate leaves the three-reading loss unchanged.
  let (mut z, mut t, positive) = three_readings();
  z.extend([0.6, 0.8]);
  t.extend([0.8, -0.6]);

  let mut padded = vec![false; 16];
  let mut candidates = vec![false; 16];

  for i in 0..3 {
    for j in 0..3 {
      padded[i * 4 + j] = positive[i * 3 + j];
      candidates[i * 4 + j] = true;
    }
  }

  let scale = 3.0_f64.ln();
  let (z3, t3, _) = three_readings();

  assert_close(
    &[info_nce(&z, &t, 2, scale, &padded, &candidates)],
    &[info_nce(&z3, &t3, 2, scale, &positive, &[true; 9])],
    1e-15,
  );

  // With no candidate beyond the positives, each ratio is 1 and the loss is 0.
  assert_close(&[info_nce(&z3, &t3, 2, scale, &positive, &[false; 9])], &[0.0], 1e-15);
}

#[test]
fn info_nce_unique_adds_ln_count_to_each_unique_text() {
  // The three readings against U = 2 unique texts A, B; every text a candidate of every anchor.
  // A has 2 readings and B 1, so row i's logits [s z_i . A + ln 2, s z_i . B + ln 1]:
  // rows 0, 1: [ln 3 + ln 2, 0] -> 6 / 7; row 2: [ln 2, ln 3] -> 3 / (2 + 3): the [B, B] value.
  let (z, _, _) = three_readings();
  let unique = [1.0, 0.0, 0.0, 1.0];
  let loss = info_nce_unique(
    &z,
    &unique,
    2,
    3.0_f64.ln(),
    &[0, 0, 1],
    &[true; 6],
    &[2, 1, 2, 1, 2, 1],
  );
  let want = (2.0 * (7.0_f64 / 6.0).ln() + (5.0_f64 / 3.0).ln()) / 3.0;

  assert_close(&[loss], &[want], 1e-15);
}

#[test]
fn vicreg_uses_the_biased_variance_and_the_unbiased_covariance() {
  // Rows [0, 0], [1, 1]: each variance (1/4 + 1/4) / 2 = 1/4 (unbiased would be 1/2), so L_var = 1 - sqrt(0.2501).
  // Cov_01 = (1/4 + 1/4) / (2 - 1) = 1/2; L_cov = (2 * (1/2)^2) / 2 = 1/4.
  let (var, cov) = vicreg(&[0.0, 0.0, 1.0, 1.0], 2);

  assert_close(&[var, cov], &[1.0 - 0.2501_f64.sqrt(), 0.25], 1e-15);

  // One column 0, 1, 2: biased variance 2/3, so L_var = 1 - sqrt(2/3 + 1e-4) (unbiased, 1, would hinge to 0).
  let (var, cov) = vicreg(&[0.0, 1.0, 2.0], 1);

  assert_close(&[var, cov], &[1.0 - (2.0_f64 / 3.0 + 1e-4).sqrt(), 0.0], 1e-15);

  // Columns [1, -1, 1, -1] and [0, 0, 2, 2]: variances 1 (hinge 0), centred products -1 + 1 + 1 - 1 = 0.
  assert_eq!(vicreg(&[1.0, 0.0, -1.0, 0.0, 1.0, 2.0, -1.0, 2.0], 2), (0.0, 0.0));
  assert_eq!(vicreg(&[5.0, 7.0], 2), (0.0, 0.0), "one row has no spread to measure");
}

#[test]
fn clip_scale_uses_the_norm_over_every_tensor_together() {
  // Norms per tensor 3, 4 and 12 would each pass a clip of 12; together they are sqrt(9 + 16 + 144) = 13.
  let grads: [&[f64]; 3] = [&[3.0], &[4.0], &[12.0, 0.0]];

  assert_close(&[clip_scale(&grads, 12.0)], &[12.0 / (13.0 + 1e-6)], 1e-15);
  assert_close(&[clip_scale(&grads, 20.0), clip_scale(&[], 1.0)], &[1.0, 1.0], 0.0);
}
