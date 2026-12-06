//! Layer norm, the error function and GELU against cases worked by hand and tabulated values.

use the_kernels::oracle::{Counter, erf, erfc, gelu, layer_norm, normal_cdf};

use crate::common::assert_close;

#[test]
fn layer_norm_reduces_each_row_alone_with_biased_variance_and_eps_inside_the_root() {
  // eps = 1, gamma [1, 1, 1, 2], beta [0, 0, 0, 1].
  // Row [1, 2, 3, 4]: mean 2.5, variance (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25; root of 1.25 + 1 = 1.5.
  //   [-1.5, -0.5, 0.5, 1.5] / 1.5 = [-1, -1/3, 1/3, 1]; the last times 2 plus 1 is 3.
  // Row [0, 0, 0, 4]: mean 1, variance (1 + 1 + 1 + 9) / 4 = 3; root of 3 + 1 = 2.
  //   [-1, -1, -1, 3] / 2 = [-0.5, -0.5, -0.5, 1.5]; the last times 2 plus 1 is 4.
  let mut count = Counter::default();
  let x = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 4.0];
  let y = layer_norm(&x, 4, &[1.0, 1.0, 1.0, 2.0], &[0.0, 0.0, 0.0, 1.0], 1.0, &mut count);

  assert_close(&y, &[-1.0, -1.0 / 3.0, 1.0 / 3.0, 3.0, -0.5, -0.5, -0.5, 4.0], 1e-15);
  assert_eq!(
    count,
    Counter {
      macs: 0,
      elementwise: 8
    }
  );
}

// Reference values from tables of the error function and the normal distribution, to 17 significant digits.
// erf and erfc are held to 4 units in the last place. Phi(x) = erfc(-x / sqrt 2) / 2 is held to 8: rounding
// -x / sqrt 2 moves the argument by up to 1.1e-16 relative, which the tail amplifies by about 2 y^2 (9 at
// y = 3 / sqrt 2); the measured error there is 9.6e-16 (4.3 units). The test prints the largest error it sees.
#[test]
fn erf_erfc_and_the_normal_cdf_match_tabulated_values_in_both_branches_and_both_tails() {
  let error_table = [
    (0.5, 0.520_499_877_813_046_54),
    (1.0, 0.842_700_792_949_714_87),
    (2.0, 0.995_322_265_018_952_73),
  ];
  let complement_table = [
    (2.0, 4.677_734_981_047_265_8e-3),
    (3.0, 2.209_049_699_858_544_1e-5),
    (5.0, 1.537_459_794_428_034_9e-12),
    (10.0, 2.088_487_583_762_544_8e-45),
  ];
  let normal_table = [
    (1.0, 0.841_344_746_068_542_93),
    (2.0, 0.977_249_868_051_820_79),
    (-1.0, 0.158_655_253_931_457_05),
    (-3.0, 1.349_898_031_630_094_5e-3),
  ];
  let tables = [
    ("erf", erf as fn(f64) -> f64, &error_table[..], 4.0),
    ("erfc", erfc, &complement_table, 4.0),
    ("normal_cdf", normal_cdf, &normal_table, 8.0),
  ];

  for (name, function, table, units) in tables {
    let mut worst = 0.0_f64;

    for (x, want) in table {
      let error = ((function(*x) - want) / want).abs();

      worst = worst.max(error);
      assert!(
        error <= units * f64::EPSILON,
        "{name}({x}): got {}, want {want}, relative error {error:e}",
        function(*x)
      );
    }

    println!("{name}: largest relative error against the table {worst:e}");
  }

  let symmetric = [erf(-1.0), erf(0.0), erfc(-2.0)];

  assert_close(
    &symmetric,
    &[-0.842_700_792_949_714_87, 0.0, 2.0 - 4.677_734_981_047_265_8e-3],
    4.0 * f64::EPSILON,
  );
}

// Below 2 the complement is `1 - erf`, whose subtraction cancels digits as the value shrinks: about 5e-3 at 1.99, so
// the absolute error near 1e-16 of the series becomes a relative error near 1e-14. Values from a libm `erfc`.
#[test]
fn erfc_and_the_normal_cdf_near_the_series_limit_are_good_to_about_one_part_in_1e14() {
  let complement_table = [
    (0.5, 0.479_500_122_186_953_46),
    (1.5, 0.033_894_853_524_689_274),
    (1.9, 0.007_209_570_764_742_534),
    (1.99, 0.004_888_586_800_383_001_5),
  ];
  let normal_table = [(-2.5, 0.006_209_665_325_776_176), (-2.8, 0.002_555_130_330_427_937_9)];

  let mut worst = 0.0_f64;

  for (x, want) in complement_table {
    worst = worst.max(((erfc(x) - want) / want).abs());
  }

  for (x, want) in normal_table {
    worst = worst.max(((normal_cdf(x) - want) / want).abs());
  }

  println!("largest relative error of erfc and normal_cdf below the series limit {worst:e}");
  assert!(worst <= 1e-13, "relative error {worst:e}");
}

#[test]
fn gelu_is_x_times_the_normal_cdf_not_the_tanh_form() {
  // gelu(x) = x Phi(x): gelu(1) = Phi(1); gelu(-1) = -Phi(-1); gelu(2) = 2 Phi(2); gelu(0) = 0.
  // The tanh form gives 0.841192 at 1, off by 1.5e-4: far outside this bound.
  let mut count = Counter::default();
  let y = gelu(&[0.0, 1.0, -1.0, 2.0], &mut count);

  assert_close(
    &y,
    &[
      0.0,
      0.841_344_746_068_542_93,
      -0.158_655_253_931_457_05,
      1.954_499_736_103_641_6,
    ],
    4e-16,
  );
  assert_eq!(
    count,
    Counter {
      macs: 0,
      elementwise: 4
    }
  );
}
