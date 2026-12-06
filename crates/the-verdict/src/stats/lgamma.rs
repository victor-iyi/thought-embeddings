//! `lgamma`: a port of the standard library's `math.lgamma` (`CPython`), so [`binomial_tail`](super::binomial_tail)
//! is the same to the last bit on every platform.

/// Terms in the Lanczos sum.
const LANCZOS_N: usize = 13;

/// The Lanczos parameter `g`.
#[expect(clippy::excessive_precision, reason = "the constant as `CPython` spells it")]
const LANCZOS_G: f64 = 6.024_680_040_776_729_583_740_234_375;

/// Numerator coefficients of the Lanczos rational function.
#[expect(clippy::excessive_precision, reason = "the coefficients as `CPython` spells them")]
const LANCZOS_NUM: [f64; LANCZOS_N] = [
  23_531_376_880.410_759_688_572_007_674_451_636_754_734_846_804_940,
  42_919_803_642.649_098_768_957_899_047_001_988_850_926_355_848_959,
  35_711_959_237.355_668_049_440_185_451_547_166_705_960_488_635_843,
  17_921_034_426.037_209_699_919_755_754_458_931_112_671_403_265_390,
  6_039_542_586.352_028_005_064_291_644_307_297_921_069_938_842_070_8,
  1_439_720_407.311_721_673_663_223_072_794_912_393_971_548_578_677_2,
  248_874_557.862_054_156_511_460_386_413_229_423_216_321_251_278_01,
  31_426_415.585_400_194_380_614_231_628_318_205_362_874_684_987_640,
  2_876_370.628_935_372_441_225_409_051_620_849_613_599_114_537_876_8,
  186_056.265_395_223_495_040_294_989_716_045_699_282_207_842_363_28,
  8_071.672_002_365_816_210_638_002_902_272_250_613_821_851_632_502_4,
  210.824_277_751_579_345_872_509_733_920_713_362_711_669_695_802_91,
  2.506_628_274_631_000_270_164_908_177_133_837_338_626_431_079_340_8,
];

/// Denominator coefficients: the expansion of `x (x + 1) ... (x + 11)`.
const LANCZOS_DEN: [f64; LANCZOS_N] = [
  0.0,
  39_916_800.0,
  120_543_840.0,
  150_917_976.0,
  105_258_076.0,
  45_995_730.0,
  13_339_535.0,
  2_637_558.0,
  357_423.0,
  32_670.0,
  1_925.0,
  66.0,
  1.0,
];

/// The Lanczos rational sum at `x > 0`, by Horner's rule in `x` below 5 (each step one fused multiply-add) and in
/// `1/x` above.
fn lanczos_sum(x: f64) -> f64 {
  let (mut num, mut den) = (0.0_f64, 0.0_f64);

  if x < 5.0 {
    for index in (0..LANCZOS_N).rev() {
      num = num.mul_add(x, LANCZOS_NUM[index]);
      den = den.mul_add(x, LANCZOS_DEN[index]);
    }
  } else {
    for index in 0..LANCZOS_N {
      num = num / x + LANCZOS_NUM[index];
      den = den / x + LANCZOS_DEN[index];
    }
  }

  num / den
}

/// The natural log of `|Gamma(x)|`, by `CPython`'s algorithm (`math.lgamma`): exact zeros at 1 and 2, `+inf` at the
/// poles, and the Lanczos approximation elsewhere, with the reflection formula for negative `x`.
///
/// # Examples
///
/// ```
/// use the_verdict::lgamma;
///
/// assert_eq!(lgamma(1.0), 0.0);
/// assert_eq!(lgamma(2.0), 0.0);
/// assert!((lgamma(5.0) - 24f64.ln()).abs() < 1e-14);
/// assert_eq!(lgamma(0.0), f64::INFINITY);
/// ```
#[must_use]
pub fn lgamma(x: f64) -> f64 {
  if !x.is_finite() {
    // lgamma(nan) = nan, lgamma(+-inf) = +inf.
    return if x.is_nan() { x } else { f64::INFINITY };
  }

  // Integers up to 2: zero at 1 and 2, poles at 0 and below.
  if x.floor().to_bits() == x.to_bits() && x <= 2.0 {
    return if x <= 0.0 { f64::INFINITY } else { 0.0 };
  }

  let absx = x.abs();

  // Tiny arguments: lgamma(x) ~ -log|x|.
  if absx < 1e-20 {
    return -absx.ln();
  }

  // `(absx + g) - 0.5` is evaluated in that order, and the product is fused into the sum, as `CPython` built by clang
  // (which contracts `a * b + c` into one fused multiply-add) computes it.
  let r = lanczos_sum(absx).ln() - LANCZOS_G;
  let mut r = (absx - 0.5).mul_add((absx + LANCZOS_G - 0.5).ln() - 1.0, r);

  if x < 0.0 {
    // Reflection: Gamma(-x) Gamma(x) = -pi / (x sin(pi x)).
    r = std::f64::consts::PI.ln() - sin_pi(absx).abs().ln() - absx.ln() - r;
  }

  r
}

/// `sin(pi x)` for finite `x`, reduced to `[0, 2)` first so large arguments stay accurate (`CPython`'s `m_sinpi`).
fn sin_pi(x: f64) -> f64 {
  let y = x.abs() % 2.0;
  let n = (2.0 * y).round();

  #[expect(clippy::cast_possible_truncation, reason = "n is 0, 1, 2, 3 or 4")]
  let quadrant = n as i64;
  let pi = std::f64::consts::PI;

  let r = match quadrant {
    0 => (pi * y).sin(),
    1 => (pi * (y - 0.5)).cos(),
    2 => (pi * (1.0 - y)).sin(),
    3 => -(pi * (y - 1.5)).cos(),
    _ => (pi * (y - 2.0)).sin(),
  };

  1f64.copysign(x) * r
}
