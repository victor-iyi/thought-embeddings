//! Each counter against its closed form on random shapes.

use proptest::prelude::*;
use the_kernels::oracle::{
  Counter, attention, attentive_pool, conv1d, gelu, info_nce, info_nce_unique, layer_norm, linear, rotary,
};
use the_store::counter::draw;

use crate::common::{unit_draw, values};

/// Weights of one pre-norm block of width `d` with feed-forward width `f`, from `seed`.
struct Block {
  /// The width.
  d: usize,
  /// The heads.
  heads: usize,
  /// The q, k, v and o maps, each `[d, d]` with a bias.
  maps: [(Vec<f64>, Vec<f64>); 4],
  /// The two feed-forward maps, `[f, d]` and `[d, f]`, with biases.
  feed: [(Vec<f64>, Vec<f64>); 2],
}

impl Block {
  /// Small random weights, so the softmax stays finite.
  fn new(d: usize, f: usize, heads: usize, seed: u64) -> Self {
    let small = |s: u64, len: usize| values(s, len).into_iter().map(|v| v * 0.05).collect::<Vec<_>>();
    let map = |s: u64, out: usize, inp: usize| (small(s, out * inp), small(s + 1000, out));

    Self {
      d,
      heads,
      maps: [
        map(seed, d, d),
        map(seed + 1, d, d),
        map(seed + 2, d, d),
        map(seed + 3, d, d),
      ],
      feed: [map(seed + 4, f, d), map(seed + 5, d, f)],
    }
  }

  /// The pre-norm rotary block over `n` tokens: attention, then the feed-forward, each with a residual.
  fn forward(&self, x: &[f64], positions: &[f64], valid: &[bool], count: &mut Counter) -> Vec<f64> {
    let (n, d) = (valid.len(), self.d);
    let (ones, zeros) = (vec![1.0; d], vec![0.0; d]);
    let shape = [n, self.heads, d / self.heads];
    let map = |input: &[f64], (w, b): &(Vec<f64>, Vec<f64>), count: &mut Counter| linear(input, n, w, Some(b), count);

    let h = layer_norm(x, d, &ones, &zeros, 1e-5, count);
    let q = rotary(&map(&h, &self.maps[0], count), shape, positions);
    let k = rotary(&map(&h, &self.maps[1], count), shape, positions);
    let v = map(&h, &self.maps[2], count);
    let a = map(&attention(&q, &k, &v, shape, valid, count), &self.maps[3], count);
    let x: Vec<f64> = x.iter().zip(&a).map(|(x, a)| x + a).collect();

    let h = layer_norm(&x, d, &ones, &zeros, 1e-5, count);
    let inner = gelu(&map(&h, &self.feed[0], count), count);
    let f = map(&inner, &self.feed[1], count);

    x.iter().zip(&f).map(|(x, f)| x + f).collect()
  }
}

/// `macs_block(n, d, F) = n (4 d^2 + 2 d F) + 2 n^2 d`.
fn macs_block(n: u64, d: u64, f: u64) -> u64 {
  n * (4 * d * d + 2 * d * f) + 2 * n * n * d
}

/// One window of `t` samples through the default encoder's per-window stages, returning the counter.
///
/// Projection `[t, 105] -> [t, 32]`; zero padding to `4n + 21` rows (10 before); the stem, GELU and layer norm to
/// `[n, 64]`; two blocks of width 64, feed-forward 256, 8 heads; a final layer norm; the pool; a map to 256.
fn window(t: usize) -> Counter {
  let (c, k, d, d_w) = (105, 32, 64, 256);
  let n = t.div_ceil(4);
  let mut count = Counter::default();

  let projected = linear(&values(1, t * c), t, &values(2, k * c), None, &mut count);
  let mut padded = vec![0.0; 10 * k];
  padded.extend(&projected);
  padded.resize((4 * n + 21) * k, 0.0);

  let stem = conv1d(
    &padded,
    [1, 4 * n + 21, k],
    &values(3, d * k * 25),
    &values(4, d),
    4,
    &mut count,
  );
  let stem = gelu(&stem, &mut count);
  let mut x = layer_norm(&stem, d, &[1.0; 64], &[0.0; 64], 1e-5, &mut count);

  assert_eq!(x.len(), n * d, "the stem gives n tokens");

  let positions: Vec<f64> = (0..n).map(|i| i as f64).collect();
  let valid = vec![true; n];

  for seed in [10, 20] {
    x = Block::new(d, 256, 8, seed).forward(&x, &positions, &valid, &mut count);
  }

  let x = layer_norm(&x, d, &[1.0; 64], &[0.0; 64], 1e-5, &mut count);
  let pooled = attentive_pool(&x, [n, d], &values(5, d), 0.0, &valid, &mut count);
  let _ = linear(&pooled, 1, &values(6, d_w * d), Some(&values(7, d_w)), &mut count);

  count
}

/// One reading of `l` words through the default encoder's per-reading stages, returning the counter.
///
/// Four blocks of width 256, feed-forward 1024, 8 heads; a final layer norm; the pool; the head 256 -> 512 -> 768.
fn reading(l: usize) -> Counter {
  let (d, p, d_e) = (256, 512, 768);
  let mut count = Counter::default();
  let positions: Vec<f64> = (0..l).map(|i| i as f64).collect();
  let valid = vec![true; l];
  let mut x = values(30, l * d);

  for seed in [40, 50, 60, 70] {
    x = Block::new(d, 1024, 8, seed).forward(&x, &positions, &valid, &mut count);
  }

  let x = layer_norm(&x, d, &vec![1.0; d], &vec![0.0; d], 1e-5, &mut count);
  let pooled = attentive_pool(&x, [l, d], &values(31, d), 0.0, &valid, &mut count);
  let hidden = gelu(
    &linear(&pooled, 1, &values(32, p * d), Some(&values(33, p)), &mut count),
    &mut count,
  );
  let _ = linear(&hidden, 1, &values(34, d_e * p), Some(&values(35, d_e)), &mut count);

  count
}

#[test]
fn the_counters_of_the_default_encoder_equal_its_worked_multiply_adds() {
  // Per window at C = 105: projection C K T, stem K k d_t n, 2 macs_block(n, 64, 256), pool n d_t + d_t d_w.
  // Per reading: 4 macs_block(L, 256, 1024), pool L d_w, head d_w p + p d_e.
  for (t, want) in [(121, 5_305_568), (318, 14_688_704), (770, 41_005_952)] {
    assert_eq!(window(t).macs, want, "window of {t} samples");
  }

  for (l, want) in [(11, 35_377_920), (28, 90_217_472), (37, 119_729_408)] {
    assert_eq!(reading(l).macs, want, "reading of {l} words");
  }
}

proptest! {
  #![proptest_config(ProptestConfig::with_cases(64))]

  #[test]
  fn linear_counts_rows_times_in_times_out(rows in 0_usize..5, inp in 1_usize..6, out in 1_usize..6) {
    let mut count = Counter::default();
    let y = linear(&values(1, rows * inp), rows, &values(2, out * inp), Some(&values(3, out)), &mut count);

    prop_assert_eq!(y.len(), rows * out);
    prop_assert_eq!(count, Counter { macs: (rows * inp * out) as u64, elementwise: 0 });
  }

  #[test]
  fn conv1d_counts_windows_tokens_outputs_channels_and_taps(
    w in 0_usize..3, t in 0_usize..20, c in 1_usize..4, out in 1_usize..4, k in 1_usize..6, stride in 1_usize..5,
  ) {
    let mut count = Counter::default();
    let y = conv1d(&values(1, w * t * c), [w, t, c], &values(2, out * c * k), &values(3, out), stride, &mut count);
    let n = if t >= k { (t - k) / stride + 1 } else { 0 };

    prop_assert_eq!(y.len(), w * n * out);
    prop_assert_eq!(count, Counter { macs: (w * n * out * c * k) as u64, elementwise: 0 });
  }

  #[test]
  fn norms_and_activations_count_one_element_operation_per_value(rows in 0_usize..5, width in 1_usize..8) {
    let mut count = Counter::default();
    let x = values(1, rows * width);
    let _ = layer_norm(&x, width, &vec![1.0; width], &vec![0.0; width], 1e-5, &mut count);
    let _ = gelu(&x, &mut count);

    prop_assert_eq!(count, Counter { macs: 0, elementwise: (2 * rows * width) as u64 });
  }

  #[test]
  fn attention_counts_two_n_squared_d_and_a_softmax_per_score(
    n in 0_usize..7, heads in 1_usize..4, dim in 1_usize..5, seed in 0_u64..1000,
  ) {
    let len = n * heads * dim;
    let valid: Vec<bool> = (0..n).map(|i| !draw(seed, 1, i as u64).is_multiple_of(3)).collect();
    let mut count = Counter::default();
    let y = attention(&values(seed, len), &values(seed + 1, len), &values(seed + 2, len), [n, heads, dim], &valid, &mut count);

    prop_assert!(y.iter().all(|v| v.is_finite()));
    prop_assert_eq!(count, Counter { macs: (2 * n * n * heads * dim) as u64, elementwise: (heads * n * n) as u64 });
  }

  #[test]
  fn attentive_pool_counts_n_d(n in 0_usize..7, d in 1_usize..6) {
    let mut count = Counter::default();
    let _ = attentive_pool(&values(1, n * d), [n, d], &values(2, d), 0.5, &vec![true; n], &mut count);

    prop_assert_eq!(count, Counter { macs: (n * d) as u64, elementwise: (n + n * d) as u64 });
  }

  #[test]
  fn a_block_built_from_the_oracle_counts_macs_block(
    n in 1_usize..9, heads in 1_usize..4, head_dim in 1_usize..5, f in 1_usize..12, seed in 0_u64..1000,
  ) {
    let d = heads * head_dim;
    let block = Block::new(d, f, heads, seed);
    let positions: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut count = Counter::default();
    let _ = block.forward(&values(seed, n * d), &positions, &vec![true; n], &mut count);
    let elementwise = 2 * n * d + heads * n * n + n * f;

    prop_assert_eq!(count, Counter { macs: macs_block(n as u64, d as u64, f as u64), elementwise: elementwise as u64 });
  }

  #[test]
  fn info_nce_equals_info_nce_unique_with_the_count_term(
    b in 1_usize..10, u in 1_usize..5, dim in 1_usize..5, seed in 0_u64..10_000,
  ) {
    let column: Vec<u32> = (0..b).map(|i| u32::try_from(draw(seed, 2, i as u64) % u as u64).unwrap_or(0)).collect();
    let real: Vec<bool> = (0..b).map(|i| i == 0 || !draw(seed, 3, i as u64).is_multiple_of(5)).collect();
    let chosen: Vec<bool> = (0..b * u).map(|i| draw(seed, 4, i as u64).is_multiple_of(2)).collect();
    let unit = |s: u64, rows: usize| -> Vec<f64> {
      let raw = values(s, rows * dim);

      raw.chunks_exact(dim).flat_map(|row| {
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);

        row.iter().map(move |v| v / norm)
      }).collect()
    };
    let z = unit(seed, b);
    let texts = unit(seed + 1, u);
    let t: Vec<f64> = column.iter().flat_map(|c| texts[*c as usize * dim..(*c as usize + 1) * dim].to_vec()).collect();
    let readers = |text: usize| (0..b).filter(|&j| real[j] && column[j] as usize == text).count();

    let mut positive = vec![false; b * b];
    let mut candidate = vec![false; b * b];
    let mut count = vec![0_u16; b * u];

    for i in (0..b).filter(|&i| real[i]) {
      for j in (0..b).filter(|&j| real[j]) {
        positive[i * b + j] = column[i] == column[j];
        candidate[i * b + j] = chosen[i * u + column[j] as usize];
      }

      for v in 0..u {
        if chosen[i * u + v] || v == column[i] as usize {
          count[i * u + v] = u16::try_from(readers(v)).unwrap_or(u16::MAX);
        }
      }
    }

    let scale = 1.0 + 19.0 * unit_draw(seed, 99);
    let full = info_nce(&z, &t, dim, scale, &positive, &candidate);
    let unique = info_nce_unique(&z, &texts, dim, scale, &column, &chosen, &count);

    prop_assert!(full.is_finite());
    prop_assert!((full - unique).abs() <= 1e-12 * full.abs().max(1.0), "[B, B] {} against [B, U] {}", full, unique);
  }
}
