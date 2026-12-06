//! The linear and convolution references against cases worked by hand.

use the_kernels::oracle::{Counter, conv1d, linear};

use crate::common::assert_close;

#[test]
fn linear_maps_each_row_through_a_weight_stored_out_by_in() {
  // x = [[1, 2], [-1, 0.5]]; weight rows (outputs) [1, 0], [0, 1], [1, 1]; bias [0.5, -1, 0].
  // Row 0: [1 + 0.5, 2 - 1, 1 + 2] = [1.5, 1, 3]. Row 1: [-1 + 0.5, 0.5 - 1, -1 + 0.5] = [-0.5, -0.5, -0.5].
  let mut count = Counter::default();
  let y = linear(
    &[1.0, 2.0, -1.0, 0.5],
    2,
    &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    Some(&[0.5, -1.0, 0.0]),
    &mut count,
  );

  assert_close(&y, &[1.5, 1.0, 3.0, -0.5, -0.5, -0.5], 0.0);
  assert_eq!(
    count,
    Counter {
      macs: 2 * 2 * 3,
      elementwise: 0
    }
  );
}

#[test]
fn conv1d_reads_samples_forward_with_a_channel_major_kernel_and_no_padding() {
  // Two windows of t = 3 samples, c = 2 channels; the second window is the first doubled.
  // Window 0 samples (ch0, ch1): (1, 10), (2, 20), (3, 30).
  // Kernel [out = 2, c = 2, k = 2]: out 0 = ch0 taps [1, 1], ch1 taps [0.1, 0]; out 1 = ch0 taps [1, 0], ch1 [0, 0].
  // Bias [0, 0.5], stride 1, so n = (3 - 2) / 1 + 1 = 2 tokens and no padding on either side.
  // Token 0: out 0 = (1 * 1 + 1 * 2) + (0.1 * 10 + 0 * 20) = 4; out 1 = 1 * 1 + 0.5 = 1.5 (a flip would read 2).
  // Token 1: out 0 = (2 + 3) + 0.1 * 20 = 7; out 1 = 2 + 0.5 = 2.5.
  // Window 1, doubled: out 0 doubles to 8 and 14; out 1 is 2 + 0.5 = 2.5 and 4 + 0.5 = 4.5.
  let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 2.0, 20.0, 4.0, 40.0, 6.0, 60.0];
  let kernel = [1.0, 1.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0];
  let mut count = Counter::default();
  let y = conv1d(&x, [2, 3, 2], &kernel, &[0.0, 0.5], 1, &mut count);

  assert_close(&y, &[4.0, 1.5, 7.0, 2.5, 8.0, 2.5, 14.0, 4.5], 1e-15);
  assert_eq!(
    count,
    Counter {
      macs: 2 * 2 * 2 * 2 * 2,
      elementwise: 0
    }
  );
}

#[test]
fn conv1d_over_four_n_plus_21_samples_gives_n_tokens_and_a_short_window_none() {
  // k = 25, stride 4: (4 n + 21 - 25) / 4 + 1 = n. A window of 24 samples is shorter than the kernel.
  let kernel = vec![0.0; 25];

  for n in [1, 2, 31, 80] {
    let t = 4 * n + 21;
    let y = conv1d(&vec![0.0; t], [1, t, 1], &kernel, &[0.0], 4, &mut Counter::default());

    assert_eq!(y.len(), n, "t = {t}");
  }

  assert_eq!(
    conv1d(&[0.0; 24], [1, 24, 1], &kernel, &[0.0], 4, &mut Counter::default()),
    Vec::<f64>::new()
  );
}
