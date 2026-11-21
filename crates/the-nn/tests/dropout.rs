//! A dropout mask is a function of (seed, update, site, row, element): equal on a second call, different across
//! updates, the same in any tile and any chunk; host and device masks are bit-equal.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use burn::tensor::{Device, Tensor, TensorData};
use the_compute::counter::{draw, lowbias32, stream};
use the_nn::dropout::{
  DropCx, Group, HashDropout, HostMasks, MaskSource, Mode, device_mask, host_mask, row_key, threshold, upload_keys,
};

/// The host mask of `rows` as booleans.
fn host(seed: u64, site: u32, update: u64, rows: &[u32], per_row: usize, rate: f64) -> Vec<bool> {
  let mut bytes = vec![0_u8; rows.len() * per_row];
  host_mask(seed, site, update, rows, per_row, rate, &mut bytes);

  bytes.iter().map(|byte| *byte == 1).collect()
}

/// The device mask of `rows` as booleans, row-major.
fn device(seed: u64, site: u32, update: u64, rows: &[u32], shape: [usize; 2], rate: f64) -> Vec<bool> {
  let keys = upload_keys(rows, &Device::flex());

  device_mask(seed, site, update, &keys, shape, rate)
    .into_data()
    .try_to_vec()
    .expect("bool data")
}

/// Reads a float tensor back.
fn floats<const D: usize>(x: Tensor<D>) -> Vec<f32> {
  x.into_data().try_to_vec().expect("f32 data")
}

#[test]
fn host_and_device_masks_are_bit_equal() {
  let rows = [0, 1, 7, 65_535, 65_536, 1 << 31, (1 << 31) + 5, u32::MAX - 1, u32::MAX];
  let cases = [
    (0_u64, 0_u32, 0_u64, [1, 1], 0.1),
    (7, 3, 1, [31, 64], 0.1),
    (u64::MAX, 12, 4_000_000_000, [5, 17], 0.5),
    (0x9e37_79b9_7f4a_7c15, 1, 9, [1, 256], 0.9),
    (42, 2, 3, [8, 8], 0.0),
    (42, 2, 3, [3, 4], 0.999_999),
  ];

  for (seed, site, update, shape, rate) in cases {
    let want = host(seed, site, update, &rows, shape[0] * shape[1], rate);
    let got = device(seed, site, update, &rows, shape, rate);

    assert_eq!(
      got, want,
      "seed {seed} site {site} update {update} shape {shape:?} rate {rate}"
    );
  }
}

#[test]
fn the_mask_is_the_formula_of_seed_update_site_row_and_element() {
  let (seed, site, update, row, rate) = (2026_u64, 5_u32, 77_u64, 1234_u32, 0.3);
  let mut bytes = vec![0_u8; 50];
  host_mask(seed, site, update, &[row], 50, rate, &mut bytes);

  // Written out from the definition, apart from the module's helpers.
  let site_seed = draw(seed, stream::DROPOUT_SITE, u64::from(site));
  let key = draw(site_seed, stream::DROPOUT, (update << 32) + u64::from(row)) & 0xFFFF_FFFF;
  let cut = (rate * 4_294_967_296.0_f64).round();
  for (element, byte) in (0_u64..).zip(&bytes) {
    let mixed = lowbias32(u32::try_from((key + element * 0x9E37_79B9) & 0xFFFF_FFFF).expect("32 bits"));

    assert_eq!(*byte == 1, f64::from(mixed) >= cut, "element {element}");
  }

  assert_eq!(u64::from(row_key(seed, site, update, row)), key);
  assert_eq!(f64::from(u32::try_from(threshold(rate)).expect("below 2^32")), cut);
}

#[test]
fn a_mask_is_equal_on_a_second_call_and_differs_across_updates_sites_and_seeds() {
  let rows = [3, 4, 5];
  let first = host(1, 2, 3, &rows, 512, 0.1);

  assert_eq!(host(1, 2, 3, &rows, 512, 0.1), first, "a second call");
  for other in [
    host(1, 2, 4, &rows, 512, 0.1),
    host(1, 3, 3, &rows, 512, 0.1),
    host(2, 2, 3, &rows, 512, 0.1),
  ] {
    assert_ne!(other, first, "another update, site or seed");
  }
}

#[test]
fn neighbouring_seeds_do_not_share_masks_across_sites() {
  let rows = [0, 1, 2];

  // Run 0 at site 1 against run 1 at site 0, and so on: each pair has the same `seed ^ site`, so a key that mixed
  // the two with XOR would give both the same masks.
  for (seed, site) in [(0_u64, 1_u32), (2, 3), (6, 7)] {
    for update in [0, 1, 9] {
      assert_ne!(
        host(seed, site, update, &rows, 256, 0.5),
        host(seed ^ 1, site ^ 1, update, &rows, 256, 0.5),
        "seed {seed} site {site} update {update}"
      );
    }
  }
}

#[test]
fn a_rows_mask_is_the_same_in_any_tile_and_any_chunk() {
  let (width, short, long) = (16, 5, 9);
  let whole = host(9, 1, 2, &[10, 20, 30, 40], short * width, 0.25);

  // Two chunks of two rows, in another order.
  let back = host(9, 1, 2, &[30, 40], short * width, 0.25);
  let front = host(9, 1, 2, &[10, 20], short * width, 0.25);
  assert_eq!([front, back].concat(), whole);

  // Row 20 in a tile of longer windows: its first `short` tokens keep the same elements.
  let longer = host(9, 1, 2, &[99, 20], long * width, 0.25);
  assert_eq!(
    longer[long * width..long * width + short * width],
    whole[short * width..2 * short * width]
  );
}

#[test]
fn the_keep_rate_is_one_minus_the_rate() {
  let rows: Vec<u32> = (0..64).collect();
  let mask = host(5, 0, 1, &rows, 4096, 0.1);

  #[expect(clippy::cast_precision_loss, reason = "counts below 2^20")]
  let kept = mask.iter().filter(|keep| **keep).count() as f64 / mask.len() as f64;

  // 262,144 draws: the standard error of the kept fraction is about 0.0006.
  assert!((kept - 0.9).abs() < 0.003, "kept {kept}");
}

#[test]
fn hash_dropout_drops_the_masks_elements_and_scales_the_rest() {
  let device = Device::flex();
  let (rows, tokens, width) = (3_usize, 4_usize, 8_usize);
  let ids = [11_u32, 12, 13];
  let keys = upload_keys(&ids, &device);
  let x = Tensor::<3>::ones([rows, tokens, width], &device);
  let dropout = HashDropout::new(4, 0.5).expect("a valid rate");
  let source = MaskSource::Device;
  let cx = DropCx {
    mode: Mode::Train,
    seed: 3,
    update: 8,
    keys: &keys,
    source: &source,
    group: Group::Tile(0),
  };

  let got = floats(dropout.forward(x.clone(), &cx));
  let want: Vec<f32> = host(3, 4, 8, &ids, tokens * width, 0.5)
    .iter()
    .map(|keep| if *keep { 2.0 } else { 0.0 })
    .collect();
  assert_eq!(got, want);

  let evaluate = DropCx {
    mode: Mode::Evaluate,
    ..cx
  };
  assert_eq!(floats(dropout.forward(x, &evaluate)), vec![1.0; rows * tokens * width]);
}

#[test]
fn host_and_device_sources_give_the_same_output() {
  let device = Device::flex();
  let ids = [5_u32, 6];
  let keys = upload_keys(&ids, &device);
  let x = Tensor::<2>::from_data(
    TensorData::new((0_u16..2 * 24).map(f32::from).collect::<Vec<f32>>(), [2, 24]),
    &device,
  );
  let dropout = HashDropout::new(9, 0.1).expect("a valid rate");
  let mut bytes = vec![0_u8; 2 * 24];
  host_mask(1, 9, 2, &ids, 24, 0.1, &mut bytes);

  let mut masks = HostMasks::new();
  masks
    .upload(Group::Readings, 9, bytes, [2, 24], &device)
    .expect("one byte per element");
  let host_source = MaskSource::Host(masks);
  let device_source = MaskSource::Device;
  let cx = |source| DropCx {
    mode: Mode::Train,
    seed: 1,
    update: 2,
    keys: &keys,
    source,
    group: Group::Readings,
  };

  let from_host = floats(dropout.forward(x.clone(), &cx(&host_source)));
  let from_device = floats(dropout.forward(x.clone(), &cx(&device_source)));
  assert_eq!(from_host, from_device);

  let MaskSource::Host(held) = &host_source else {
    unreachable!("built as a host source")
  };
  assert_eq!(held.fallbacks(), 0, "the feed's mask was used");

  // A group the feed made no mask for falls back to the device, with the same bits, and is counted.
  let other = DropCx {
    group: Group::Tile(3),
    ..cx(&host_source)
  };
  assert_eq!(floats(dropout.forward(x, &other)), from_device);
  assert_eq!(held.fallbacks(), 1, "one site built its mask on the device");
}

#[test]
fn bad_rates_and_byte_counts_are_refused() {
  for rate in [-0.1, 1.0, f64::NAN] {
    assert!(HashDropout::new(0, rate).is_err(), "rate {rate}");
  }

  let mut masks = HostMasks::new();
  assert!(
    masks
      .upload(Group::Readings, 0, vec![1; 5], [2, 3], &Device::flex())
      .is_err()
  );
  assert!(masks.is_empty());
}
