//! A device mask built over held element-step tables writes the host mask's bits and uploads each table once, and
//! the public `device_mask` gives the held form's bits.

use burn::tensor::{Bool, Device, Tensor};

use super::device::held_mask;
use super::*;

/// Row ids, the top of both halves of a 32-bit id among them.
const ROWS: [u32; 5] = [0, 3, 1 << 31, u32::MAX, 17];

/// The seeds, sites and updates every mask is drawn under.
const SEEDS: [u64; 2] = [0, 7];
const SITES: [u32; 3] = [0, 1, 9];
const UPDATES: [u64; 2] = [0, (1 << 33) + 5];

/// The `[outer, width]` shapes of the rows' slices.
const SHAPES: [[usize; 2]; 4] = [[1, 1], [1, 6], [29, 8], [3, 1]];

/// The rate every mask drops at.
const RATE: f64 = 0.25;

/// A device mask as one flag per element, row-major.
fn flags(mask: Tensor<3, Bool>) -> Vec<bool> {
  mask.into_data().try_to_vec().expect("bool data")
}

#[test]
fn held_step_tables_give_the_bits_host_mask_writes() {
  let device = Device::flex();
  let keys = upload_keys(&ROWS, &device);
  let constants = Constants::new();

  for seed in SEEDS {
    for site in SITES {
      for update in UPDATES {
        for [outer, width] in SHAPES {
          let per_row = outer * width;
          let mut bytes = vec![0_u8; ROWS.len() * per_row];
          host_mask(seed, site, update, &ROWS, per_row, RATE, &mut bytes);
          let want: Vec<bool> = bytes.iter().map(|byte| *byte == 1).collect();

          let first = flags(held_mask(&constants, seed, site, update, &keys, [outer, width], RATE));
          let uploads = constants.uploads();
          let again = flags(held_mask(&constants, seed, site, update, &keys, [outer, width], RATE));

          assert_eq!(
            first, want,
            "seed {seed} site {site} update {update} shape {outer} x {width}"
          );
          assert_eq!(again, want, "asked again");
          assert_eq!(constants.uploads(), uploads, "a shape asked again uploads nothing");
        }
      }
    }
  }

  // Keys (count, multiple): [1, 1] -> (1, 1); [1, 6] -> (1, 6), (6, 1); [29, 8] -> (29, 8), (8, 1); [3, 1] -> (3, 1),
  // and its inner (1, 1) is held already. Six pairs of limbs, two uploads each.
  assert_eq!(constants.held(), 6);
  assert_eq!(constants.uploads(), 12);
}

#[test]
fn the_public_device_mask_is_unchanged() {
  let device = Device::flex();
  let keys = upload_keys(&ROWS, &device);
  let constants = Constants::new();

  for seed in SEEDS {
    for site in SITES {
      for update in UPDATES {
        for shape in SHAPES {
          let public = flags(device_mask(seed, site, update, &keys, shape, RATE));
          let held = flags(held_mask(&constants, seed, site, update, &keys, shape, RATE));

          assert_eq!(public, held, "seed {seed} site {site} update {update} shape {shape:?}");
        }
      }
    }
  }
}
