//! The control arms a recipe can run instead of the real pairing of brain data and text: what a score must beat.

use serde::{Deserialize, Serialize};
use the_nn::model::Model;
use the_store::Closed;

// A control is keyed, so a control arm never shares a key with the arm it controls; `none` is left out of the keyed
// form, so every recipe written before controls existed keeps its key.
/// What a run pairs its targets with: the real pairing, or a control of it.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{Control, Recipe};
///
/// let base = Recipe::parse("[text]\nmodel = \"tiny-bert\"\n")?;
/// let shuffled = Recipe::parse("control = \"shuffled\"\n[text]\nmodel = \"tiny-bert\"\n")?;
///
/// assert_eq!(base.control, Control::None);
/// assert!(base.keyed().get("control").is_none(), "the real pairing adds nothing to the key");
/// assert_ne!(base.keyed(), shuffled.keyed());
/// # Ok::<(), the_train::recipe::RecipeError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Control {
  /// The real pairing.
  #[default]
  None,
  /// Every recorded sample replaced by keyed Gaussian noise of the same shape, in training and evaluation alike.
  Noise,
  /// The training role's targets permuted among its stimuli under a fixed seed; validation and test keep theirs.
  Shuffled,
}

impl Control {
  /// Whether this is the real pairing: what leaves the field out of the keyed form.
  #[must_use]
  pub const fn is_none(&self) -> bool {
    matches!(self, Self::None)
  }

  /// Sets what the control changes in `model`: the noise control replaces the windowed model's windows by noise;
  /// every other control leaves the model as it is. Called on every model a run builds or loads.
  pub fn apply_to(self, model: &mut Model) {
    if let Model::Windowed(windowed) = model {
      windowed.set_noise(self == Self::Noise);
    }
  }
}

/// The seed stream of the shuffled control's permutation, apart from every other draw of the run's seed.
pub const SHUFFLE_STREAM: u64 = 0x5348_5546_464c_4544;

/// `rows` permuted under `seed` (Fisher-Yates over a `SplitMix64` stream): the same order for the same seed and
/// count on any machine.
///
/// # Examples
///
/// ```
/// use the_train::recipe::shuffle;
///
/// let mut rows: Vec<u32> = (0..8).collect();
/// shuffle(&mut rows, 3);
///
/// let mut sorted = rows.clone();
/// sorted.sort_unstable();
/// assert_eq!(sorted, (0..8).collect::<Vec<_>>(), "a permutation");
/// assert_ne!(rows, sorted, "and not the identity, for this seed");
/// ```
pub fn shuffle<T>(rows: &mut [T], seed: u64) {
  let mut state = seed ^ SHUFFLE_STREAM;

  for last in (1..rows.len()).rev() {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);

    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;

    // `last + 1` is at most a slice length, far below 2^64, so the remainder is in range.
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the remainder is below `last + 1`, a usize"
    )]
    let pick = (z % (last as u64 + 1)) as usize;

    rows.swap(last, pick);
  }
}

/// `values` (`[rows, dim]` row-major) with the rows `moved` permuted among themselves under `seed` ([`shuffle`]); every
/// other row keeps its own: the shuffled control, whose training targets belong to other training stimuli.
///
/// # Examples
///
/// ```
/// use the_train::recipe::shuffle_rows;
///
/// let mut values = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
/// shuffle_rows(&mut values, 2, &[0, 2, 3], 3);
///
/// assert_eq!(values[2..4], [1.0, 1.0], "a row outside `moved` stays");
/// let mut firsts = [values[0], values[4], values[6]];
/// firsts.sort_by(f32::total_cmp);
/// assert_eq!(firsts, [0.0, 2.0, 3.0], "the moved rows are the same rows in another order");
/// ```
pub fn shuffle_rows(values: &mut [f32], dim: usize, moved: &[usize], seed: u64) {
  if dim == 0 {
    return;
  }

  let mut order = moved.to_vec();
  shuffle(&mut order, seed);

  let from: Vec<f32> = order
    .iter()
    .flat_map(|&row| values[row * dim..(row + 1) * dim].iter().copied())
    .collect();

  for (&row, vector) in moved.iter().zip(from.chunks_exact(dim)) {
    values[row * dim..(row + 1) * dim].copy_from_slice(vector);
  }
}
