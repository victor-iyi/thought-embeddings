//! The tally of work a reference operation does: multiply-adds and element operations.

/// Counts multiply-adds and element operations of the reference.
///
/// A multiply-add (MAC) is one multiply and one add of a matrix product, a convolution or an attention product: two
/// FLOPs. Every other per-element step a model's cost counts (a norm, an activation, a softmax, the weighting of an
/// attentive pool) adds one element operation per element it writes. Bias additions, the attention scale and the
/// rotary rotation are counted by neither, as the closed forms leave them out.
///
/// The counts are of the dense work: a masked key or token is computed and then discarded, as the model computes it,
/// so a count depends on shapes alone, never on a mask.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, linear};
///
/// let mut count = Counter::default();
/// let y = linear(&[1.0, 2.0], 1, &[3.0, 4.0], None, &mut count);
///
/// assert_eq!(y, [11.0]);
/// assert_eq!(count, Counter { macs: 2, elementwise: 0 });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counter {
  /// Multiply-adds of matrix products, convolutions and attention products.
  pub macs: u64,
  /// Element operations of norms, activations, softmaxes and pool weightings.
  pub elementwise: u64,
}

impl Counter {
  /// Adds `macs` multiply-adds.
  pub(crate) fn mac(&mut self, macs: usize) {
    self.macs += macs as u64;
  }

  /// Adds `elements` element operations.
  pub(crate) fn element(&mut self, elements: usize) {
    self.elementwise += elements as u64;
  }
}

impl std::ops::Add for Counter {
  type Output = Self;

  fn add(self, other: Self) -> Self {
    Self {
      macs: self.macs + other.macs,
      elementwise: self.elementwise + other.elementwise,
    }
  }
}

impl std::ops::AddAssign for Counter {
  fn add_assign(&mut self, other: Self) {
    *self = *self + other;
  }
}
