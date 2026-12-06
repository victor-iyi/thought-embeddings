//! The audited tensor helpers: the only full reduction and the only index builder model code may use.
//!
//! A full `Tensor::sum` reduces in an order that differs between backends and even between processes on one GPU, so
//! weights trained with it end on different bytes; a reduction along one axis does not. A long `arange` on a fused
//! backend is slow to build, so indices come from one short range broadcast across rows.

use burn::tensor::{Bool, Int, Tensor};

/// The sum of every element of `x`, as a one-element tensor: `x` flattened, then summed along its only axis.
///
/// The one reduction to a scalar that model, loss and clipping code may use; `Tensor::sum` is refused by the lints.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let x = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
///
/// let total: Vec<f32> = the_compute::ops::sum_all(x).into_data().try_to_vec().expect("f32 data");
/// assert_eq!(total, [10.0]);
/// ```
#[must_use]
pub fn sum_all<const D: usize>(x: Tensor<D>) -> Tensor<1> {
  let elements: usize = x.dims().iter().product();

  x.reshape([elements]).sum_dim(0)
}

/// For each row `r`, the indices `offset + start[r] + j` for `j` in `0..width`, with `pad_row` where `j >= len[r]`,
/// and the mask of the real ones (`j < len[r]`).
///
/// Built from one range of `width` elements broadcast over the rows, never from an `arange` as long as the output.
/// `start` and `len` have one entry per row; both outputs are `[rows, width]`.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Device, Int, Tensor};
///
/// let device = Device::flex();
/// let start = Tensor::<1, Int>::from_ints([0, 5], &device);
/// let len = Tensor::<1, Int>::from_ints([2, 3], &device);
///
/// let (index, real) = the_compute::ops::rows_index(start, len, 3, 10, -1);
///
/// let index: Vec<i64> = index.into_data().convert::<i64>().try_to_vec().expect("i64 data");
/// assert_eq!(index, [10, 11, -1, 15, 16, 17]);
/// let real: Vec<bool> = real.into_data().try_to_vec().expect("bool data");
/// assert_eq!(real, [true, true, false, true, true, true]);
/// ```
#[must_use]
pub fn rows_index(
  start: Tensor<1, Int>,
  len: Tensor<1, Int>,
  width: usize,
  offset: i64,
  pad_row: i64,
) -> (Tensor<2, Int>, Tensor<2, Bool>) {
  let device = start.device();
  let [rows] = start.dims();
  let shape = [rows, width];

  #[expect(
    clippy::cast_possible_wrap,
    reason = "a row's width is a count of tokens, far below 2^63"
  )]
  let columns = Tensor::<1, Int>::arange(0..width as i64, &device)
    .unsqueeze_dim::<2>(0)
    .expand(shape);

  let real = columns.clone().lower(len.unsqueeze_dim::<2>(1).expand(shape));
  let index = (columns + start.unsqueeze_dim::<2>(1).expand(shape))
    .add_scalar(offset)
    .mask_fill(real.clone().bool_not(), pad_row);

  (index, real)
}
