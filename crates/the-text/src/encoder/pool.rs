//! Pooling: the token vectors of each row become one vector, then optionally unit length.

use burn::tensor::{FloatDType, Int, Tensor};
use the_hub::source::{Pooling, PoolingKind};

use crate::TextError;
use crate::statics::NORM_FLOOR;

// Sentence-transformers clamps the token count from below by this before dividing; a row always has a real token,
// so it only matters for a row that has none.
/// The smallest token count a masked mean divides by.
const COUNT_FLOOR: f64 = 1e-9;

/// One vector per row of `hidden` `[rows, seq, width]` under `mask` `[rows, seq]` (1 for a real token).
///
/// The masked mean sums the real tokens and divides by their count; `Cls` takes the first token; `Max` takes the
/// largest value per dimension over the real tokens. With `normalize`, each vector is divided by its length, held
/// at least at [`NORM_FLOOR`] as `F.normalize` does.
#[must_use]
pub fn pool(hidden: Tensor<3>, mask: Tensor<2, Int>, pooling: Pooling) -> Tensor<2> {
  let [rows, _, width] = hidden.dims();
  let dtype = FloatDType::from(hidden.dtype());
  let weights = mask.clone().float().cast(dtype).unsqueeze_dim::<3>(2);

  let pooled = match pooling.kind {
    PoolingKind::MaskedMean => {
      let sum = (hidden * weights.clone()).sum_dim(1).reshape([rows, width]);
      let count = weights.sum_dim(1).reshape([rows, 1]).clamp_min(COUNT_FLOOR);

      sum / count
    }
    PoolingKind::Cls => hidden.narrow(1, 0, 1).reshape([rows, width]),
    PoolingKind::Max => {
      let padding = mask.equal_elem(0).unsqueeze_dim::<3>(2).expand(hidden.dims());

      hidden
        .mask_fill(padding, f64::NEG_INFINITY)
        .max_dim(1)
        .reshape([rows, width])
    }
  };

  if pooling.normalize {
    let norm = pooled.clone().powi_scalar(2).sum_dim(1).sqrt().clamp_min(NORM_FLOOR);

    pooled / norm
  } else {
    pooled
  }
}

/// The values of `tensor` widened to f64, in row-major order, whatever its float dtype.
///
/// # Errors
///
/// [`TextError::Shape`] when the tensor's data cannot be read back.
pub fn to_f64<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f64>, TextError> {
  tensor
    .into_data()
    .convert::<f64>()
    .try_into_vec::<f64>()
    .map_err(|error| TextError::Shape(format!("{error:?}")))
}

/// The values of `tensor` as f32, in row-major order, whatever its float dtype.
///
/// # Errors
///
/// [`TextError::Shape`] when the tensor's data cannot be read back.
pub fn to_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, TextError> {
  tensor
    .into_data()
    .convert::<f32>()
    .try_into_vec::<f32>()
    .map_err(|error| TextError::Shape(format!("{error:?}")))
}
