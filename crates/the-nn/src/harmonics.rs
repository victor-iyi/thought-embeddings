//! The spherical-harmonic electrode basis: real harmonics of each channel's direction, computed on the host in f64.
//!
//! The basis is the oracle's own function, so it is the same bits on every machine (it uses no trigonometry), and a
//! model saves it with its weights rather than recomputing it from a table where it is loaded.

use burn::tensor::{Device, Tensor, TensorData};
use the_kernels::oracle::real_harmonics;

use crate::config::MAX_DEGREE;
use crate::error::NnError;

/// The errors of the `harmonics` module.
///
/// # Examples
///
/// ```
/// use the_nn::harmonics::HarmonicsError;
///
/// let error = HarmonicsError::Lengths { names: 3, positions: 2 };
///
/// assert_eq!(error.to_string(), "3 channel names but 2 positions; give one position per channel");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum HarmonicsError {
  /// The names and the positions are not one per channel.
  #[error("{names} channel names but {positions} positions; give one position per channel")]
  Lengths {
    /// Channel names given.
    names: usize,
    /// Positions given.
    positions: usize,
  },

  /// A montage with no channel.
  #[error("a montage needs at least one channel")]
  Empty,

  /// A coordinate that is not a finite number.
  #[error("channel `{channel}` has a position that is not finite: {position:?}")]
  NotFinite {
    /// The channel's name.
    channel: String,
    /// Its position.
    position: [f64; 3],
  },

  /// A channel at the origin, which has no direction.
  #[error("channel `{channel}` sits at the origin, so it has no direction")]
  Origin {
    /// The channel's name.
    channel: String,
  },

  /// A degree above the highest a config may name.
  #[error("harmonic degree {degree} is above the highest allowed, {MAX_DEGREE}")]
  Degree {
    /// The degree asked for.
    degree: u32,
  },
}

/// The real spherical harmonics of a montage: one row of `(degree + 1)^2` values per channel.
#[derive(Clone, Debug, PartialEq)]
pub struct MontageBasis {
  /// The channel names, in the frame's order.
  pub channels: Vec<String>,
  /// Each channel's position, in the frame's coordinates.
  pub xyz: Vec<[f64; 3]>,
  /// The highest degree.
  pub degree: u32,
  /// `[C, H]`, row-major: channel `c`'s basis values at columns `l^2 + l + m`.
  pub y: Vec<f64>,
}

impl MontageBasis {
  /// The basis of the channels at `xyz`, up to `degree`.
  ///
  /// Each position is scaled to unit length first, so only its direction counts.
  ///
  /// # Errors
  ///
  /// [`HarmonicsError`] when the names and positions differ in number, the montage is empty, a coordinate is not
  /// finite, a channel sits at the origin, or the degree is above [`MAX_DEGREE`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::harmonics::MontageBasis;
  ///
  /// # fn main() -> Result<(), the_nn::error::NnError> {
  /// let names = ["Cz".to_owned(), "Fz".to_owned()];
  /// let basis = MontageBasis::from_positions(&names, &[[0.0, 0.0, 1.0], [0.0, 0.7, 0.7]], 6)?;
  ///
  /// assert_eq!(basis.width(), 49);
  /// assert_eq!(basis.y.len(), 2 * 49);
  /// # Ok(())
  /// # }
  /// ```
  pub fn from_positions(names: &[String], xyz: &[[f64; 3]], degree: u32) -> Result<Self, NnError> {
    if names.len() != xyz.len() {
      return Err(
        HarmonicsError::Lengths {
          names: names.len(),
          positions: xyz.len(),
        }
        .into(),
      );
    }

    if names.is_empty() {
      return Err(HarmonicsError::Empty.into());
    }

    if degree > MAX_DEGREE {
      return Err(HarmonicsError::Degree { degree }.into());
    }

    for (name, position) in names.iter().zip(xyz) {
      if !position.iter().all(|value| value.is_finite()) {
        return Err(
          HarmonicsError::NotFinite {
            channel: name.clone(),
            position: *position,
          }
          .into(),
        );
      }

      if position.iter().all(|value| *value == 0.0) {
        return Err(HarmonicsError::Origin { channel: name.clone() }.into());
      }
    }

    Ok(Self {
      channels: names.to_vec(),
      xyz: xyz.to_vec(),
      degree,
      y: real_harmonics(xyz, degree as usize),
    })
  }

  /// The number of basis functions, `(degree + 1)^2`.
  #[must_use]
  pub const fn width(&self) -> usize {
    let side = self.degree as usize + 1;

    side * side
  }

  /// The number of channels.
  #[must_use]
  pub const fn len(&self) -> usize {
    self.channels.len()
  }

  /// Whether the montage has no channel; never true for a basis [`from_positions`](Self::from_positions) built.
  #[must_use]
  pub const fn is_empty(&self) -> bool {
    self.channels.is_empty()
  }

  /// The basis as an f32 tensor `[C, H]` on `device`, rounded once from the f64 values.
  #[must_use]
  pub fn tensor(&self, device: &Device) -> Tensor<2> {
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the model computes in f32; the f64 basis is rounded once, to nearest"
    )]
    let values: Vec<f32> = self.y.iter().map(|value| *value as f32).collect();

    Tensor::from_data(TensorData::new(values, [self.len(), self.width()]), device)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `n` channel names.
  fn names(n: usize) -> Vec<String> {
    (0..n).map(|channel| format!("E{channel}")).collect()
  }

  #[test]
  fn the_basis_is_the_oracles_bit_for_bit() {
    let xyz = [[0.1, -0.5, 0.86], [-0.7, 0.2, 0.3], [0.0, 0.0, -2.0]];
    let basis = MontageBasis::from_positions(&names(3), &xyz, 6).expect("a valid montage");
    let oracle = real_harmonics(&xyz, 6);

    assert_eq!(basis.y.len(), 3 * 49);
    assert!(
      basis.y.iter().zip(&oracle).all(|(a, b)| a.to_bits() == b.to_bits()),
      "the same bits"
    );
  }

  #[test]
  fn a_montage_that_cannot_give_directions_is_refused() {
    let refused = [
      MontageBasis::from_positions(&names(2), &[[0.0, 0.0, 1.0]], 6),
      MontageBasis::from_positions(&[], &[], 6),
      MontageBasis::from_positions(&names(1), &[[f64::NAN, 0.0, 1.0]], 6),
      MontageBasis::from_positions(&names(1), &[[0.0, 0.0, 0.0]], 6),
      MontageBasis::from_positions(&names(1), &[[0.0, 0.0, 1.0]], MAX_DEGREE + 1),
    ];

    for result in refused {
      assert!(result.is_err(), "{result:?}");
    }
  }
}
