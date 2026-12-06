//! The fit as device arithmetic: the feed packs samples without it, and both feeds run this same operation.
//!
//! ```text
//! x' = clamp((x - shift[g]) * scale[g]) * good[r] * valid               z-score
//! x' = clamp((x - shift[g]) matmul matrix[g]^T) * good[r] * valid       Euclidean alignment
//! ```
//!
//! `clamp` holds a value within `-limit..=limit` when the tables carry a limit, and is the identity otherwise.
//!
//! `g` is a window's fit group and `r` its recording, both read from its class. The tables are expanded to one row
//! per class on the host once, so a tile needs one gather per table.

use burn::tensor::{Tensor, TensorData};
use the_compute::Compute;

use super::{BatchError, Tile};
use crate::error::NnError;

/// The scale of a fit: one factor per channel, or a full matrix per group.
#[derive(Clone, Debug, PartialEq)]
pub enum FitScale {
  /// `[G, C]`: z-score, each channel multiplied by its factor.
  Diagonal(Vec<f32>),
  /// `[G, C, C]`: Euclidean alignment, row `c` of a group's matrix gives output channel `c`.
  Full(Vec<f32>),
}

/// A fit's tables as the feed hands them over, once per run.
#[derive(Clone, Debug, PartialEq)]
pub struct FitTables {
  /// `[G, C]`: what each fit group subtracts.
  pub shift: Vec<f32>,
  /// Each fit group's scale.
  pub scale: FitScale,
  /// `[R, C]`: 1 where a recording's channel is good, 0 where it is bad.
  pub good: Vec<u8>,
  /// `[K]`: the fit group of each class.
  pub class_group: Vec<u32>,
  /// `[K]`: the recording of each class.
  pub class_recording: Vec<u32>,
  /// Channels, `C`.
  pub channels: usize,
  /// The bound every fitted value is held within, when the fit is clamped; `None` clamps nothing.
  pub clamp: Option<f32>,
}

impl FitTables {
  /// Fit groups, `G`.
  #[must_use]
  pub fn groups(&self) -> usize {
    self.shift.len() / self.channels.max(1)
  }

  /// Recordings, `R`.
  #[must_use]
  pub fn recordings(&self) -> usize {
    self.good.len() / self.channels.max(1)
  }

  /// Classes, `K`.
  #[must_use]
  pub fn classes(&self) -> usize {
    self.class_group.len()
  }

  /// Checks that the tables agree on their shapes, that every class names rows that exist, and that every value is
  /// finite.
  ///
  /// # Errors
  ///
  /// [`BatchError::Table`] for a length that does not match, [`BatchError::Class`] for a class that points past a
  /// table, [`BatchError::NotFinite`] for a value that is not finite or a clamp that is not finite and positive.
  pub fn check(&self) -> Result<(), NnError> {
    let (channels, groups, recordings) = (self.channels, self.groups(), self.recordings());

    table("shift", groups * channels, self.shift.len())?;
    table("good", recordings * channels, self.good.len())?;
    table("class_recording", self.classes(), self.class_recording.len())?;

    let scale = match &self.scale {
      FitScale::Diagonal(scale) => {
        table("scale", groups * channels, scale.len())?;
        scale
      }
      FitScale::Full(matrix) => {
        table("scale", groups * channels * channels, matrix.len())?;
        matrix
      }
    };

    for (name, values) in [("shift", &self.shift), ("scale", scale)] {
      if !values.iter().all(|value| value.is_finite()) {
        return Err(BatchError::NotFinite { table: name }.into());
      }
    }

    if let Some(limit) = self.clamp
      && !(limit.is_finite() && limit > 0.0)
    {
      return Err(BatchError::NotFinite { table: "clamp" }.into());
    }

    for (class, (group, recording)) in self.class_group.iter().zip(&self.class_recording).enumerate() {
      for (name, row, rows) in [("group", *group, groups), ("recording", *recording, recordings)] {
        if row as usize >= rows {
          return Err(
            BatchError::Class {
              class,
              table: name,
              row,
              rows,
            }
            .into(),
          );
        }
      }
    }

    Ok(())
  }
}

/// The scale of a fit on the device, one row per class.
#[derive(Clone, Debug)]
enum ScaleOp {
  /// `[K, C]`.
  Diagonal(Tensor<2>),
  /// `[K, C, C]`, each matrix stored transposed so a window's samples multiply it directly.
  Full(Tensor<3>),
}

/// The fit as a device operation, its tables expanded to one row per class.
#[derive(Clone, Debug)]
pub struct FitOp {
  /// `[K, C]`: each class's shift.
  shift: Tensor<2>,
  /// Each class's scale.
  scale: ScaleOp,
  /// `[K, C]`: 1.0 where the class's recording has a good channel.
  good: Tensor<2>,
  /// `[K]`: `C / good channels` of each class's recording, the gain that keeps a montage's total power.
  gain: Tensor<1>,
  /// The bound every fitted value is held within, when set.
  clamp: Option<f32>,
}

impl FitOp {
  /// Uploads `tables` to the device of `compute`, one row per class.
  ///
  /// # Errors
  ///
  /// The errors of [`FitTables::check`].
  pub fn new(tables: &FitTables, compute: &Compute) -> Result<Self, NnError> {
    tables.check()?;

    let device = compute.device();
    let channels = tables.channels;
    let classes = tables.classes();
    let rows = |table: &[f32], width: usize, pick: &[u32]| -> Vec<f32> {
      pick
        .iter()
        .flat_map(|row| {
          table[*row as usize * width..(*row as usize + 1) * width]
            .iter()
            .copied()
        })
        .collect()
    };
    let good: Vec<f32> = tables.good.iter().map(|flag| f32::from(u8::from(*flag != 0))).collect();
    let good = rows(&good, channels, &tables.class_recording);
    let gain = good
      .chunks_exact(channels.max(1))
      .map(|row| {
        let count: f32 = row.iter().sum();

        if count > 0.0 { usize_f32(channels) / count } else { 0.0 }
      })
      .collect::<Vec<f32>>();
    let scale = match &tables.scale {
      FitScale::Diagonal(scale) => ScaleOp::Diagonal(Tensor::from_data(
        TensorData::new(rows(scale, channels, &tables.class_group), [classes, channels]),
        device,
      )),
      FitScale::Full(matrix) => {
        let transposed: Vec<f32> = matrix
          .chunks_exact((channels * channels).max(1))
          .flat_map(|square| (0..channels * channels).map(|at| square[(at % channels) * channels + at / channels]))
          .collect();

        ScaleOp::Full(Tensor::from_data(
          TensorData::new(
            rows(&transposed, channels * channels, &tables.class_group),
            [classes, channels, channels],
          ),
          device,
        ))
      }
    };

    Ok(Self {
      shift: Tensor::from_data(
        TensorData::new(rows(&tables.shift, channels, &tables.class_group), [classes, channels]),
        device,
      ),
      scale,
      good: Tensor::from_data(TensorData::new(good, [classes, channels]), device),
      gain: Tensor::from_data(TensorData::new(gain, [classes]), device),
      clamp: tables.clamp,
    })
  }

  /// The fitted samples of `tile`, `[W, s n + k - s, C]` in f32, held within the clamp when one is set: bad channels
  /// and invalid samples read zero.
  #[must_use]
  pub fn forward(&self, tile: &Tile) -> Tensor<3> {
    let class = tile.class.clone();
    let shift = self.shift.clone().select(0, class.clone()).unsqueeze_dim::<3>(1);
    let good = self.good.clone().select(0, class.clone()).unsqueeze_dim::<3>(1);
    let valid = tile.valid.clone().float().unsqueeze_dim::<3>(2);
    let centred = tile.samples.clone() - shift;
    let scaled = match &self.scale {
      ScaleOp::Diagonal(scale) => centred * scale.clone().select(0, class).unsqueeze_dim::<3>(1),
      ScaleOp::Full(matrix) => crate::precision::matmul(centred, matrix.clone().select(0, class)),
    };
    let scaled = match self.clamp {
      Some(limit) => scaled.clamp(-limit, limit),
      None => scaled,
    };

    scaled * good * valid
  }

  /// `[W]`: each window's gain, `C` over the good channels of its recording (0 for a recording with none).
  #[must_use]
  pub fn gain(&self, tile: &Tile) -> Tensor<1> {
    self.gain.clone().select(0, tile.class.clone())
  }
}

/// `Ok` when a table holds `expected` values.
fn table(name: &'static str, expected: usize, found: usize) -> Result<(), NnError> {
  if expected == found {
    Ok(())
  } else {
    Err(
      BatchError::Table {
        table: name,
        expected,
        found,
      }
      .into(),
    )
  }
}

/// A channel count as an f32, exact for every count below 2^24.
#[expect(
  clippy::cast_precision_loss,
  reason = "channel counts are far below 2^24, where f32 is exact"
)]
const fn usize_f32(count: usize) -> f32 {
  count as f32
}
