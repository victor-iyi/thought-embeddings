//! The checks of a checkpoint's configuration that no fixture exercises.

use std::path::Path;

use burn::tensor::Device;

use super::{Config, DatasetSection, ModelSection, check};
use crate::config::{HeadConfig, LegacyConfig, StackConfig};
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::legacy::{LegacyEncoder, LegacyError};

/// An arm of the tiny fixture's sizes: 6 channels, windows of 21 samples, word width 16.
fn arm() -> LegacyEncoder {
  let config = LegacyConfig {
    channels: 6,
    window: 21,
    degree: 2,
    mixer_heads: 4,
    filters: 8,
    kernel: 5,
    conformer_heads: 4,
    conformer_layers: 2,
    words: StackConfig {
      width: 16,
      heads: 4,
      layers: 4,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 20 },
    dropout: 0.1,
  };
  let names: Vec<String> = (0..6).map(|channel| format!("E{channel}")).collect();
  let xyz = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.6, 0.0, 0.8],
  ];
  let montage = MontageBasis::from_positions(&names, &xyz, 2).expect("a montage");

  LegacyEncoder::new(&config, &montage, 12, &Device::flex()).expect("the arm builds")
}

/// The checkpoint configuration `zte` writes for that arm, its gains trained or frozen.
fn config(learnable: bool) -> Config {
  Config {
    model: ModelSection {
      frontend: "raw_conformer".to_owned(),
      hidden_dim: 16,
      n_layers: 4,
      n_heads: 4,
      conformer_filters: 8,
      conformer_temporal_kernel: 5,
      conformer_multiscale_kernels: Vec::new(),
      conformer_temporal_pool: "mean".to_owned(),
      pos_encoding: "rope".to_owned(),
      spatial_encoding: "spherical_harmonics".to_owned(),
      spatial_harmonic_degree: 2,
      spatial_mix: true,
      pool: "attention".to_owned(),
      projection_hidden: 20,
      residual_coding: false,
      subject_conditioning: false,
      subject_film: false,
      subject_adapter: false,
      spatial_encoding_learnable: learnable,
    },
    dataset: DatasetSection { raw_window: 21 },
  }
}

#[test]
fn a_checkpoint_whose_degree_gains_were_frozen_is_refused() {
  let arm = arm();
  let path = Path::new("frozen.pt");

  assert!(check(&arm, &config(true), path).is_ok(), "trained gains are the arm's");

  let refused = check(&arm, &config(false), path);
  assert!(
    matches!(
      refused,
      Err(NnError::Legacy(LegacyError::Architecture {
        field: "model.spatial_encoding_learnable",
        ..
      }))
    ),
    "{refused:?}"
  );
}
