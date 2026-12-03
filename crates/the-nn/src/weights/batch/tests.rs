//! One read writes the bytes and the digest the per-tensor writer writes, for modules and loose tensors side by side.
//!
//! Each test runs its body in a child process of this binary: the compute runtime takes one set of settings per
//! process, and another module of this binary installs its own.

use std::process::Command;

use burn::tensor::{Tensor, TensorData};
use the_compute::{Compute, DeviceSpec, Settings};

use super::{ModuleSlot, OneRead};
use crate::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig, WindowedConfig};
use crate::harmonics::MontageBasis;
use crate::model::Model;
use crate::weights::{named, to_bpk, to_bpk_with_digest};

/// What a test returns.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The variable that tells a test it is the child that does the work.
const CHILD: &str = "THE_NN_ONE_READ_CHILD";

/// Runs `body` in a child process of this binary (the test `name` alone), or, in that child, runs it here.
fn in_child(name: &str, body: impl FnOnce(&Compute) -> Result<()>) -> Result<()> {
  if std::env::var_os(CHILD).is_some() {
    let tuning = tempfile::tempdir()?;
    let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;

    return body(&compute);
  }

  let output = Command::new(std::env::current_exe()?)
    .args(["--exact", name, "--nocapture", "--test-threads=1"])
    .env(CHILD, "1")
    .output()?;
  let text = format!(
    "{}{}",
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr)
  );

  println!("{text}");
  assert!(output.status.success(), "the child for {name} failed: {text}");
  assert!(text.contains("1 passed"), "the child ran {name}: {text}");

  Ok(())
}

/// The two models of the zoo the tests read: the encoder and the windowed model, small, over six channels.
fn models(compute: &Compute) -> Result<Vec<Model>> {
  let names: Vec<String> = (0..6).map(|channel| format!("E{channel}")).collect();
  let xyz: Vec<[f64; 3]> = (0..6_u32)
    .map(|channel| {
      let angle = f64::from(channel);

      [9.0 * angle.cos(), 9.0 * angle.sin(), 3.0 + angle / 2.0]
    })
    .collect();
  let montage = MontageBasis::from_positions(&names, &xyz, 2)?;
  let stack = |stack: StackConfig| StackConfig {
    width: 8,
    heads: 2,
    layers: 1,
    ..stack
  };
  let encoder = ModelConfig::Encoder(EncoderConfig {
    degree: 2,
    filters: 4,
    temporal: stack(StackConfig::temporal()),
    words: stack(StackConfig::words()),
    head: HeadConfig::Plain { hidden: 6 },
    ..EncoderConfig::default()
  });
  let windowed = ModelConfig::Windowed(WindowedConfig {
    channels: 6,
    window: 21,
    degree: 2,
    mixer_heads: 4,
    filters: 8,
    kernel: 5,
    conformer_heads: 4,
    conformer_layers: 1,
    words: StackConfig {
      width: 8,
      heads: 2,
      layers: 1,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 6 },
    dropout: 0.1,
    brain: None,
  });

  [encoder, windowed]
    .iter()
    .map(|config| {
      let built = Model::build(config, &montage, 500.0, 12, 7, compute)?;

      Ok(named(built, compute))
    })
    .collect()
}

#[test]
fn one_read_writes_the_bytes_and_digest_to_bpk_writes() -> Result<()> {
  in_child(
    "weights::batch::tests::one_read_writes_the_bytes_and_digest_to_bpk_writes",
    |compute| {
      let models = models(compute)?;

      // Each model alone, then both in one read.
      for model in &models {
        let mut read = OneRead::new();
        let slot = read.module(model);
        let back = read.execute()?;

        assert_eq!(back.to_bpk(slot)?, to_bpk(model)?, "the bytes to_bpk writes");
        assert_eq!(
          back.to_bpk_with_digest(slot)?,
          to_bpk_with_digest(model)?,
          "the bytes and the digest"
        );
      }

      let mut read = OneRead::new();
      let slots: Vec<ModuleSlot> = models.iter().map(|model| read.module(model)).collect();
      let back = read.execute()?;

      for (model, slot) in models.iter().zip(slots) {
        assert_eq!(
          back.to_bpk_with_digest(slot)?,
          to_bpk_with_digest(model)?,
          "two models in one read"
        );
      }

      Ok(())
    },
  )
}

#[test]
fn a_module_and_loose_tensors_share_one_read() -> Result<()> {
  in_child(
    "weights::batch::tests::a_module_and_loose_tensors_share_one_read",
    |compute| {
      let models = models(compute)?;
      let device = compute.device();
      let first = Tensor::<1>::from_floats([1.0, 2.0, 3.0], device);
      let last = Tensor::<2>::from_floats([[4.0, 5.0], [6.0, 7.0]], device);
      let expected: [TensorData; 2] = [first.to_data(), last.to_data()];

      let mut read = OneRead::new();
      let before = read.tensor(first);
      let encoder = read.module(&models[0]);
      let windowed = read.module(&models[1]);
      let after = read.tensor(last);
      let back = read.execute()?;

      let tensors = |model: &Model| crate::weights::tensors(model).map(|tensors| tensors.len());
      let (encoder_tensors, windowed_tensors) = (tensors(&models[0])?, tensors(&models[1])?);

      assert_eq!(before, 0, "the first tensor registered is index 0");
      assert_eq!(
        after,
        1 + encoder_tensors + windowed_tensors,
        "a loose tensor after two modules comes after their tensors"
      );
      assert_ne!(encoder, windowed, "each module has a slot of its own");
      assert_eq!(back.tensor(before), Some(&expected[0]), "the first loose tensor's data");
      assert_eq!(back.tensor(after), Some(&expected[1]), "the last loose tensor's data");
      assert_eq!(back.tensor(after + 1), None, "nothing past the last tensor");
      assert_eq!(
        back.to_bpk(encoder)?,
        to_bpk(&models[0])?,
        "the encoder between loose tensors"
      );
      assert_eq!(
        back.to_bpk(windowed)?,
        to_bpk(&models[1])?,
        "the windowed model after it"
      );

      Ok(())
    },
  )
}
