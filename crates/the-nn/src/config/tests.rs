//! Configs read with their defaults, refuse unknown fields and impossible sizes, describe the default encoder's
//! 3,855,145 parameters, and name their kinds as a recipe spells them.

use super::*;

/// The `[model]` table of the default recipe, as JSON (the crate reads no TOML; a recipe's table has the same shape).
const RECIPE: &str = r#"{
  "kind": "encoder",
  "degree": 6,
  "filters": 32,
  "temporal": { "width": 64, "heads": 8, "layers": 2, "kernel": 25, "stride": 4 },
  "words": { "width": 256, "heads": 8, "layers": 4 },
  "head": { "kind": "plain", "hidden": 512 },
  "dropout": 0.1,
  "max_tokens": 256
}"#;

/// Reads a model config from JSON text.
fn read(json: &str) -> Result<ModelConfig, serde_json::Error> {
  serde_json::from_str(json)
}

#[test]
fn the_default_recipe_table_reads_as_the_default_encoder() {
  let config = read(RECIPE).expect("the recipe's table reads");

  assert_eq!(config, ModelConfig::Encoder(EncoderConfig::default()));
  assert!(config.validate().is_ok());
}

#[test]
fn every_field_left_out_takes_its_default() {
  let config = read(r#"{ "kind": "encoder" }"#).expect("a bare kind reads");

  assert_eq!(config, ModelConfig::default());

  let windowed = read(r#"{ "kind": "windowed" }"#).expect("a bare windowed kind reads");
  assert_eq!(windowed, ModelConfig::Windowed(WindowedConfig::default()));
  assert!(windowed.validate().is_ok());
}

#[test]
fn an_unknown_field_is_refused_at_every_level() {
  for json in [
    r#"{ "kind": "encoder", "depth": 3 }"#,
    r#"{ "kind": "encoder", "temporal": { "width": 64, "heads": 8, "layers": 2, "dilation": 2 } }"#,
    r#"{ "kind": "encoder", "head": { "kind": "plain", "hidden": 512, "depth": 2 } }"#,
    r#"{ "kind": "windowed", "filters": 40, "width": 3 }"#,
    r#"{ "kind": "transformer" }"#,
  ] {
    assert!(read(json).is_err(), "{json} must be refused");
  }
}

#[test]
fn impossible_sizes_are_refused_with_the_field_named() {
  let cases = [
    (
      r#"{ "kind": "encoder", "temporal": { "width": 60, "heads": 8, "layers": 2, "kernel": 25, "stride": 4 } }"#,
      "temporal.width",
    ),
    (
      r#"{ "kind": "encoder", "temporal": { "width": 64, "heads": 8, "layers": 2 } }"#,
      "temporal.kernel",
    ),
    (
      r#"{ "kind": "encoder", "temporal": { "width": 64, "heads": 8, "layers": 2, "kernel": 2, "stride": 4 } }"#,
      "temporal.stride",
    ),
    (
      r#"{ "kind": "encoder", "words": { "width": 256, "heads": 8, "layers": 4, "stride": 2 } }"#,
      "words",
    ),
    (r#"{ "kind": "encoder", "dropout": 1.0 }"#, "dropout"),
    (r#"{ "kind": "encoder", "degree": 21 }"#, "degree"),
    (
      r#"{ "kind": "encoder", "words": { "width": 256, "heads": 8, "layers": 0 } }"#,
      "words.layers",
    ),
    (r#"{ "kind": "windowed", "kernel": 400 }"#, "kernel"),
  ];

  for (json, field) in cases {
    let error = read(json)
      .expect("the shape reads")
      .validate()
      .expect_err(json)
      .to_string();

    assert!(error.contains(&format!("`{field}`")), "{json}: {error}");
  }
}

#[test]
fn a_stem_stride_up_to_its_kernel_is_accepted() {
  for (kernel, stride) in [(4, 4), (25, 4), (1, 1)] {
    let config = EncoderConfig {
      temporal: StackConfig {
        kernel: Some(kernel),
        stride: Some(stride),
        ..StackConfig::temporal()
      },
      ..EncoderConfig::default()
    };

    assert!(config.validate().is_ok(), "kernel {kernel} stride {stride}");
  }
}

#[test]
fn the_default_encoder_has_the_closed_form_parameter_count_of_every_stage() {
  let shapes = EncoderConfig::default().parameter_shapes(768);
  let stage = |prefix: &str| -> usize {
    shapes
      .iter()
      .filter(|param| param.path.starts_with(prefix))
      .map(ParamShape::len)
      .sum()
  };

  // The rows of the encoder's table: projection, stem, temporal, word pool, words, sentence pool, head.
  assert_eq!(stage("projection."), 1_575);
  assert_eq!(stage("stem."), 51_392);
  assert_eq!(stage("temporal."), 100_096);
  assert_eq!(stage("word_pool."), 16_705);
  assert_eq!(stage("words."), 3_159_552);
  assert_eq!(stage("sentence_pool."), 257);
  assert_eq!(stage("head."), 525_568);
  assert_eq!(shapes.iter().map(ParamShape::len).sum::<usize>(), 3_855_145);

  let mut paths: Vec<&str> = shapes.iter().map(|param| param.path.as_str()).collect();
  paths.sort_unstable();
  paths.dedup();
  assert_eq!(paths.len(), shapes.len(), "every path is named once");
}

#[test]
fn every_kind_is_listed_and_spelled_as_a_recipe_writes_it() {
  let configs = [
    ModelConfig::Encoder(EncoderConfig::default()),
    ModelConfig::Windowed(WindowedConfig::default()),
  ];

  for (config, listed) in configs.iter().zip(ModelConfig::KINDS) {
    let value = serde_json::to_value(config).expect("a config serialises");

    assert_eq!(config.kind().name(), listed);
    assert_eq!(value["kind"], config.kind().name());
  }
}

#[test]
fn the_stored_names_of_kinds_containers_and_namings_are_unchanged() -> Result<(), serde_json::Error> {
  use crate::weights::{Format, Naming};

  assert_eq!(ModelConfig::KINDS, ["encoder", "windowed"]);
  assert_eq!(serde_json::to_string(&ModelKind::ALL)?, r#"["encoder","windowed"]"#);
  assert_eq!(
    serde_json::to_string(&Format::ALL)?,
    r#"["bpk","safetensors","torch","onnx"]"#
  );
  assert_eq!(serde_json::to_string(&Naming::ALL)?, r#"["burn","torch"]"#);
  assert_eq!(Format::ALL.map(Format::name), ["bpk", "safetensors", "torch", "onnx"]);

  Ok(())
}
