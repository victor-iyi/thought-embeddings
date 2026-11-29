//! The BERT-family encoder against committed `PyTorch` outputs (G3.5): the tiny BERT and the tiny XLM-R
//! match in f64 and f32 on padded and unpadded batches, four negative controls miss by far more than
//! the tolerance, and each of the loader's three checks has a fixture that fails it.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::DType;
use common::{PREFIX, SENTS, TestResult, compute, fixtures, floats, ints, max_abs, reference};
use the_compute::FloatKind;
use the_formats::{TensorView, safetensors};
use the_hub::ShapeCheck as _;
use the_hub::source::{Pooling, PoolingKind};
use the_store::Cancel;
use the_text::bert::{BertFamily, BertFamilyConfig, Defect};
use the_text::load::{Cast, load_bert};
use the_text::parity::{TOLERANCES, run_batch};
use the_text::tokenize::{Batch, TextTokenizer};
use the_text::{Shapes, TextError};

// The reference's own eager-against-SDPA difference makes the f32 hidden bound; the f64 bounds are the gate's, which
// the measured differences (about 5e-15 hidden, 3e-16 pooled) clear by six orders of magnitude.
/// The largest f64 hidden-state difference allowed.
const HIDDEN_F64: f64 = 1e-9;

/// The largest f32 pooled difference allowed (measured: about 1e-7).
const POOLED_F32: f64 = 1e-5;

/// The pooling the reference outputs were made with.
const MEAN: Pooling = Pooling {
  kind: PoolingKind::MaskedMean,
  normalize: true,
};

/// A family of the fixtures: its folder, its weights, its pad id and its batches.
struct Family {
  /// The prefix of its reference arrays.
  name: &'static str,
  /// The folder of its config and tokeniser.
  dir: &'static str,
  /// Its weights, relative to the fixtures.
  weights: &'static str,
  /// The pad id.
  pad: u32,
  /// Its batches: name and truncation length.
  batches: &'static [(&'static str, usize)],
}

/// The two checkpoints and the batches `tiny_text.py` wrote for each.
const FAMILIES: [Family; 2] = [
  Family {
    name: "bert",
    dir: "bert",
    weights: "bert/model.safetensors",
    pad: 0,
    batches: &[("b0", 32), ("b1", 12), ("b2", 24), ("b3", 32)],
  },
  Family {
    name: "xlmr",
    dir: "xlmr",
    weights: "xlmr/model.safetensors",
    pad: 1,
    batches: &[("b0", 32), ("b1", 12), ("b3", 32)],
  },
];

/// The module of `family` loaded in `dtype`, with `defect` built in.
fn module(family: &Family, dtype: FloatKind, defect: Defect) -> TestResult<BertFamily> {
  let config = BertFamilyConfig::from_file(&fixtures().join(family.dir).join("config.json"))?;
  let mut module = config.init(compute().device(), defect);

  load_bert(&mut module, &fixtures().join(family.weights), dtype, Cast::ToRequested)?;

  Ok(module)
}

/// Our tokenisation of batch `name`, as `tiny_text.py` built it: the first four sentences, the first three, two pairs
/// (`b2`), or the second sentence alone and unpadded.
fn our_batch(family: &Family, name: &str, max_length: usize) -> TestResult<Batch> {
  let tokenizer = TextTokenizer::open(
    &fixtures().join(family.dir).join("tokenizer.json"),
    Some(max_length),
    family.pad,
    true,
  )?;
  let single = |text: &str| tokenizer.encode(&format!("{PREFIX}{text}"));

  let rows = match name {
    "b0" => SENTS.iter().map(|text| single(text)).collect::<Result<Vec<_>, _>>()?,
    "b1" => SENTS[..3]
      .iter()
      .map(|text| single(text))
      .collect::<Result<Vec<_>, _>>()?,
    "b2" => vec![
      tokenizer.encode_pair(&format!("query: {}", SENTS[0]), &format!("passage: {}", SENTS[2]))?,
      tokenizer.encode_pair(&format!("query: {}", SENTS[3]), &format!("passage: {}", SENTS[1]))?,
    ],
    _ => vec![single(SENTS[1])?],
  };

  Ok(tokenizer.pad(&rows))
}

/// The reference batch `name` of `family`: ids, mask, segment ids and shape.
fn reference_batch(family: &Family, name: &str) -> TestResult<Batch> {
  let ids = ints(&reference(&format!("{}_{name}_ids", family.name)))?;
  let mask = ints(&reference(&format!("{}_{name}_mask", family.name)))?;
  let types = ints(&reference(&format!("{}_{name}_type", family.name)))?;
  let (shape, _) = floats(&reference(&format!("{}_{name}_pooled_f64", family.name)))?;
  let rows = shape[0];

  Ok(Batch {
    shape: [rows, ids.len() / rows],
    ids,
    mask,
    types,
  })
}

/// The hidden state and pooled vectors of `module` on `batch`, segment ids included, widened to f64.
fn run(module: &BertFamily, batch: &Batch) -> TestResult<(Vec<f64>, Vec<f64>)> {
  use burn::tensor::{Int, Tensor, TensorData};

  let compute = compute();
  let tensor =
    |values: &[i64]| Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), batch.shape), compute.device());
  let mask = tensor(&batch.mask);
  let hidden = module.forward(tensor(&batch.ids), mask.clone(), tensor(&batch.types));
  let pooled = the_text::encoder::pool(hidden.clone(), mask, MEAN);

  Ok((the_text::encoder::to_f64(hidden)?, the_text::encoder::to_f64(pooled)?))
}

#[test]
fn the_tiny_encoders_match_pytorch_in_f64_and_f32_on_padded_and_unpadded_batches() -> TestResult {
  for family in &FAMILIES {
    let f64_module = module(family, FloatKind::F64, Defect::None)?;
    let f32_module = module(family, FloatKind::F32, Defect::None)?;

    for &(name, max_length) in family.batches {
      let wanted = reference_batch(family, name)?;
      let ours = our_batch(family, name, max_length)?;

      assert_eq!(
        ours, wanted,
        "{} {name}: the Rust tokeniser gives the reference's ids, mask and types",
        family.weights
      );

      let (hidden_f64, pooled_f64) = run(&f64_module, &wanted)?;
      let (hidden_f32, pooled_f32) = run(&f32_module, &wanted)?;
      let read = |part: &str| floats(&reference(&format!("{}_{name}_{part}", family.name))).map(|(_, values)| values);

      let differences = [
        max_abs(&hidden_f64, &read("hidden_f64")?),
        max_abs(&pooled_f64, &read("pooled_f64")?),
        max_abs(&hidden_f32, &read("hidden_f32")?),
        max_abs(&pooled_f32, &read("pooled_f32")?),
      ];

      println!(
        "{:<32} {name} {:?} padded={:<5} hidden_f64={:.3e} pooled_f64={:.3e} hidden_f32={:.3e} pooled_f32={:.3e}",
        family.weights,
        wanted.shape,
        wanted.padded(),
        differences[0],
        differences[1],
        differences[2],
        differences[3]
      );

      assert!(
        differences[0] <= HIDDEN_F64,
        "{} {name}: f64 hidden {:.3e}",
        family.weights,
        differences[0]
      );
      assert!(
        differences[1] <= TOLERANCES.pooled_f64,
        "{} {name}: f64 pooled {:.3e}",
        family.weights,
        differences[1]
      );
      assert!(
        differences[3] <= POOLED_F32,
        "{} {name}: f32 pooled {:.3e}",
        family.weights,
        differences[3]
      );
    }
  }

  Ok(())
}

#[test]
fn the_prefixed_checkpoint_loads_to_the_same_module_as_the_unprefixed_one() -> TestResult {
  let family = &FAMILIES[0];
  let scratch = the_view::testing::tempdir()?;
  let prefixed = common::prefixed_weights(&fixtures().join(family.weights), scratch.path())?;
  let batch = reference_batch(family, "b0")?;

  let config = BertFamilyConfig::from_file(&fixtures().join(family.dir).join("config.json"))?;
  let mut twin = config.init(compute().device(), Defect::None);
  load_bert(&mut twin, &prefixed, FloatKind::F64, Cast::ToRequested)?;

  let (hidden, pooled) = run(&twin, &batch)?;
  let (wanted_hidden, wanted_pooled) = run(&module(family, FloatKind::F64, Defect::None)?, &batch)?;

  assert_eq!(
    hidden, wanted_hidden,
    "the `bert.` prefix changes no weight, so the hidden state is identical"
  );
  assert_eq!(pooled, wanted_pooled);

  Ok(())
}

#[test]
fn each_negative_control_misses_the_reference_a_thousand_times_over() -> TestResult {
  let family = &FAMILIES[0];
  let batch = reference_batch(family, "b0")?;
  let (_, wanted) = floats(&reference("bert_b0_hidden_f64"))?;

  assert!(
    batch.padded(),
    "the controls run on a padded batch, where a mask bug shows"
  );

  for defect in Defect::CONTROLS {
    let (hidden, _) = run(&module(family, FloatKind::F64, defect)?, &batch)?;
    let difference = max_abs(&hidden, &wanted);

    println!("control {:<16} hidden_f64={difference:.3e}", defect.name());

    assert!(
      difference >= 1000.0 * HIDDEN_F64,
      "{}: {difference:.3e} is within a thousand times the tolerance, so the test could not see this defect",
      defect.name()
    );
  }

  Ok(())
}

#[test]
fn a_missing_mask_is_invisible_on_an_unpadded_batch() -> TestResult {
  let family = &FAMILIES[0];
  let batch = reference_batch(family, "b3")?;
  let (_, wanted) = floats(&reference("bert_b3_hidden_f64"))?;

  let (hidden, _) = run(&module(family, FloatKind::F64, Defect::NoMask)?, &batch)?;

  assert!(!batch.padded());
  assert!(
    max_abs(&hidden, &wanted) <= HIDDEN_F64,
    "without padding the defect changes nothing: why padded batches are required"
  );

  Ok(())
}

#[test]
fn the_shared_run_gives_the_same_vectors_as_the_test_harness() -> TestResult {
  let family = &FAMILIES[0];
  let batch = reference_batch(family, "b0")?;
  let module = module(family, FloatKind::F64, Defect::None)?;

  let (hidden, pooled) = run_batch(&module, &batch.ids, &batch.mask, batch.shape, compute().device(), MEAN)?;
  let (wanted_hidden, wanted_pooled) = run(&module, &batch)?;

  assert_eq!(
    (hidden, pooled),
    (wanted_hidden, wanted_pooled),
    "one segment: segment ids of zero are the batch's own"
  );

  Ok(())
}

/// Rewrites the tiny BERT's weights into `dir` with `change` applied to the list of tensors.
fn rewritten(dir: &Path, change: impl FnOnce(&mut Vec<(String, Vec<u64>, Vec<u8>)>)) -> TestResult<std::path::PathBuf> {
  let bytes = std::fs::read(fixtures().join("bert/model.safetensors"))?;
  let header = safetensors::header(&bytes)?;
  let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = header
    .views(&bytes)?
    .iter()
    .map(|view| (view.name.to_owned(), view.shape.to_vec(), view.bytes.to_vec()))
    .collect();

  change(&mut tensors);

  let views: Vec<TensorView<'_>> = tensors
    .iter()
    .map(|(name, shape, bytes)| TensorView {
      name,
      dtype: the_formats::Dtype::F32,
      shape,
      bytes,
    })
    .collect();
  let mut file = Vec::new();
  safetensors::write(&mut file, &views, &BTreeMap::new())?;

  let path = dir.join("model.safetensors");
  std::fs::write(&path, file)?;

  Ok(path)
}

/// A fresh tiny BERT module in f32.
fn fresh() -> TestResult<BertFamily> {
  Ok(BertFamilyConfig::from_file(&fixtures().join("bert/config.json"))?.init(compute().device(), Defect::None))
}

#[test]
fn a_load_with_a_missing_tensor_is_refused() -> TestResult {
  let dir = the_view::testing::tempdir()?;
  let path = rewritten(dir.path(), |tensors| {
    tensors.retain(|(name, _, _)| name != "encoder.layer.1.output.dense.bias");
  })?;

  let refused = load_bert(&mut fresh()?, &path, FloatKind::F32, Cast::ToRequested);

  assert!(
    matches!(&refused, Err(TextError::MissingTensors { names, .. }) if names == &["layers.1.output.bias"]),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn a_load_with_a_tensor_no_parameter_uses_is_refused() -> TestResult {
  let dir = the_view::testing::tempdir()?;
  let path = rewritten(dir.path(), |tensors| {
    tensors.push(("cls.predictions.bias".to_owned(), vec![2], vec![0; 8]));
  })?;

  let refused = load_bert(&mut fresh()?, &path, FloatKind::F32, Cast::ToRequested);

  assert!(
    matches!(&refused, Err(TextError::UnusedTensors { names, .. }) if names == &["cls.predictions.bias"]),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn a_load_that_keeps_the_files_dtype_is_refused() -> TestResult {
  let refused = load_bert(
    &mut fresh()?,
    &fixtures().join("bert/model.safetensors"),
    FloatKind::F64,
    Cast::Never,
  );

  assert!(
    matches!(
      &refused,
      Err(TextError::WrongDtype {
        found: DType::F32,
        wanted: FloatKind::F64,
        ..
      })
    ),
    "an f32 file asked for in f64 without the cast must not load silently: {refused:?}"
  );

  Ok(())
}

#[test]
fn the_load_report_counts_the_closed_form_parameters_and_leaves_only_the_pooler() -> TestResult {
  let config = BertFamilyConfig::from_file(&fixtures().join("bert/config.json"))?;
  let mut module = config.init(compute().device(), Defect::None);

  let report = load_bert(
    &mut module,
    &fixtures().join("bert/model.safetensors"),
    FloatKind::F64,
    Cast::ToRequested,
  )?;

  // Vocabulary, positions, token types, width and layers of the tiny BERT's config.
  let (vocab, positions, types, width, layers) = (400, 512, 2, 64, 2);
  assert_eq!(
    config.intermediate_size,
    4 * width,
    "the closed form below assumes a feed-forward of 4 W"
  );
  assert_eq!(
    report.parameters,
    (vocab + positions + types) * width + 2 * width + layers * (12 * width * width + 13 * width)
  );
  assert_eq!(report.parameters, config.parameters());
  assert_eq!(report.applied, 37);
  assert_eq!(report.unused, ["pooler.dense.bias", "pooler.dense.weight"]);
  assert_eq!(report.dtype, FloatKind::F64);

  Ok(())
}

#[test]
fn a_config_this_encoder_does_not_implement_is_refused() -> TestResult {
  let base: serde_json::Value = serde_json::from_slice(&std::fs::read(fixtures().join("bert/config.json"))?)?;
  let path = Path::new("config.json");

  let refused = |key: &str, value: serde_json::Value| {
    let mut config = base.clone();
    config[key] = value;

    BertFamilyConfig::from_value(&config, path)
  };

  assert!(BertFamilyConfig::from_value(&base, path).is_ok());
  assert!(
    refused("hidden_act", "gelu_new".into()).is_err(),
    "only the exact erf GELU"
  );
  assert!(
    refused("position_embedding_type", "relative_key".into()).is_err(),
    "only absolute positions"
  );
  assert!(
    refused("pad_token_id", serde_json::Value::Null).is_err(),
    "the pad id is never defaulted"
  );
  assert!(
    refused("layer_norm_eps", serde_json::Value::Null).is_err(),
    "the epsilon is never defaulted"
  );
  assert!(refused("model_type", "gpt2".into()).is_err(), "only the BERT family");

  Ok(())
}

#[test]
fn the_shape_check_accepts_the_tiny_bert_and_refuses_another_width() -> TestResult {
  let bytes = std::fs::read(fixtures().join("bert/model.safetensors"))?;
  let header = safetensors::header(&bytes)?;
  let mut entry = common::tiny_bert()?;

  assert_eq!(Shapes.check(&entry, "model.safetensors", &header), Ok(()));

  let scratch = the_view::testing::tempdir()?;
  let prefixed = std::fs::read(common::prefixed_weights(
    &fixtures().join("bert/model.safetensors"),
    scratch.path(),
  )?)?;
  assert_eq!(
    Shapes.check(&entry, "model.safetensors", &safetensors::header(&prefixed)?),
    Ok(())
  );

  if let the_hub::source::ModelSpec::TextEncoder { dim, .. } = &mut entry.spec {
    *dim = 768;
  }

  assert!(Shapes.check(&entry, "model.safetensors", &header).is_err());

  Ok(())
}

#[test]
fn the_parity_gate_passes_the_tiny_bert_and_records_every_difference() -> TestResult {
  let (_root, store, entry) = common::store_with_tiny_bert()?;
  let scratch = the_view::testing::tempdir()?;
  let path = scratch.path().join("reference.npz");

  std::fs::write(&path, tiny_reference()?)?;

  let cancel = Cancel::new();
  let stored = the_text::parity(&store, &entry, &path, &compute(), &cancel)?;
  let report = &stored.report;

  println!("{}", serde_json::to_string_pretty(report)?);

  assert!(report.passed(), "{:?}", report.failures);
  assert_eq!(report.files_verified, 3);
  assert_eq!(report.controls.len(), 4);
  assert!(report.controls.iter().all(|control| control.passed));
  assert!(report.batches.iter().any(|batch| batch.padded) && report.batches.iter().any(|batch| !batch.padded));

  let again = the_text::parity(&store, &entry, &path, &compute(), &cancel)?;
  assert_eq!(again.outcome, the_store::Outcome::Hit);
  assert_eq!(
    again.artifact.manifest.recipe.producer.closure,
    the_compute::NUMERICS_EPOCH
  );

  Ok(())
}

// The committed outputs carry no eager-against-SDPA figure. `tiny_text.py` printed this one (f32, batch b0) on a
// regeneration of these fixtures (the same script; its tokenisers trained to other vocabularies): the order of
// PyTorch's disagreement with itself. The tiny BERT's f32 hidden states differ from the reference by at most 3.0e-6.
/// The reference's eager-against-SDPA difference of the f32 hidden states.
const SDPA_F32: f64 = 2.145_767_211_914_062_5e-6;

/// A parity reference for the tiny BERT, made from the committed outputs: batch `b0` (four texts, padded, one
/// truncated at 32) and `b3` (one text, unpadded), with the ids of every text under the query prefix.
fn tiny_reference() -> TestResult<Vec<u8>> {
  use common::npz::{Array, write};

  let ids = ints(&reference("bert_b0_ids"))?;
  let mask = ints(&reference("bert_b0_mask"))?;
  let width = ids.len() / SENTS.len();
  let mut flat = Vec::new();
  let mut offsets = vec![0_i64];

  for (row, real) in ids.chunks(width).zip(mask.chunks(width)) {
    flat.extend(row.iter().zip(real).filter(|&(_, &on)| on == 1).map(|(&id, _)| id));
    offsets.push(i64::try_from(flat.len())?);
  }

  let array = |name: &str| -> TestResult<Array> {
    let path = reference(name);

    Ok(if name.ends_with("_ids") || name.ends_with("_mask") {
      let (shape, _) = floats(&reference(
        &name.replace("_ids", "_pooled_f64").replace("_mask", "_pooled_f64"),
      ))?;
      let values = ints(&path)?;
      let rows = shape[0];

      Array::I64(vec![rows, values.len() / rows], values)
    } else {
      let (shape, values) = floats(&path)?;

      Array::F64(shape, values)
    })
  };

  let strings = |values: &[&str]| Array::Str(values.iter().map(|&value| value.to_owned()).collect());
  let mut arrays = vec![
    ("texts".to_owned(), strings(&SENTS)),
    (
      "revision".to_owned(),
      strings(&["0000000000000000000000000000000000000000"]),
    ),
    ("max_length".to_owned(), Array::I64(vec![1], vec![32])),
    ("prefix_names".to_owned(), strings(&["query"])),
    ("prefix_values".to_owned(), strings(&[PREFIX])),
    ("ids_query".to_owned(), Array::I64(vec![flat.len()], flat)),
    ("offsets_query".to_owned(), Array::I64(vec![offsets.len()], offsets)),
    ("batch_offsets".to_owned(), Array::I64(vec![3], vec![0, 4, 5])),
    ("batch_rows".to_owned(), Array::I64(vec![5], vec![0, 1, 2, 3, 1])),
    ("sdpa_f32".to_owned(), Array::F64(vec![1], vec![SDPA_F32])),
  ];

  for (number, batch) in [(0, "b0"), (1, "b3")] {
    for part in ["ids", "mask", "hidden_f64", "pooled_f64", "hidden_f32", "pooled_f32"] {
      arrays.push((format!("b{number}_{part}"), array(&format!("bert_{batch}_{part}"))?));
    }
  }

  Ok(write(&arrays)?)
}
