//! [`Shapes`]: the tensors a model's weights must hold, checked on a safetensors header before anything is downloaded.

use std::collections::{BTreeMap, BTreeSet};

use the_formats::safetensors::Header;
use the_hub::source::ModelSpec;
use the_hub::{ModelEntry, ShapeCheck};

use crate::bert::is_allowed_unused;

/// The tensor a static table's file holds.
pub const STATIC_TENSOR: &str = "embeddings";

/// The shape check `the models pin` hands the Hub: the tensor names and shapes each family's loader reads.
///
/// A BERT-family file holds the embeddings, then `N` layers numbered from 0 with no gap, each with the same widths;
/// the width is the entry's `dim` when the entry records one. A static table holds one `[V, dim]` tensor named
/// `embeddings`. A tokeniser or a language model has no shape to check here.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
///
/// use the_formats::{Dtype, TensorView, safetensors};
/// use the_hub::ShapeCheck;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let toml = r#"
///   schema = 1
///   [[model]]
///   name = "tiny-static"
///   status = "candidate"
///   role = "static-embedding"
///   family = "static"
///   endpoint = "https://example.invalid"
///   repo = "fixtures/tiny-static"
///   revision = "0000000000000000000000000000000000000000"
///   license = "MIT"
///   dim = 2
/// "#;
/// let registry = the_hub::Registry::parse(toml, "registry.toml".as_ref())?;
/// let mut entry = registry.get("tiny-static")?.clone();
///
/// let bytes = [0_u8; 24];
/// let table = TensorView { name: "embeddings", dtype: Dtype::F32, shape: &[3, 2], bytes: &bytes };
/// let mut file = Vec::new();
/// safetensors::write(&mut file, &[table], &BTreeMap::new())?;
///
/// let header = safetensors::header(&file)?;
/// assert!(the_text::Shapes.check(&entry, "model.safetensors", &header).is_ok());
///
/// entry.spec = the_hub::source::ModelSpec::StaticEmbedding { normalize: true, dim: 3 };
/// assert!(the_text::Shapes.check(&entry, "model.safetensors", &header).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Shapes;

impl ShapeCheck for Shapes {
  fn check(&self, entry: &ModelEntry, _path: &str, header: &Header) -> Result<(), String> {
    let shapes: BTreeMap<&str, &[u64]> = header
      .tensors
      .iter()
      .map(|tensor| (tensor.name.as_str(), tensor.shape.as_slice()))
      .collect();

    match &entry.spec {
      ModelSpec::TextEncoder { dim, .. } => check_bert(&shapes, u64::from(*dim)),
      ModelSpec::StaticEmbedding { dim, .. } => check_static(&shapes, u64::from(*dim)),
      ModelSpec::Tokenizer | ModelSpec::LanguageModel => Ok(()),
    }
  }
}

/// A static table: one `embeddings` tensor `[V, dim]` and nothing else.
fn check_static(shapes: &BTreeMap<&str, &[u64]>, dim: u64) -> Result<(), String> {
  let Some(shape) = shapes.get(STATIC_TENSOR) else {
    return Err(format!("no `{STATIC_TENSOR}` tensor"));
  };

  match shape {
    [rows, width] if *rows > 0 && (dim == 0 || *width == dim) => {}
    _ => return Err(format!("`{STATIC_TENSOR}` is {shape:?}, not [V, {dim}]")),
  }

  if let Some(other) = shapes.keys().find(|name| **name != STATIC_TENSOR) {
    return Err(format!("tensor {other:?} is not read by a static table"));
  }

  Ok(())
}

/// A BERT-family checkpoint, an optional `bert.` or `roberta.` prefix stripped.
fn check_bert(shapes: &BTreeMap<&str, &[u64]>, dim: u64) -> Result<(), String> {
  let stripped: BTreeMap<&str, &[u64]> = shapes
    .iter()
    .map(|(name, shape)| {
      let plain = name
        .strip_prefix("bert.")
        .or_else(|| name.strip_prefix("roberta."))
        .unwrap_or(name);

      (plain, *shape)
    })
    .collect();

  let get = |name: &str| stripped.get(name).copied().ok_or_else(|| format!("no tensor {name:?}"));
  let expect = |name: &str, want: &[u64]| {
    let shape = get(name)?;

    if shape == want {
      Ok(())
    } else {
      Err(format!("{name} is {shape:?}, not {want:?}"))
    }
  };

  let word = get("embeddings.word_embeddings.weight")?;
  let &[_, width] = word else {
    return Err(format!("embeddings.word_embeddings.weight is {word:?}, not [V, W]"));
  };

  if dim != 0 && width != dim {
    return Err(format!("the width is {width}, the registry's dim is {dim}"));
  }

  for table in ["position_embeddings", "token_type_embeddings"] {
    let name = format!("embeddings.{table}.weight");

    match get(&name)? {
      [rows, columns] if *rows > 0 && *columns == width => {}
      shape => return Err(format!("{name} is {shape:?}, not [rows, {width}]")),
    }
  }

  expect("embeddings.LayerNorm.weight", &[width])?;
  expect("embeddings.LayerNorm.bias", &[width])?;

  let layers: BTreeSet<u64> = stripped
    .keys()
    .filter_map(|name| name.strip_prefix("encoder.layer.")?.split('.').next()?.parse().ok())
    .collect();
  let count = layers.len() as u64;

  if count == 0 || layers.last() != Some(&(count - 1)) {
    return Err(format!("the layers are {layers:?}, not 0..N with no gap"));
  }

  let inner = match get("encoder.layer.0.intermediate.dense.weight")? {
    [inner, columns] if *columns == width => *inner,
    shape => {
      return Err(format!(
        "encoder.layer.0.intermediate.dense.weight is {shape:?}, not [I, {width}]"
      ));
    }
  };

  let mut expected = vec![
    "embeddings.word_embeddings.weight".to_owned(),
    "embeddings.position_embeddings.weight".to_owned(),
    "embeddings.token_type_embeddings.weight".to_owned(),
    "embeddings.LayerNorm.weight".to_owned(),
    "embeddings.LayerNorm.bias".to_owned(),
  ];

  for layer in 0..count {
    let at = |rest: &str| format!("encoder.layer.{layer}.{rest}");
    let mut want = |rest: &str, shape: &[u64]| {
      expected.push(at(rest));
      expect(&at(rest), shape)
    };

    for projection in [
      "attention.self.query",
      "attention.self.key",
      "attention.self.value",
      "attention.output.dense",
    ] {
      want(&format!("{projection}.weight"), &[width, width])?;
      want(&format!("{projection}.bias"), &[width])?;
    }

    for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
      want(&format!("{norm}.weight"), &[width])?;
      want(&format!("{norm}.bias"), &[width])?;
    }

    want("intermediate.dense.weight", &[inner, width])?;
    want("intermediate.dense.bias", &[inner])?;
    want("output.dense.weight", &[width, inner])?;
    want("output.dense.bias", &[width])?;
  }

  let expected: BTreeSet<&str> = expected.iter().map(String::as_str).collect();

  if let Some(other) = stripped
    .keys()
    .find(|name| !expected.contains(*name) && !is_allowed_unused(name))
  {
    return Err(format!("tensor {other:?} is read by no parameter of the encoder"));
  }

  Ok(())
}
