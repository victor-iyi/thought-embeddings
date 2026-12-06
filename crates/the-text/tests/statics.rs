//! Static pooling against committed `NumPy` outputs, and `GloVe` multi-word keys: a model2vec table and a `GloVe` file
//! converted into the store give the reference's vectors for 19 texts.

mod common;

use common::{TestResult, fixtures, floats, max_abs};
use serde_json::Value;
use the_store::{Cancel, Outcome, Store};
use the_text::statics::{Static, glove};

// NumPy took the mean and the norm in f32 and these tables sum in f64 before rounding, so the difference is NumPy's
// own rounding of the 16- and 8-wide unit vectors: 3.0e-7 for the model2vec table and 4.5e-7 for GloVe, measured here.
/// The largest difference allowed from the `NumPy` vectors.
const TOLERANCE: f64 = 1e-6;

/// The 19 texts and the number of `GloVe` words `NumPy` found in each.
fn texts() -> TestResult<(Vec<String>, Vec<usize>)> {
  let meta: Value = serde_json::from_slice(&std::fs::read(fixtures().join("reference/static_texts.json"))?)?;
  let texts = meta["texts"]
    .as_array()
    .ok_or("texts")?
    .iter()
    .filter_map(Value::as_str)
    .map(str::to_owned)
    .collect();
  let hits = meta["glove_hits"]
    .as_array()
    .ok_or("hits")?
    .iter()
    .filter_map(Value::as_u64)
    .filter_map(|hits| usize::try_from(hits).ok())
    .collect();

  Ok((texts, hits))
}

#[test]
fn a_model2vec_table_gives_the_numpy_vectors() -> TestResult {
  let dir = fixtures().join("static");
  let table = Static::model2vec(&dir.join("model.safetensors"), &dir.join("tokenizer.json"), true, 512)?;
  let (texts, _) = texts()?;

  let vectors = table.encode(&texts, &Cancel::new())?;
  let (shape, wanted) = floats(&fixtures().join("reference/static_m2v_pooled.npy"))?;
  let difference = max_abs(
    &vectors.iter().map(|&value| f64::from(value)).collect::<Vec<_>>(),
    &wanted,
  );

  println!(
    "model2vec: {} texts, dim {}, max abs diff {difference:.3e}",
    texts.len(),
    table.dim()
  );

  assert_eq!(shape, [texts.len(), table.dim()]);
  assert!(difference <= TOLERANCE, "{difference:.3e}");

  Ok(())
}

#[test]
fn a_glove_file_converted_once_gives_the_numpy_vectors_and_keeps_multi_word_keys() -> TestResult {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  let file = fixtures().join("reference/glove.txt");
  let cancel = Cancel::new();

  let stored = glove(&store, "tiny-glove", &file, "PDDL-1.0", &cancel)?;
  let table = stored.open()?;
  let (texts, hits) = texts()?;

  let vectors = table.encode(&texts, &cancel)?;
  let found: Vec<usize> = texts
    .iter()
    .map(|text| table.ids(text).map(|ids| ids.len()))
    .collect::<Result<_, _>>()?;
  let (_, wanted) = floats(&fixtures().join("reference/static_glove_pooled.npy"))?;
  let difference = max_abs(
    &vectors.iter().map(|&value| f64::from(value)).collect::<Vec<_>>(),
    &wanted,
  );

  let words: Vec<String> = serde_json::from_slice(&std::fs::read(stored.artifact.path("vocab.json")?)?)?;

  println!(
    "glove: {} words, dim {}, max abs diff {difference:.3e}",
    words.len(),
    table.dim()
  );

  assert_eq!(found, hits, "the same words are found as NumPy found");
  assert!(difference <= TOLERANCE, "{difference:.3e}");
  assert_eq!((table.rows(), table.dim()), (79, 8));
  assert!(
    words.iter().any(|word| word == "new york"),
    "a key with a space is one word"
  );
  assert!(
    words.iter().any(|word| word == ". . ."),
    "a key of spaced dots is one word"
  );

  let again = glove(&store, "tiny-glove", &file, "PDDL-1.0", &cancel)?;
  assert_eq!(again.outcome, Outcome::Hit, "the file is converted once");
  assert_eq!(
    again.artifact.manifest.recipe.producer.closure,
    the_compute::NUMERICS_EPOCH
  );

  Ok(())
}
