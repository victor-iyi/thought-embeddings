//! Hashing: BLAKE3 over a buffer, and the key of a recipe.

use the::store::{Key, Recipe};

use super::producer;
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Entries in the parameters of the large recipe.
const LARGE_PARAMS: usize = 1024;

/// Inputs of the large recipe.
const LARGE_INPUTS: usize = 64;

/// The hashing benchmarks: `blake3/*` and `recipe/key/*`.
pub(super) fn benchmarks(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  suite.bench("blake3/one-core", |b| {
    b.throughput_bytes(buffer.len() as u64);
    b.iter(|| blake3::hash(buffer));
  })?;

  suite.bench("blake3/all-cores", |b| {
    let one_core = blake3::hash(buffer);
    let all_cores = blake3::Hasher::new().update_rayon(buffer).finalize();
    check(one_core == all_cores, "one core and all cores give the same hash")?;

    b.throughput_bytes(buffer.len() as u64);
    b.iter(|| blake3::Hasher::new().update_rayon(buffer).finalize());

    Ok(())
  })?;

  suite.bench("recipe/key/small", |b| {
    let recipe = small_recipe()?;

    b.iter(|| recipe.key());

    Ok(())
  })?;

  suite.bench("recipe/key/large", |b| {
    let recipe = large_recipe()?;

    b.iter(|| recipe.key());

    Ok(())
  })
}

/// A recipe as a view makes one: a few parameters and one input.
fn small_recipe() -> Result<Recipe, BenchError> {
  let params = serde_json::json!({ "stream": "eeg", "window": 350, "step": 50, "policy": "largest" });

  Ok(
    Recipe::new("bench.key", producer())
      .params(&params)?
      .input(Key::from(blake3::hash(b"input"))),
  )
}

/// A recipe far larger than any the system makes: a thousand nested parameters and dozens of inputs.
fn large_recipe() -> Result<Recipe, BenchError> {
  let params: serde_json::Map<String, serde_json::Value> = (0..LARGE_PARAMS)
    .map(|index| {
      let value =
        serde_json::json!({ "name": format!("stream-{index}"), "rate": 500.0, "channels": [index, index + 1] });

      (format!("entry-{index:04}"), value)
    })
    .collect();

  let mut recipe = Recipe::new("bench.key", producer()).params(&params)?;

  for index in 0..LARGE_INPUTS {
    recipe = recipe.input(Key::from(blake3::hash(&index.to_le_bytes())));
  }

  Ok(recipe)
}
