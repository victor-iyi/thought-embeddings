//! `HashedText`: text targets with no model and no file, so tests, examples and benches have text vectors.

use serde_json::{Value, json};
use the_store::counter::draw;
use the_store::{BoxError, Cancel, Determinism, Producer, Recipe, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider, write_text_vectors};
use the_view::View;

/// The width of every hashed vector.
pub const HASHED_DIM: usize = 8;

/// The version of the hashed targets' producer.
const HASHED_VERSION: u32 = 1;

/// A [`TextProvider`] that makes a deterministic unit vector for each content id from the workspace's counter-based
/// draw: the same id gives the same vector on every machine. Never reachable from the hosts, which always pass the
/// real provider.
#[derive(Clone, Copy, Debug, Default)]
pub struct HashedText;

impl HashedText {
  /// The unit vector of content id `id`.
  #[must_use]
  #[expect(clippy::cast_precision_loss, reason = "a draw's top 24 bits are exact in an f32")]
  pub fn vector(id: u64) -> [f32; HASHED_DIM] {
    let mut vector = [0.0_f32; HASHED_DIM];

    for (index, value) in (0_u64..).zip(vector.iter_mut()) {
      let bits = draw(id, 0, index) >> 40;
      *value = (bits as f32 / (1_u32 << 23) as f32) - 1.0;
    }

    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();

    // A zero vector has no direction; the first axis stands in for it.
    if norm == 0.0 {
      vector[0] = 1.0;
    } else {
      for value in &mut vector {
        *value /= norm;
      }
    }

    vector
  }
}

impl TextProvider for HashedText {
  fn spec(&self, model: &str) -> Result<Value, BoxError> {
    Ok(json!({ "family": "hashed", "model": model, "dim": HASHED_DIM }))
  }

  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    cancel.check()?;

    let spec = self.spec(model)?;
    let name = match level {
      TextLevel::Sentence => "sentence",
      TextLevel::Label => "label",
      TextLevel::Word => "word",
    };

    let mut ids: Vec<u64> = view
      .dataset()
      .texts()
      .iter()
      .filter(|(_, unit, _)| unit.name() == name)
      .map(|(id, _, _)| id.0)
      .filter(|id| *id != 0)
      .collect();
    ids.sort_unstable();
    ids.dedup();

    let recipe = Recipe::new(
      "text.targets",
      Producer::built_in("the-train/testing/hashed", HASHED_VERSION.to_string()),
    )
    .params(&json!({ "spec": spec, "level": level }))?
    .input(view.key());

    let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, move |dir| {
      let vectors: Vec<f32> = ids.iter().flat_map(|id| Self::vector(*id)).collect();

      Ok(write_text_vectors(dir, &ids, &vectors, HASHED_DIM)?)
    })?;

    Ok(TextHandle {
      targets: artifact.key(),
      vectors: artifact.manifest.group_hash("vectors/"),
      dim: HASHED_DIM,
      pieces: None,
      card: json!({ "name": model, "revision": "hashed", "license": "mit", "parity": null }),
      spec,
    })
  }

  // A hashed vector does not depend on a layer, so every layer reads the same word targets.
  fn resolve_words(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    _layer: usize,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    self.resolve(store, view, model, TextLevel::Word, cancel)
  }
}
