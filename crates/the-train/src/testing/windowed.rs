//! Recipes of fixated words on the positioned readers of `cap_reading_cohort`: the demo recipe on fixation epochs,
//! and the same recipe training the windowed model at sizes a test can afford.

use serde_json::json;
use the_store::Store;
use the_view::View;

use super::scratch::DEMO_RECIPE;
use crate::error::TrainError;
use crate::recipe::{Recipe, RecipeError};

/// The samples of every window of [`windowed_recipe`]'s model.
pub const WINDOWED_WINDOW: u32 = 40;

/// The demo recipe on fixated words: one epoch per fixated word, selected on the length-banded text gallery, scored
/// on that gallery too, with the length probe.
///
/// # Errors
///
/// The recipe's errors, should the demo recipe stop parsing.
pub fn word_recipe() -> Result<Recipe, RecipeError> {
  let band = json!({ "kind": "text_length_band", "tol": 1 });

  Recipe::parse(DEMO_RECIPE)?
    .with("view.kind", json!("fixation"))?
    .with("select.gallery", band.clone())?
    .with(
      "eval.galleries",
      json!([{ "kind": "text" }, band, { "kind": "cross_reader" }]),
    )?
    .with("eval.probes", json!(["length"]))
}

/// [`word_recipe`] training the windowed model over the channels of `store`'s dataset `dataset`: windows of
/// [`WINDOWED_WINDOW`] samples, degree 2, 4 mixer heads, 8 filters of a kernel of 5, one conformer layer of 4 heads,
/// one word layer of width 16 and 4 heads, a plain head of 20, every parameter decayed.
///
/// # Errors
///
/// The recipe's errors, and the view's when the dataset's frame cannot be built.
pub fn windowed_recipe(store: &Store, dataset: &str) -> Result<Recipe, TrainError> {
  let recipe = word_recipe()?;
  let view = View::open(store, dataset)?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let channels = view.frame(&epochs, &recipe.signal())?.channels().len();

  Ok(
    recipe
      .with(
        "model",
        json!({
          "kind": "windowed",
          "channels": channels,
          "window": WINDOWED_WINDOW,
          "degree": 2,
          "mixer_heads": 4,
          "filters": 8,
          "kernel": 5,
          "conformer_heads": 4,
          "conformer_layers": 1,
          "words": { "width": 16, "heads": 4, "layers": 1 },
          "head": { "kind": "plain", "hidden": 20 },
          "dropout": 0.1,
        }),
      )?
      .with("optim.decay", json!("all"))?,
  )
}
