//! A recipe, or any table of recipe values, written as TOML text that [`Recipe::parse`] reads back.

use serde_json::Value;

use super::{Recipe, RecipeError};

impl Recipe {
  /// The whole recipe as TOML, `[exec]` included and every default written out; [`Recipe::parse`] reads it back to
  /// an equal recipe with the same key.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Unwritable`] when a value cannot be written as TOML (a `null` inside an array).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::Recipe;
  ///
  /// let recipe = Recipe::parse("program = \"contrastive\"\n[text]\nmodel = \"tiny-bert\"\n[loss]\nband = 2\n")?;
  /// let text = recipe.to_toml()?;
  ///
  /// assert_eq!(Recipe::parse(&text)?, recipe);
  /// # Ok::<(), the_train::recipe::RecipeError>(())
  /// ```
  pub fn to_toml(&self) -> Result<String, RecipeError> {
    toml_text(&self.keyed_with_exec())
  }
}

/// `value` as a TOML document: every `null` table field left out (TOML has no null and a recipe reads a missing
/// field as unset), plain values before tables, in the order the value holds them.
///
/// A run's record stores its key's parameters this way, as `recipe.toml`.
///
/// # Errors
///
/// [`RecipeError::Unwritable`] when the value cannot be written as TOML: a top level that is not a table, or a
/// `null` inside an array.
pub fn toml_text(value: &Value) -> Result<String, RecipeError> {
  toml::to_string(&without_nulls(value.clone())).map_err(|error| RecipeError::Unwritable(error.to_string()))
}

/// `value` with every table field that is `null` removed, at every depth.
fn without_nulls(value: Value) -> Value {
  match value {
    Value::Object(table) => Value::Object(
      table
        .into_iter()
        .filter(|(_, field)| !field.is_null())
        .map(|(name, field)| (name, without_nulls(field)))
        .collect(),
    ),
    Value::Array(items) => Value::Array(items.into_iter().map(without_nulls).collect()),
    other => other,
  }
}
