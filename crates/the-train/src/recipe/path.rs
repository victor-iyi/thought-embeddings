//! A dotted path into a recipe's value: `loss.band`, `view.window`, `model.kind`, `optim.betas.0`.

use serde_json::Value;

use super::RecipeError;

/// Sets the value at `path` in `root`. Every segment but the last must already exist. A last segment missing from its
/// table is added, since a field left at its default is not serialised; the error the caller returns if the recipe
/// then does not read is in the `Ok`. Setting a table's `kind` replaces the table with the new kind alone, so the
/// other fields take the new part's defaults rather than the old part's values.
///
/// # Errors
///
/// [`RecipeError::Path`] naming the first segment that does not exist, with what exists there.
pub(super) fn set(root: &mut Value, path: &str, value: Value) -> Result<Option<RecipeError>, RecipeError> {
  let unknown = |reason: String| RecipeError::Path {
    path: path.to_owned(),
    reason,
  };

  let segments: Vec<&str> = path.split('.').collect();

  if segments.iter().any(|segment| segment.is_empty()) {
    return Err(unknown("a path is dotted names, none empty".to_owned()));
  }

  let (last, parents) = segments
    .split_last()
    .ok_or_else(|| unknown("the path is empty".to_owned()))?;
  let mut node = root;

  for segment in parents {
    node = child(node, segment).map_err(unknown)?;
  }

  if *last == "kind"
    && let Value::Object(table) = node
    && table.contains_key("kind")
  {
    table.clear();
    table.insert("kind".to_owned(), value);

    return Ok(None);
  }

  if let Value::Object(table) = node
    && !table.contains_key(*last)
  {
    let known = table.keys().cloned().collect::<Vec<_>>().join(", ");
    table.insert((*last).to_owned(), value);

    return Ok(Some(unknown(format!(
      "`{last}` is not a field here (the fields are {known}, and any left at its default)"
    ))));
  }

  *child(node, last).map_err(unknown)? = value;

  Ok(None)
}

/// The value under `segment` of `node`: a key of a table, or an index of an array.
///
/// # Errors
///
/// What exists there instead, as the error's reason.
fn child<'a>(node: &'a mut Value, segment: &str) -> Result<&'a mut Value, String> {
  match node {
    Value::Object(table) => {
      let known = table.keys().cloned().collect::<Vec<_>>().join(", ");

      table
        .get_mut(segment)
        .ok_or_else(|| format!("`{segment}` is not a field here (the fields are {known})"))
    }
    Value::Array(items) => {
      let length = items.len();

      segment
        .parse::<usize>()
        .ok()
        .and_then(|index| items.get_mut(index))
        .ok_or_else(|| format!("`{segment}` is not an index of this list of {length}"))
    }
    _ => Err(format!("`{segment}` goes into a value that is not a table")),
  }
}
