//! The one recipe difference: the paths at which two canonical JSON values differ, in a fixed order.
//!
//! A path is a JSON pointer (`/model/layers/0/width`). Objects are compared key by key, arrays of one length element
//! by element; arrays of different lengths, and values of different types, differ as a whole at their path. A key on
//! one side only is always a difference, whose missing side is written `null` (also when the present side is `null`).
//!
//! # Examples
//!
//! ```
//! use serde_json::json;
//! use the_runs::diff::paths;
//!
//! let left = json!({ "lr": 0.001, "model": { "width": 256, "depth": 4 } });
//! let right = json!({ "lr": 0.001, "model": { "width": 512, "depth": 4 } });
//!
//! let differences = paths(&left, &right);
//! assert_eq!(differences.len(), 1);
//! assert_eq!(differences[0].path, "/model/width");
//! assert_eq!((&differences[0].left, &differences[0].right), (&json!(256), &json!(512)));
//! ```

use std::collections::BTreeSet;

use serde::Serialize;
use serde_json::Value;

/// One path at which two values differ, with the value on each side.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Difference {
  /// A JSON pointer; empty for the whole value.
  pub path: String,
  /// The left value there; `null` when the key is on the right only (a JSON pointer then finds nothing on the left).
  pub left: Value,
  /// The right value there; `null` when the key is on the left only (a JSON pointer then finds nothing on the right).
  pub right: Value,
}

/// Every path at which `left` and `right` differ, in path order: object keys sorted, array indices ascending. Equal
/// paths are absent, so two equal values give none.
#[must_use]
pub fn paths(left: &Value, right: &Value) -> Vec<Difference> {
  let mut differences = Vec::new();
  walk(&mut String::new(), left, right, &mut differences);

  differences
}

/// Adds the differences under `path` to `out`; `path` is restored on return.
fn walk(path: &mut String, left: &Value, right: &Value, out: &mut Vec<Difference>) {
  match (left, right) {
    (Value::Object(left), Value::Object(right)) => {
      let keys: BTreeSet<&String> = left.keys().chain(right.keys()).collect();

      for key in keys {
        let length = path.len();
        push_token(path, key);

        match (left.get(key), right.get(key)) {
          (Some(left), Some(right)) => walk(path, left, right, out),
          // On one side only: a difference even when the other side's value is `null`.
          (left, right) => out.push(Difference {
            path: path.clone(),
            left: left.cloned().unwrap_or(Value::Null),
            right: right.cloned().unwrap_or(Value::Null),
          }),
        }

        path.truncate(length);
      }
    }
    (Value::Array(left_items), Value::Array(right_items)) if left_items.len() == right_items.len() => {
      for (index, (left, right)) in left_items.iter().zip(right_items).enumerate() {
        let length = path.len();
        path.push('/');
        path.push_str(&index.to_string());

        walk(path, left, right, out);

        path.truncate(length);
      }
    }
    _ if left == right => {}
    _ => out.push(Difference {
      path: path.clone(),
      left: left.clone(),
      right: right.clone(),
    }),
  }
}

/// Appends `/token` with a JSON pointer's escapes: `~` as `~0`, `/` as `~1`.
fn push_token(path: &mut String, token: &str) {
  path.push('/');

  for character in token.chars() {
    match character {
      '~' => path.push_str("~0"),
      '/' => path.push_str("~1"),
      other => path.push(other),
    }
  }
}
